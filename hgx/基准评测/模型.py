# -*- coding: utf-8 -*-
"""基准评测模型客户端。

两个模型客户端严格分工：
1. ``XunfeiClient``：给 CPGPrompt / NICE2ASP / GraphRAG(local) / LightRAG(local) 做生成；
   当前基准控制变量使用讯飞 MaaS ``spark-x2.6``（模型名从 ``.env`` 的
   ``XUNFEI_LLM_MODEL`` 读取），思考强度 ``reasoning_effort=low``，支持时设置
   ``reasoning_budget=4000``；全局并发信号量上限 20，TPM 滑动窗口上限 1,000,000；
   错误重试/退避/缓存/统计。VDH 的 Head/Tail 也通过 ``推理大模型`` 使用同一 Spark X2.6 端点。
2. ``UnslothJudge``：给 LLM Judge 使用远程 Unsloth 千问4 35B，强制 ``reasoning_effort=none``
   （关闭 Reasoning）；输出严格 JSON 评审结果。Judge 不受推理模型切换影响。

密钥只从 ``.env`` 读取，不打印、不写进结果文件。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from .. import 配置 as config
from ..大模型 import parse_json as _parse_json
from ..推理模块.推理大模型 import 推理大模型, 推理模型配置

BENCH_CACHE_DIR = config.CACHE_DIR / "基准200"


def _sha(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


class 缓存错误(RuntimeError):
    pass


@dataclass
class XunfeiSettings:
    api_url: str = ""
    api_key: str = ""
    model: str = ""
    reasoning_effort: str = "low"
    reasoning_budget: int = 4000
    max_tokens: int = 8192
    temperature: float = 0.0
    timeout: float = 180.0
    retries: int = 4
    max_concurrency: int = 20
    tpm_limit: int = 1_000_000
    use_cache: bool = True
    cache_dir: Path = field(default_factory=lambda: BENCH_CACHE_DIR / "xunfei")

    @classmethod
    def from_env(cls) -> "XunfeiSettings":
        env = config.load_env()
        return cls(
            api_url=str(env.get("XUNFEI_LLM_API_URL") or "").strip(),
            api_key=str(env.get("XUNFEI_LLM_API_KEY") or "").strip(),
            model=str(env.get("XUNFEI_LLM_MODEL") or "").strip(),
        )

    def describe(self) -> dict:
        return {
            "provider": "xunfei",
            "api_url": self.api_url,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_budget": self.reasoning_budget,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "max_concurrency": self.max_concurrency,
            "tpm_limit": self.tpm_limit,
            "key_loaded": bool(self.api_key),
        }


class _TPM限流器:
    """60 秒滑动窗口 TPM 限流（预约 — 按实际用量结算）。"""

    def __init__(self, limit: int = 1_000_000, window: float = 60.0) -> None:
        self.limit = int(limit)
        self.window = float(window)
        self._events: deque[tuple[float, int, int]] = deque()
        self._next_id = 0
        self._lock = threading.Lock()

    def _purge(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= self.window:
            self._events.popleft()

    def reserve(self, estimated: int) -> int:
        estimated = max(1, int(estimated))
        while True:
            with self._lock:
                now = time.time()
                self._purge(now)
                used = sum(t for _, t, _ in self._events)
                if used + estimated <= self.limit:
                    rid = self._next_id
                    self._next_id += 1
                    self._events.append((now, estimated, rid))
                    return rid
                # 等到滑窗里最早的请求过期，最多睡 2 秒后重新检查
                sleep = max(0.2, min(2.0, self.window - (now - self._events[0][0]) + 0.05))
            time.sleep(sleep)

    def settle(self, reservation_id: int, actual: int) -> None:
        actual = max(1, int(actual))
        with self._lock:
            new_events: deque[tuple[float, int, int]] = deque()
            for ts, tokens, rid in self._events:
                if rid == reservation_id:
                    new_events.append((ts, actual, rid))
                else:
                    new_events.append((ts, tokens, rid))
            self._events = new_events

    def usage(self) -> int:
        with self._lock:
            self._purge(time.time())
            return sum(t for _, t, _ in self._events)


class XunfeiClient:
    """讯飞 MaaS spark OpenAI-compatible 客户端（线程安全）。"""

    def __init__(
        self,
        settings: XunfeiSettings | None = None,
        *,
        use_cache: bool | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
    ) -> None:
        self.settings = settings or XunfeiSettings.from_env()
        if not self.settings.api_url:
            raise RuntimeError("缺少 XUNFEI_LLM_API_URL，请检查 .env")
        if not self.settings.api_key:
            raise RuntimeError("缺少 XUNFEI_LLM_API_KEY，请检查 .env")
        if not self.settings.model:
            raise RuntimeError("缺少 XUNFEI_LLM_MODEL，请检查 .env")
        if self.settings.max_concurrency > 20:
            self.settings.max_concurrency = 20
        if max_tokens is not None:
            self.settings.max_tokens = int(max_tokens)
        if reasoning_effort is not None:
            self.settings.reasoning_effort = str(reasoning_effort)
        if reasoning_budget is not None:
            self.settings.reasoning_budget = int(reasoning_budget)
        if use_cache is not None:
            self.settings.use_cache = bool(use_cache)
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        self._sem = threading.BoundedSemaphore(max(1, int(self.settings.max_concurrency)))
        self._tpm = _TPM限流器(self.settings.tpm_limit)
        self._stats_lock = threading.Lock()
        self.stats = {
            "requests": 0,
            "cache_hits": 0,
            "http_calls": 0,
            "retries": 0,
            "failures": 0,
            "empty_content_retries": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "seconds": 0.0,
        }
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._local.session = sess
        return sess

    def _add_stat(self, **kw) -> None:
        with self._stats_lock:
            for k, v in kw.items():
                if isinstance(v, float):
                    self.stats[k] = round(float(self.stats.get(k, 0.0)) + v, 2)
                else:
                    self.stats[k] = int(self.stats.get(k, 0)) + int(v)

    def _cache_path(self, key: str) -> Path:
        return self.settings.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> dict | None:
        if not self.settings.use_cache:
            return None
        p = self._cache_path(key)
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and isinstance(d.get("content"), str):
                return d
        except Exception:
            return None
        return None

    def _cache_put(self, key: str, content: str, usage: dict) -> None:
        if not self.settings.use_cache:
            return
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(
            json.dumps({"content": content, "usage": usage}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, p)

    def _make_key(self, messages: list[dict], max_tokens: int, temperature: float) -> str:
        payload = {
            "v": "xunfei-bench-v1",
            "url": self.settings.api_url,
            "model": self.settings.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "reasoning_effort": self.settings.reasoning_effort,
            "reasoning_budget": self.settings.reasoning_budget,
        }
        return _sha(json.dumps(payload, ensure_ascii=False, sort_keys=True))

    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cache_key_extra: str = "",
        retries: int | None = None,
    ) -> str:
        mt = int(max_tokens or self.settings.max_tokens)
        temp = self.settings.temperature if temperature is None else float(temperature)
        key = self._make_key(messages, mt, temp)
        if cache_key_extra:
            key = _sha(key, cache_key_extra)
        hit = self._cache_get(key)
        if hit is not None:
            self._add_stat(requests=1, cache_hits=1)
            return str(hit["content"])
        prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
        # 粗估 prompt token + 预留输出 token；真正回来后按 usage 结算
        est_prompt = max(64, len(prompt_text) // 2)
        reservation = self._tpm.reserve(est_prompt + mt)
        retry_total = int(retries or self.settings.retries)
        self._add_stat(requests=1)
        last_err: Exception | None = None
        settled = False
        try:
            for attempt in range(retry_total):
                body: dict[str, Any] = {
                    "model": self.settings.model,
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": mt,
                    "reasoning_effort": self.settings.reasoning_effort,
                }
                if self.settings.reasoning_budget and self.settings.reasoning_budget > 0:
                    body["reasoning_budget"] = int(self.settings.reasoning_budget)
                t0 = time.time()
                try:
                    with self._sem:
                        r = self._session().post(
                            self.settings.api_url,
                            json=body,
                            headers={
                                "Authorization": "Bearer " + self.settings.api_key,
                                "Content-Type": "application/json",
                            },
                            timeout=self.settings.timeout,
                        )
                    elapsed = time.time() - t0
                    if r.status_code >= 400:
                        lower = r.text.lower()
                        # 兼容不支持 reasoning_budget 的端点：仅当明显参数错误时去掉再试
                        if r.status_code == 400 and "reasoning_budget" in body and "reasoning" in lower:
                            body.pop("reasoning_budget", None)
                            self._add_stat(retries=1)
                            continue
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                    data = r.json()
                    ch = (data.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    content = msg.get("content")
                    finish = str(ch.get("finish_reason") or "")
                    usage = data.get("usage") or {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    rt = 0
                    try:
                        rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    except Exception:
                        rt = 0
                    if not isinstance(content, str) or not content.strip():
                        # reasoning 模型可能把预算烧完导致 content 为空；token 用量仍然计费
                        self._add_stat(
                            http_calls=1, seconds=elapsed,
                            prompt_tokens=pt, completion_tokens=ct, reasoning_tokens=rt,
                            empty_content_retries=1,
                        )
                        self._tpm.settle(reservation, max(1, pt + ct))
                        settled = True
                        if finish == "length" and mt < 16384 and attempt + 1 < retry_total:
                            mt = min(16384, mt * 2)
                            self._add_stat(retries=1)
                            time.sleep(0.5 * (attempt + 1))
                            continue
                        raise RuntimeError(
                            f"讯飞返回空 content（finish={finish}, reasoning_tokens={rt}, completion={ct}）"
                        )
                    self._add_stat(
                        http_calls=1, seconds=elapsed,
                        prompt_tokens=pt, completion_tokens=ct, reasoning_tokens=rt,
                    )
                    self._tpm.settle(reservation, max(1, pt + ct))
                    settled = True
                    usage_json = {"prompt_tokens": pt, "completion_tokens": ct,
                                  "reasoning_tokens": rt, "finish_reason": finish}
                    self._cache_put(key, content, usage_json)
                    return content
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    msg = str(exc).lower()
                    transient = any(x in msg for x in ["429", "too many", "timeout", "timed out",
                                                      "connection", "502", "503", "504", "temporarily"])
                    if attempt + 1 >= retry_total:
                        break
                    if not transient and "空 content" not in msg and "http 400" not in msg:
                        # 其他错误重试一次也合理
                        pass
                    self._add_stat(retries=1)
                    time.sleep(min(20.0, 1.5 * (2 ** attempt)))
            self._add_stat(failures=1)
            raise RuntimeError(f"讯飞调用失败（{retry_total} 次重试后）：{last_err}")
        finally:
            # 异常/重试耗尽时释放 TPM 预留，避免错误请求把滑动窗口长期占满
            if not settled:
                try:
                    self._tpm.settle(reservation, max(1, est_prompt))
                except Exception:
                    pass

    def chat_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        retries: int = 2,
    ) -> dict:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                raw = self.chat(messages, max_tokens=max_tokens)
                obj = _parse_json(raw)
                if not isinstance(obj, dict):
                    raise ValueError("not a JSON object")
                return obj
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < retries:
                    messages = messages + [
                        {"role": "assistant", "content": "..."},
                        {"role": "user", "content": "上一条输出无法解析为 JSON object。请只返回严格 JSON，不要 Markdown 围栏或解释。"},
                    ]
        raise RuntimeError(f"讯飞未返回合法 JSON：{last}")

    def describe_stats(self) -> dict:
        with self._stats_lock:
            out = dict(self.stats)
        out["tpm_window_tokens"] = self._tpm.usage()
        out["settings"] = self.settings.describe()
        return out


class UnslothJudge:
    """Unsloth 远程千问4 35B 裁判，强制关闭 Reasoning（reasoning_effort=none）。"""

    JUDGE_SYSTEM = (
        "你是严格的临床问答评测员。只根据问题与参考标准答案，判断系统回答在临床结论、"
        "关键限制/禁忌/安全出口上是否正确。允许措辞不同；若系统回答缺少决定性安全限制、"
        "禁忌或结论错误，不得判 correct。只输出 JSON object："
        '{"verdict":"correct|partially_correct|incorrect","score":0-100,"reason":"<=50字"}'
    )

    def __init__(
        self,
        *,
        provider: str = "unsloth",
        model: str | None = None,
        use_cache: bool = True,
        max_tokens: int = 600,
    ) -> None:
        cfg = 推理模型配置.from_env(provider, model)
        # 关键：Judge 关闭 Reasoning
        cfg.reasoning_effort = "none"
        cfg.thinking = False
        cfg.timeout = max(float(cfg.timeout), 180.0)
        self.cfg = cfg
        self.max_tokens = int(max_tokens)
        self.client = 推理大模型(
            cfg, use_cache=use_cache, cache_dir=BENCH_CACHE_DIR / "judge", thinking=False,
        )
        self._stats = {"calls": 0, "cached": 0, "errors": 0}
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self.cfg.model

    def judge(self, question: str, gold_answer: str, answer: str) -> dict:
        user = (
            f"问题：\n{question}\n\n参考标准答案：\n{gold_answer}\n\n"
            f"系统回答：\n{answer}\n\n请只返回 JSON。"
        )
        last: Exception | None = None
        for attempt in range(3):
            try:
                raw_before = self._stats.get("calls")
                obj = self.client.chat_json(
                    self.JUDGE_SYSTEM, user, max_tokens=self.max_tokens, retries=1,
                )
                verdict = str(obj.get("verdict") or "").strip().lower()
                if verdict not in {"correct", "partially_correct", "incorrect"}:
                    verdict = "incorrect"
                try:
                    score = float(obj.get("score") or 0)
                except Exception:
                    score = 0.0
                with self._lock:
                    self._stats["calls"] += 1
                return {
                    "verdict": verdict,
                    "score": score,
                    "reason": str(obj.get("reason") or "")[:160],
                }
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        with self._lock:
            self._stats["calls"] += 1
            self._stats["errors"] += 1
        return {"verdict": "error", "score": 0.0, "reason": f"judge_error: {str(last)[:160]}"}

    def stats(self) -> dict:
        with self._lock:
            out = dict(self._stats)
        out["model"] = self.model_name
        out["provider"] = self.cfg.provider
        out["base_url"] = self.cfg.base_url
        out["reasoning_effort"] = self.cfg.reasoning_effort
        out["thinking"] = bool(self.client.thinking)
        out["llm_usage"] = self.client.usage.as_dict()
        return out
