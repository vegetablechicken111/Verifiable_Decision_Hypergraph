# -*- coding: utf-8 -*-
"""VDH-Low 推理期的生成式 LLM 适配器（文件名中文，专有名词保留英文）。

职责边界
========
本模块只负责调用外部 OpenAI-compatible 端点，不承担临床规则判断：
* ``nvidia``：使用 ``.env`` 中 ``NVIDIA_LLM_BASE_URL`` / ``NVIDIA_LLM_MODEL`` /
  ``NVIDIA_API_KEY``；测试阶段默认使用该平台，不占用 Unsloth。
* ``unsloth``（兼容 ``remote``）：使用 ``remote_api_base`` / ``remote_api_key`` /
  ``remote_model_name``，不发送 NVIDIA 的 thinking 字段，只使用
  ``reasoning_effort``，避免影响占用中的本地 Unsloth。
* ``local``：显式使用 ``local_api_base`` / ``local_api_key`` / ``local_api_model``。

默认 ``thinking=off``；仅在显式打开时发送 thinking 参数。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from .. import 配置 as config
from ..大模型 import parse_json


PROMPT_VERSION = "vdh-low-v1"


def _sha(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def _strip_chat_suffix(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")].rstrip("/")
    return u


@dataclass
class 推理模型配置:
    provider: str = "nvidia"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: float = 120.0
    max_tokens: int = 1800
    temperature: float = 0.0
    thinking: bool = False
    thinking_effort: int = 1000
    reasoning_effort: str = "none"
    reasoning_budget: int = 4000

    @classmethod
    def from_env(cls, provider: str | None = None, model: str | None = None) -> "推理模型配置":
        env = config.load_env()
        raw_provider = (provider or env.get("vdh_low_llm_provider") or "nvidia").strip().lower()
        reasoning_budget = int(env.get("reasoning_budget") or 4000)
        if raw_provider in {"xunfei", "spark", "xunfei-llm", "spark-x2.6"}:
            key = "xunfei"
            url = env.get("XUNFEI_LLM_API_URL") or env.get("XUNFEI_BASE_URL") or ""
            base = _strip_chat_suffix(str(url))
            api_key = str(env.get("XUNFEI_LLM_API_KEY") or "").strip()
            default_model = str(env.get("XUNFEI_LLM_MODEL") or "").strip()
            reasoning_effort = str(
                env.get("xunfei_reasoning_effort") or env.get("reasoning_effort") or "low"
            ).strip() or "low"
            reasoning_budget = int(
                env.get("xunfei_reasoning_budget") or env.get("reasoning_budget") or 4000
            )
        elif raw_provider in {"nvidia", "nv"}:
            key = "nvidia"
            base = _strip_chat_suffix(env.get("NVIDIA_LLM_BASE_URL") or "https://integrate.api.nvidia.com/v1")
            api_key = env.get("NVIDIA_API_KEY") or ""
            default_model = env.get("NVIDIA_LLM_MODEL") or "qwen/qwen4-35b-a3b"
            reasoning_effort = (env.get("nvidia_reasoning_effort") or "none").strip() or "none"
        elif raw_provider in {"unsloth", "remote", "unsloth-remote", "unsloth_remote"}:
            key = "unsloth"
            # Unsloth 有两种部署：远程主机 remote_api_base，或本机 local_api_base。
            base_raw = env.get("remote_api_base") or env.get("local_api_base") or ""
            base = _strip_chat_suffix(base_raw)
            api_key = env.get("remote_api_key") or env.get("local_api_key") or ""
            default_model = env.get("remote_model_name") or env.get("local_api_model") or ""
            reasoning_effort = (env.get("remote_reasoning_effort") or env.get("reasoning_effort") or "none").strip() or "none"
        elif raw_provider in {"local", "local-unsloth", "unsloth-local"}:
            key = "local"
            base = _strip_chat_suffix(env.get("local_api_base") or "http://127.0.0.1:8888/v1")
            api_key = env.get("local_api_key") or ""
            default_model = env.get("local_api_model") or env.get("remote_model_name") or ""
            reasoning_effort = (env.get("reasoning_effort") or "none").strip() or "none"
        else:
            raise ValueError(f"不支持的 LLM provider：{raw_provider}（可选 nvidia / unsloth / local）")
        if not base:
            raise ValueError(f"provider={key} 缺少 base URL，请检查 .env")
        if not api_key:
            raise ValueError(f"provider={key} 缺少 API Key，请检查 .env")
        if not default_model:
            raise ValueError(f"provider={key} 缺少模型名，请检查 .env")
        timeout = float(env.get("vdh_low_llm_timeout") or (240 if key == "xunfei" else 120))
        return cls(
            provider=key,
            base_url=base,
            api_key=api_key,
            model=model or default_model,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            reasoning_budget=reasoning_budget,
        )

    @property
    def chat_url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    @property
    def display_name(self) -> str:
        return f"{self.provider}@{self.base_url} [{self.model}]"


@dataclass
class 模型用量:
    calls: int = 0
    cached: int = 0
    failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, *, cached: bool, pt: int = 0, ct: int = 0, secs: float = 0.0, failed: bool = False) -> None:
        with self._lock:
            if not cached:
                self.calls += 1
            else:
                self.cached += 1
            if failed:
                self.failed += 1
            self.prompt_tokens += int(pt or 0)
            self.completion_tokens += int(ct or 0)
            self.seconds += float(secs or 0.0)

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "cached": self.cached,
                "failed": self.failed,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "seconds": round(self.seconds, 2),
            }


class 推理大模型:
    """OpenAI-compatible chat client with content cache and usage accounting."""

    def __init__(
        self,
        cfg: 推理模型配置 | None = None,
        *,
        use_cache: bool = True,
        cache_dir: Path | None = None,
        thinking: bool | None = None,
        thinking_effort: int = 1000,
    ) -> None:
        self.cfg = cfg or 推理模型配置.from_env()
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir or (config.CACHE_DIR / "vdh_low" / "llm"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.thinking = bool(self.cfg.thinking if thinking is None else thinking)
        self.thinking_effort = int(thinking_effort or 1000)
        self.usage = 模型用量()
        self._local = threading.local()
        self._cache_lock = threading.Lock()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            })
            self._local.session = sess
        return sess

    def _cache_key(self, messages: list[dict], *, max_tokens: int, temperature: float) -> str:
        payload = {
            "version": PROMPT_VERSION,
            "provider": self.cfg.provider,
            "base_url": self.cfg.base_url,
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "thinking": self.thinking,
            "thinking_effort": self.thinking_effort,
            "reasoning_effort": self.cfg.reasoning_effort,
            "reasoning_budget": self.cfg.reasoning_budget,
        }
        return _sha(json.dumps(payload, ensure_ascii=False, sort_keys=True))

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> dict | None:
        if not self.use_cache:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("text"), str):
                return data
        except Exception:  # noqa: BLE001
            return None
        return None

    def _cache_put(self, key: str, payload: dict) -> None:
        if not self.use_cache:
            return
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        with self._cache_lock:
            os.replace(tmp, path)

    def _request_payload(self, messages: list[dict], *, max_tokens: int, temperature: float) -> dict:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if self.cfg.provider == "nvidia":
            if self.thinking:
                body["reasoning"] = True
                body["reasoning_budget"] = self.thinking_effort
                body["chat_template_kwargs"] = {"enable_thinking": True}
            else:
                body["reasoning_effort"] = "none"
        elif self.cfg.provider == "xunfei":
            # 控制变量：所有五个推理组统一 Spark X2.6，low + reasoning_budget=4000
            body["reasoning_effort"] = self.cfg.reasoning_effort or "low"
            if self.cfg.reasoning_budget:
                body["reasoning_budget"] = int(self.cfg.reasoning_budget)
        else:
            # Unsloth remote/local 只适合 reasoning_effort；不发送 NVIDIA 专属字段
            if self.thinking:
                body["reasoning_effort"] = self.cfg.reasoning_effort if self.cfg.reasoning_effort not in {"", "none"} else "low"
            else:
                body["reasoning_effort"] = self.cfg.reasoning_effort or "none"
        return body

    def chat(self, messages: list[dict], *, max_tokens: int | None = None, temperature: float | None = None) -> str:
        mt = int(max_tokens or self.cfg.max_tokens)
        temp = self.cfg.temperature if temperature is None else float(temperature)
        key = self._cache_key(messages, max_tokens=mt, temperature=temp)
        hit = self._cache_get(key)
        if hit is not None:
            self.usage.record(cached=True, pt=int(hit.get("prompt_tokens") or 0),
                              ct=int(hit.get("completion_tokens") or 0))
            return str(hit["text"])
        body = self._request_payload(messages, max_tokens=mt, temperature=temp)
        last_exc: Exception | None = None
        for attempt in range(2):
            t0 = time.time()
            try:
                r = self._session().post(self.cfg.chat_url, json=body, timeout=self.cfg.timeout)
                secs = time.time() - t0
                if r.status_code >= 400:
                    lower = r.text.lower()
                    # 兼容不支持 reasoning_effort 的 Unsloth 端点：只在参数报错时去掉重试一次
                    if "reasoning_effort" in lower and "reasoning_effort" in body and attempt == 0:
                        body = dict(body)
                        body.pop("reasoning_effort", None)
                        continue
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                data = r.json()
                msg = ((data.get("choices") or [{}])[0] or {}).get("message") or {}
                text = msg.get("content")
                if isinstance(text, list):
                    text = "".join(str(x.get("text") or "") for x in text if isinstance(x, dict))
                if not isinstance(text, str) or not text.strip():
                    # Spark 等 reasoning 模型可能把 max_tokens 全用于 thinking 导致空 content；
                    # 首次遇到时把 max_tokens 翻倍重试一次（最高 8192），避免整题退化。
                    finish = str(((data.get("choices") or [{}])[0] or {}).get("finish_reason") or "")
                    if self.cfg.provider == "xunfei" and attempt == 0 and mt < 8192:
                        mt = min(8192, mt * 2)
                        body = dict(body)
                        body["max_tokens"] = mt
                        continue
                    raise RuntimeError(
                        f"模型返回空 content（可能只返回 reasoning_content；finish={finish}）"
                    )
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                self.usage.record(cached=False, pt=pt, ct=ct, secs=secs)
                self._cache_put(key, {
                    "text": text,
                    "provider": self.cfg.provider,
                    "model": self.cfg.model,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                })
                return text
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                self.usage.record(cached=False, failed=True, secs=time.time() - t0)
                raise RuntimeError(f"LLM 调用失败（{self.cfg.display_name}）：{exc}") from exc
        raise RuntimeError(f"LLM 调用失败（{self.cfg.display_name}）：{last_exc}")

    def chat_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> dict:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                raw = self.chat(messages, max_tokens=max_tokens)
                parsed = parse_json(raw)
                if not isinstance(parsed, dict):
                    raise ValueError(f"期望 JSON object，得到 {type(parsed).__name__}")
                return parsed
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < retries:
                    messages = messages + [
                        {"role": "assistant", "content": "..."},
                        {"role": "user", "content": "上一条输出不合要求。请只返回严格 JSON object，不能有额外解释或 Markdown 围栏。"},
                    ]
        raise RuntimeError(f"LLM 未返回合法 JSON：{last_exc}")

    def health(self) -> dict:
        try:
            r = self._session().get(self.cfg.base_url.rstrip("/") + "/models", timeout=15)
            if r.status_code >= 400:
                return {"ok": False, "provider": self.cfg.provider, "status": r.status_code,
                        "base_url": self.cfg.base_url, "model": self.cfg.model}
            ids = [str(m.get("id") or "") for m in (r.json().get("data") or []) if isinstance(m, dict)]
            base_model = self.cfg.model.split(":")[0]
            matched = any(
                mid == self.cfg.model or mid == base_model or mid in self.cfg.model or base_model in mid
                for mid in ids
            )
            return {"ok": bool(matched or not ids), "provider": self.cfg.provider,
                    "status": 200, "base_url": self.cfg.base_url, "model": self.cfg.model,
                    "model_count": len(ids), "matched_model": matched}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "provider": self.cfg.provider, "error": str(exc)[:300],
                    "base_url": self.cfg.base_url, "model": self.cfg.model}
