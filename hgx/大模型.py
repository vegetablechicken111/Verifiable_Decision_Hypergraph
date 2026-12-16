# -*- coding: utf-8 -*-
"""本地 OpenAI 兼容接口的最小客户端。

项目只依赖 ``requests``，不安装 ``openai`` 包。这个模块在原接口之上补了三种能力：

1. **按内容寻址的磁盘缓存**：同样的提示词和生成参数不再重复请求模型；
2. **JSON 修复**：小模型经常在 JSON 外包一层解释文字，这里会尽量抽出真正可用的 JSON；
3. **并发控制**：用线程池限制同时发出的请求数，避免压垮本地模型服务。

命令行用法（间接调用）：

    python main.py doctor                     # 检查接口是否可达
    python main.py extract --workers 4        # 抽取，默认使用缓存
    python main.py extract --no-cache         # 强制重新请求模型
    python main.py extract --mock             # 只读缓存，未命中就报错

关于“断点续传”的准确说法：这里的缓存只保存**单次大模型回答**。中断后重跑
会从头遍历所有批次，但已经缓存过的回答会直接返回。它不保存批次游标，也不是
把部分结果写入输出文件后从中断处继续。

注意：当前缓存键包含模型名、提示词版本、消息内容和 ``max_tokens/temperature``，
但**不包含** ``reasoning_effort``。因此只修改推理强度不会让旧缓存失效。
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import requests

from . import 配置 as config

# 提示词版本。改了提示词内容（例如把章节/COR/LOE 加进 ITEM 前缀）就要升号，
# 否则旧缓存会按“内容相同”被命中，拿到旧提示词下生成的回答。
PROMPT_VERSION = "v5"


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, *, cached: bool, pt: int = 0, ct: int = 0, secs: float = 0.0) -> None:
        with self._lock:
            self.calls += 1
            if cached:
                self.cached += 1
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.seconds += secs

    def fail(self) -> None:
        with self._lock:
            self.failed += 1

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "cached": self.cached,
            "failed": self.failed,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 1),
        }


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```(?:json|JSON)?\s*(.*?)\s*```$", text, re.S)
    if m:
        return m.group(1).strip()
    return text


def _balanced_slice(text: str, open_ch: str, close_ch: str) -> str | None:
    start = text.find(open_ch)
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_json(text: str) -> object:
    """尽最大努力从小模型的回复里抽出 JSON。

    依次尝试：去掉 Markdown 代码围栏 -> 直接 ``json.loads`` -> 找最外层花括号或
    方括号 -> 修复结尾多余逗号。都失败时抛 ``ValueError``，由上层重试。
    """
    if text is None:
        raise ValueError("empty response")
    body = _strip_fences(text)
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        pass
    # 优先找 JSON 对象 {...}；找不到再退而求其次找数组 [...]。
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        章节切分 = _balanced_slice(body, open_ch, close_ch)
        if not 章节切分:
            continue
        for candidate in (章节切分, re.sub(r",\s*([}\]])", r"\1", 章节切分)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    raise ValueError("no parseable JSON in response")


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        cache_dir: Path | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: int = 300,
        workers: int = 4,
        use_cache: bool = True,
        mock: bool = False,
        reasoning_effort: str | None = None,
        enable_thinking: bool = False,
        thinking_budget: int = 1000,
        send_thinking: bool | None = None,
    ) -> None:
        env = config.load_env()
        provider = (env.get("model_provider") or "local").strip().lower()
        use_remote = provider == "remote"
        if base_url is None and use_remote:
            base_url = env["remote_api_base"]
            api_key = api_key if api_key is not None else env["remote_api_key"]
            model = model or env["remote_model_name"]
            if reasoning_effort is None:
                reasoning_effort = env.get("remote_reasoning_effort") or "low"
        self.base_url = (base_url or env["local_api_base"]).rstrip("/")
        self.api_key = api_key if api_key is not None else env["local_api_key"]
        self.model = model or (env["remote_model_name"] if use_remote else env["local_api_model"])
        self.reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else (env.get("reasoning_effort") or "").strip() or None
        )
        # Remote Unsloth 只认 reasoning_effort，不认 SiliconFlow 的 thinking 字段。
        if send_thinking is None:
            send_thinking = not use_remote
        self.send_thinking = bool(send_thinking)
        self.cache_dir = cache_dir or config.CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget
        self.timeout = timeout
        self.workers = max(1, workers)
        self.use_cache = use_cache
        self.mock = mock
        self.usage = Usage()
        self._local = threading.local()
        self._json_mode = True

    # ------------------------------ HTTP 会话相关 ------------------------------
    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update(
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                }
            )
            self._local.session = s
        return s

    def _cache_key(self, messages: list[dict], extra: dict) -> str:
        """根据提示词内容生成 SHA256 缓存键。

        当前参与散列的是：模型名、提示词版本 ``PROMPT_VERSION``、完整消息列表，
        以及 ``extra`` 中的生成参数。文件按前两位十六进制分目录存放，避免单个
        文件夹里塞进太多文件。

        再次强调：``reasoning_effort`` 不在这里，因此只改它不会让旧缓存失效。
        """
        payload = json.dumps(
            {
                "model": self.model,
                "v": PROMPT_VERSION,
                "messages": messages,
                "extra": extra,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key[:2]}" / f"{key}.json"

    def _read_cache(self, key: str) -> str | None:
        if not self.use_cache:
            return None
        p = self._cache_path(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))["content"]
            except Exception:
                return None
        return None

    def _write_cache(self, key: str, content: str, messages: list[dict]) -> None:
        if not self.use_cache:
            return
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {"model": self.model, "content": content, "prompt": messages[-1]["content"][:2000]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def chat(self, messages: list[dict], *, max_tokens: int | None = None, retries: int = 3) -> str:
        """发送一次对话请求，优先返回磁盘缓存里的旧回答。

        流程：先算缓存键并查缓存 -> 命中直接返回 -> 未命中则构造请求体并发送
        HTTP POST -> 成功后写回缓存。失败时按 1、2、4、8 秒退避重试。
        如果服务端不支持 JSON 模式（400），会自动去掉 ``response_format`` 再试。
        """
        extra = {"max_tokens": max_tokens or self.max_tokens,
                 "temperature": self.temperature}
        if self.send_thinking:
            extra["enable_thinking"] = self.enable_thinking
            extra["thinking_budget"] = self.thinking_budget
        key = self._cache_key(messages, extra)
        cached = self._read_cache(key)
        if cached is not None:
            self.usage.add(cached=True)
            return cached
        if self.mock:
            raise RuntimeError("mock mode has no cached answer for this prompt")

        body: dict = {"model": self.model, "messages": messages, **extra}
        # SiliconFlow 约定：两个字段放在请求体顶层；Remote Unsloth 不发送。
        if self.send_thinking:
            body["enable_thinking"] = self.enable_thinking
            body["thinking_budget"] = self.thinking_budget
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort.lower()
        if self._json_mode:
            body["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(retries):
            started = time.time()
            try:
                resp = self._session().post(
                    f"{self.base_url}/chat/completions", json=body, timeout=self.timeout
                )
                if resp.status_code == 400 and "response_format" in body:
                    # 服务端不支持 JSON 模式：记录这个事实，去掉该参数后在当前循环里重试。
                    self._json_mode = False
                    body.pop("response_format", None)
                    continue
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                self.usage.add(
                    cached=False,
                    pt=int(usage.get("prompt_tokens") or 0),
                    ct=int(usage.get("completion_tokens") or 0),
                    secs=time.time() - started,
                )
                self._write_cache(key, content, messages)
                return content
            except Exception as exc:  # noqa: BLE001 - retried below
                last_err = exc
                time.sleep(min(2 ** attempt, 8))
        self.usage.fail()
        raise RuntimeError(f"LLM call failed after {retries} attempts: {last_err}")

    def chat_json(
        self, system: str, user: str, *, max_tokens: int | None = None, retries: int = 2
    ) -> object:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                raw = self.chat(messages, max_tokens=max_tokens)
                return parse_json(raw)
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < retries:
                    messages = messages + [
                        {"role": "assistant", "content": "..."},
                        {
                            "role": "user",
                            "content": "That was not valid JSON. Reply with STRICT JSON only, no prose.",
                        },
                    ]
        raise RuntimeError(f"no valid JSON after retries: {last}")

    def map(self, fn, items, *, desc: str = "") -> list:
        """对 ``items`` 并发执行 ``fn``，但返回结果顺序与输入顺序一致。

        ``desc`` 目前只作为参数保留，不影响执行结果。
        """
        if not items:
            return []
        if self.workers <= 1:
            return [fn(x) for x in items]
        results: list = [None] * len(items)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
            for fut, i in futures.items():
                results[i] = fut.result()
        return results

    def health(self) -> dict:
        try:
            r = self._session().get(f"{self.base_url}/models", timeout=10)
            r.raise_for_status()
            ids = [m.get("id") for m in r.json().get("data", [])]
            return {"ok": True, "models": ids, "model": self.model}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc), "model": self.model}
