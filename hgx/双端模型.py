# -*- coding: utf-8 -*-
"""双端模型任务池：本地 35B 与远程 35B 从同一任务池抢活。

每个请求在调用时选择一个有空闲并发槽的端点；
本地/远程各自有独立并发上限（local_llm_workers / remote_llm_workers）。
一个端点失败自动换另一个端点重试。
"""
from __future__ import annotations

import threading
from typing import Any

from . import 配置
from .大模型 import LLMClient


class DualEndpointClient:
    def __init__(self, *, use_cache: bool = True, mock: bool = False,
                 max_tokens: int = 4000, reasoning_effort: str | None = None,
                 workers: int = 4):
        env = 配置.load_env()
        self.workers = workers
        self._clients: list[tuple[str, LLMClient, threading.Semaphore]] = []
        # local_llm_workers=0 关闭本地端点（remote only）；remote_llm_workers=0 关闭远程。
        local_workers = int(env.get("local_llm_workers", max(1, workers // 2)))
        remote_workers = int(env.get("remote_llm_workers", workers))
        if env.get("local_api_base") and local_workers > 0 and not mock:
            c = LLMClient(
                base_url=env["local_api_base"],
                api_key=env.get("local_api_key"),
                model=env.get("local_api_model"),
                reasoning_effort=(reasoning_effort if reasoning_effort is not None
                                  else (env.get("local_reasoning_effort")
                                        or env.get("reasoning_effort") or "low")),
                send_thinking=False,
                workers=1, use_cache=use_cache, mock=False,
                max_tokens=max_tokens,
            )
            self._clients.append(("local", c, threading.Semaphore(local_workers)))
        if (env.get("remote_api_base") and env.get("remote_api_key")
                and remote_workers > 0 and not mock):
            c = LLMClient(
                base_url=env["remote_api_base"],
                api_key=env["remote_api_key"],
                model=env.get("remote_model_name"),
                reasoning_effort=(reasoning_effort if reasoning_effort is not None
                                  else (env.get("remote_reasoning_effort") or "low")),
                send_thinking=False,
                workers=1, use_cache=use_cache, mock=False,
                max_tokens=max_tokens,
            )
            self._clients.append(("remote", c, threading.Semaphore(remote_workers)))
        if not self._clients:
            # 兜底：至少保留现有单端点逻辑
            c = LLMClient(use_cache=use_cache, mock=mock, max_tokens=max_tokens,
                          reasoning_effort=reasoning_effort, workers=workers)
            self._clients.append(("default", c, threading.Semaphore(max(1, workers))))
        self._rr = 0
        self._lock = threading.Lock()
        self.model = "+".join(c.model for _, c, _ in self._clients)
        self.base_url = " + ".join(c.base_url for _, c, _ in self._clients)
        self.calls = 0

    def _acquire(self):
        n = len(self._clients)
        with self._lock:
            start = self._rr
            self._rr = (self._rr + 1) % n
        # 优先非阻塞抢空闲槽；都没有就退回第一个端点阻塞等待
        for k in range(n):
            idx = (start + k) % n
            name, c, sem = self._clients[idx]
            if sem.acquire(blocking=False):
                return name, c, sem
        idx = start
        name, c, sem = self._clients[idx]
        sem.acquire()
        return name, c, sem

    def chat_json(self, system: str, user: str, **kw) -> Any:
        last: Exception | None = None
        n = len(self._clients)
        for attempt in range(n):
            name, c, sem = self._acquire()
            try:
                with self._lock:
                    self.calls += 1
                return c.chat_json(system, user, **kw)
            except Exception as exc:  # noqa: BLE001
                last = exc
                continue
            finally:
                sem.release()
        if last:
            raise last
        raise RuntimeError("no endpoint available")

    def chat(self, messages: list[dict], **kw) -> str:
        last: Exception | None = None
        for _ in range(len(self._clients)):
            name, c, sem = self._acquire()
            try:
                with self._lock:
                    self.calls += 1
                return c.chat(messages, **kw)
            except Exception as exc:  # noqa: BLE001
                last = exc
                continue
            finally:
                sem.release()
        if last:
            raise last
        raise RuntimeError("no endpoint available")

    def health(self) -> dict:
        details = []
        ok = False
        for name, c, _ in self._clients:
            h = c.health()
            details.append({"name": name, "ok": h.get("ok"), "error": h.get("error")})
            ok = ok or bool(h.get("ok"))
        return {"ok": ok, "endpoints": details}
