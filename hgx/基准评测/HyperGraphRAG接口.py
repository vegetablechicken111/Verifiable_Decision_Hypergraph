# -*- coding: utf-8 -*-
"""HyperGraphRAG 公共接口：加载官方包、讯飞 LLM 适配、SiliconFlow Embedding 适配。

为什么单独放一层：
* 官方仓库在 ``D:\\HyperGraphRAG``（可用环境变量 ``HYPERGRAPHRAG_ROOT`` 覆盖），
  不把它的源码复制进本项目，避免重复维护；
* 官方 ``llm.py`` 顶层会 import 未使用的 ``aioboto3``；本机不需要 Bedrock，
  缺失时注入一个占位模块，避免为一个不会调用的后端安装整套 AWS SDK；
* 官方 ``HyperGraphRAG.__post_init__`` 会在当前目录创建 ``hypergraphrag.log``，
  这里屏蔽该文件日志，避免污染项目根目录；
* HyperGraphRAG 原版只使用 embedding（entities / hyperedges / chunks 三个向量库），
  没有 reranker 接口；因此这里只复用 ``.env`` 里的 BGE-M3 embedding，
  不伪造 reranker。

模型约定：
* 建图 LLM：默认 ``spark-x2.6-4b``（由构建脚本传入 XunfeiClient）；
* 查询/回答 LLM：沿用基准评测统一的 XunfeiClient（Spark X2.6）；
* Embedding：``.env`` 的 ``siliconflow_embedding_name``（默认 ``BAAI/bge-m3``，1024 维）。
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import os
import sys
import threading
import time
import types
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import 配置 as config

DEFAULT_HYPERGRAPHRAG_ROOT = Path(r"D:\HyperGraphRAG")
KG_HYPERGRAPHRAG = config.ROOT / "kg" / "hypergraphrag"


def resolve_repo_root(path: str | Path | None = None) -> Path:
    raw = path or os.environ.get("HYPERGRAPHRAG_ROOT") or DEFAULT_HYPERGRAPHRAG_ROOT
    root = Path(raw).expanduser().resolve()
    if not (root / "hypergraphrag").is_dir():
        raise RuntimeError(
            f"找不到 HyperGraphRAG 源码目录：{root}（该目录下应包含 hypergraphrag/）；"
            "可用 --repo-root 或环境变量 HYPERGRAPHRAG_ROOT 指定"
        )
    return root


def ensure_importable(repo_root: str | Path | None = None):
    """返回已可导入的 hypergraphrag 包，并处理缺失 aioboto3 / 日志文件问题。"""
    root = resolve_repo_root(repo_root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if importlib.util.find_spec("aioboto3") is None and "aioboto3" not in sys.modules:
        stub = types.ModuleType("aioboto3")
        # 有些库（transformers / importlib）会用 find_spec 检查已加载模块，
        # __spec__ 为 None 会触发 ValueError；给占位模块补一个合法 spec。
        from importlib.machinery import ModuleSpec

        stub.__spec__ = ModuleSpec("aioboto3", loader=None)

        def _missing_session(*args: Any, **kwargs: Any):
            raise RuntimeError(
                "当前环境未安装 aioboto3；HyperGraphRAG 只使用 JSON/NanoVectorDB，"
                "Bedrock 分支不会被调用"
            )

        stub.Session = _missing_session  # type: ignore[attr-defined]
        sys.modules["aioboto3"] = stub
    hg = importlib.import_module("hypergraphrag")
    hyper_mod = importlib.import_module("hypergraphrag.hypergraphrag")
    if not getattr(hyper_mod, "_hgx_logger_patched", False):
        # 官方会在 cwd 写 hypergraphrag.log；这里只保留内存 logger
        hyper_mod.set_logger = lambda *_a, **_k: None
        hyper_mod._hgx_logger_patched = True
    for name in ("hypergraphrag", "nano-vectordb", "nano_vectordb"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return hg


def sf_embed_settings(
    *,
    model: str | None = None,
    dim: int | None = None,
) -> tuple[str, str, str, int]:
    """读取 .env 的 SiliconFlow BGE-M3 embedding 配置。

    返回 ``(base_url, api_key, model, embedding_dim)``。
    ``siliconflow_api_base`` 目前是 rerank 地址（.../v1/rerank），
    这里去掉 ``/rerank`` 得到 .../v1，再拼 ``/embeddings``。
    """
    env = config.load_env()
    raw_base = str(
        env.get("siliconflow_api_base") or "https://api.siliconflow.cn/v1/rerank"
    ).strip()
    base = raw_base.replace("/rerank", "").rstrip("/")
    key = str(env.get("siliconflow_api_key") or "").strip()
    embed_model = str(
        model
        or env.get("siliconflow_embedding_name")
        or env.get("siliconflow_embedding_model")
        or "BAAI/bge-m3"
    ).strip()
    try:
        embed_dim = int(dim or env.get("siliconflow_embedding_dim") or 1024)
    except Exception:
        embed_dim = 1024
    if not key:
        raise RuntimeError("缺少 siliconflow_api_key，无法调用 BGE-M3 embedding")
    return base, key, embed_model, embed_dim


class _嵌入限流器:
    """SiliconFlow BGE-M3 的本地 TPM/RPM 滑动窗口限流器。

    为什么需要它：BGE-M3 L0 的 TPM 是 500,000、RPM 是 2,000。
    HyperGraphRAG 会把几百个 batch 同时丢给 embedding_func；若只靠 429 退避，
    会出现长时间空转。这里在发请求前预约 token，收到 usage 后再按实际值结算。
    """

    def __init__(self, tpm: int = 420_000, rpm: int = 1_200) -> None:
        self.tpm = max(1, int(tpm))
        self.rpm = max(1, int(rpm))
        self._tokens: deque[tuple[float, int, int]] = deque()
        self._reqs: deque[tuple[float, int]] = deque()
        self._next_id = 0
        self._cond = threading.Condition()

    def _purge(self, now: float) -> None:
        while self._tokens and now - self._tokens[0][0] >= 60.0:
            self._tokens.popleft()
        while self._reqs and now - self._reqs[0][0] >= 60.0:
            self._reqs.popleft()

    def acquire(self, tokens: int) -> int:
        tokens = max(1, int(tokens))
        while True:
            with self._cond:
                now = time.time()
                self._purge(now)
                used = sum(t for _, t, _ in self._tokens)
                if used + tokens <= self.tpm and len(self._reqs) + 1 <= self.rpm:
                    rid = self._next_id
                    self._next_id += 1
                    self._tokens.append((now, tokens, rid))
                    self._reqs.append((now, rid))
                    return rid
                wait_token = (
                    self._tokens[0][0] + 60.0 - now + 0.05 if self._tokens else 0.05
                )
                wait_req = (
                    self._reqs[0][0] + 60.0 - now + 0.05 if self._reqs else 0.05
                )
                wait = max(0.05, min(wait_token, wait_req))
            time.sleep(wait)

    def settle(self, rid: int, actual_tokens: int) -> None:
        actual = max(1, int(actual_tokens))
        with self._cond:
            self._tokens = deque(
                (ts, actual if r == rid else t, r)
                for ts, t, r in self._tokens
            )
            self._cond.notify_all()

    def stats(self) -> dict:
        with self._cond:
            now = time.time()
            self._purge(now)
            return {
                "tpm_limit": self.tpm,
                "rpm_limit": self.rpm,
                "tokens_in_window": sum(t for _, t, _ in self._tokens),
                "requests_in_window": len(self._reqs),
            }


def _embedding_post(
    base: str,
    key: str,
    model: str,
    texts: list[str],
    *,
    timeout: float = 180.0,
    retries: int = 6,
) -> tuple[list[list[float]], int]:
    import requests

    payload = {"model": model, "input": [str(t or "unknown")[:4000] for t in texts]}
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    last: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            r = requests.post(
                base + "/embeddings",
                json=payload,
                headers=headers,
                timeout=timeout,
            )
            if r.status_code == 429:
                last = RuntimeError("HTTP 429: Too Many Requests")
                time.sleep(min(12.0, 2.0 + attempt * 1.5))
                continue
            r.raise_for_status()
            data = r.json()
            items = sorted(data.get("data") or [], key=lambda d: int(d.get("index", 0)))
            if len(items) != len(texts):
                raise RuntimeError(
                    f"embedding 返回数量不匹配：期望 {len(texts)}，得到 {len(items)}"
                )
            usage = int((data.get("usage") or {}).get("total_tokens") or 0)
            vectors = [list(map(float, it["embedding"])) for it in items]
            return vectors, usage
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt + 1 < retries:
                time.sleep(min(8.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"SiliconFlow embedding 请求失败：{last}")


def make_embed_func(
    *,
    model: str | None = None,
    dim: int | None = None,
    batch_size: int = 8,
    timeout: float = 180.0,
    tpm: int = 420_000,
    rpm: int = 1_200,
    chars_per_token: float = 3.0,
) -> tuple[Callable, str, int]:
    """返回 ``(async_embed_func, model, dim)``，供 HyperGraphRAG EmbeddingFunc 包装。

    * 每批默认 8 条，避免单次请求过大；
    * 发送前用本地 TPM/RPM 滑动窗口预约，收到 usage 后按实际值结算；
    * 失败时二分重试；单条过长时逐步截短。
    """
    base, key, embed_model, embed_dim = sf_embed_settings(model=model, dim=dim)
    batch_size = max(1, int(batch_size))
    chars_per_token = max(1.0, float(chars_per_token))
    limiter = _嵌入限流器(tpm=tpm, rpm=rpm)

    def estimate(texts: list[str]) -> int:
        return max(1, int(sum(max(1, len(t)) for t in texts) / chars_per_token))

    async def _call(texts: list[str]) -> list[list[float]]:
        est = estimate(texts)
        rid = limiter.acquire(est)
        try:
            vectors, usage = await asyncio.to_thread(
                _embedding_post, base, key, embed_model, texts, timeout=timeout
            )
            limiter.settle(rid, usage or est)
            return vectors
        except Exception:
            limiter.settle(rid, est)
            raise

    async def do_batch(texts: list[str]) -> list[list[float]]:
        try:
            return await _call(texts)
        except Exception:
            if len(texts) <= 1:
                item = str(texts[0] if texts else "unknown")
                for limit in (2000, 800, 300):
                    try:
                        return await _call([item[:limit] or "unknown"])
                    except Exception:
                        continue
                raise
            mid = max(1, len(texts) // 2)
            return await do_batch(texts[:mid]) + await do_batch(texts[mid:])

    async def embed_func(texts: list[str], **kwargs: Any):
        items = [str(t or "unknown") for t in list(texts or [])] or ["unknown"]
        out: list[list[float]] = []
        for i in range(0, len(items), batch_size):
            out.extend(await do_batch(items[i : i + batch_size]))
        return np.asarray(out, dtype="float32")

    setattr(embed_func, "limiter", limiter)
    return embed_func, embed_model, embed_dim


def make_llm_func(
    client: Any,
    *,
    default_max_tokens: int = 8192,
) -> Callable:
    """把同步 XunfeiClient 包装成 HyperGraphRAG 需要的异步 llm_model_func。

    官方调用约定：``llm_func(prompt, system_prompt=..., history_messages=..., **kwargs)``；
    其中 ``hashing_kv`` 是官方部分参数，忽略即可（我们使用 XunfeiClient 自己的缓存）。
    """

    async def llm_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict] | None = None,
        **kwargs: Any,
    ) -> str:
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": str(system_prompt)})
        for m in history_messages or []:
            if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
                messages.append({"role": m["role"], "content": str(m["content"])})
        messages.append({"role": "user", "content": str(prompt or "")})
        mt = int(kwargs.get("max_tokens") or default_max_tokens)
        return await asyncio.to_thread(client.chat, messages, max_tokens=mt)

    return llm_func


def create_rag(
    working_dir: str | Path,
    *,
    client: Any,
    workers: int = 4,
    max_tokens: int = 8192,
    chunk_token_size: int = 1200,
    chunk_overlap_token_size: int = 100,
    gleaning: int = 2,
    embedding_batch_num: int = 8,
    embedding_func_max_async: int = 4,
    embedding_tpm: int = 420_000,
    embedding_rpm: int = 1_200,
    embedding_model: str | None = None,
    embedding_dim: int | None = None,
    addon_params: dict | None = None,
    repo_root: str | Path | None = None,
    embed_bundle: tuple[Callable, str, int] | None = None,
):
    """创建（或加载已有工作区的）HyperGraphRAG 实例。"""
    hg = ensure_importable(repo_root)
    from hypergraphrag.utils import EmbeddingFunc

    if embed_bundle is None:
        embed_bundle = make_embed_func(
            model=embedding_model,
            dim=embedding_dim,
            batch_size=max(1, int(embedding_batch_num)),
            tpm=embedding_tpm,
            rpm=embedding_rpm,
        )
    embed_func, embed_model, embed_dim = embed_bundle
    llm_func = make_llm_func(client, default_max_tokens=max_tokens)
    work = Path(working_dir)
    work.mkdir(parents=True, exist_ok=True)
    rag = hg.HyperGraphRAG(
        working_dir=str(work),
        llm_model_func=llm_func,
        llm_model_name=client.settings.model,
        llm_model_max_async=max(1, int(workers)),
        llm_model_max_token_size=32768,
        embedding_func=EmbeddingFunc(
            embedding_dim=int(embed_dim),
            max_token_size=8192,
            func=embed_func,
            concurrent_limit=max(1, int(embedding_func_max_async)),
        ),
        embedding_batch_num=max(1, int(embedding_batch_num)),
        embedding_func_max_async=max(1, int(embedding_func_max_async)),
        chunk_token_size=max(100, int(chunk_token_size)),
        chunk_overlap_token_size=max(0, int(chunk_overlap_token_size)),
        entity_extract_max_gleaning=max(0, int(gleaning)),
        addon_params=dict(addon_params or {"language": "English"}),
        enable_llm_cache=False,
        log_level=logging.WARNING,
    )
    # 把本次实际使用的模型信息挂到对象上，便于构建摘要/统计读取
    rag._hgx_model_info = {
        "llm_model": client.settings.model,
        "embedding_model": embed_model,
        "embedding_dim": int(embed_dim),
    }
    return rag
