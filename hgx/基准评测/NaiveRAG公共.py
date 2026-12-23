# -*- coding: utf-8 -*-
"""Naive RAG 公共组件：SiliconFlow BGE-M3 Embedding + BGE Reranker。

Naive RAG baseline 的完整检索链路：
    LangChain 切块 + InMemoryVectorStore 向量召回
        -> BGE-M3 embedding（.env 的 siliconflow_embedding_name）
        -> BGE-Reranker-v2-m3 重排（.env 的 siliconflow_model_name）
        -> 统一讯飞 Spark X2.6 回答器（公共.unified_rag_answer）

说明：
* 生成模型仍走远程讯飞 Spark X2.6，不在本模块里改 LLM provider；
* embedding / reranker 都带本地 TPM 限流，避免撞 SiliconFlow 的 500k TPM；
* reranker 失败时返回空列表，由 Adapter 退回 embedding 召回顺序。
"""
from __future__ import annotations

import random
import sys
import threading
import time
from typing import Any, Iterable

import requests
from langchain_core.embeddings import Embeddings

from .. import 配置 as config
from .HyperGraphRAG接口 import _嵌入限流器, _embedding_post, sf_embed_settings


class SiliconFlowBGE3Embeddings(Embeddings):
    """LangChain Embeddings 接口，底层调用 SiliconFlow BGE-M3（1024 维）。"""

    def __init__(
        self,
        *,
        model: str | None = None,
        dim: int | None = None,
        batch_size: int = 8,
        tpm: int = 420_000,
        rpm: int = 1_200,
        timeout: float = 180.0,
    ) -> None:
        self.base, self.key, self.model, self.dim = sf_embed_settings(model=model, dim=dim)
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self._limiter = _嵌入限流器(tpm=tpm, rpm=rpm)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        est = max(1, int(sum(max(1, len(str(t or ""))) for t in texts) / 3.0))
        rid = self._limiter.acquire(est)
        try:
            vectors, usage = _embedding_post(
                self.base, self.key, self.model,
                [str(t or "unknown")[:4000] for t in texts],
                timeout=self.timeout,
            )
            self._limiter.settle(rid, usage or est)
            return vectors
        except Exception:
            self._limiter.settle(rid, est)
            raise

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        items = [str(t or "unknown") for t in texts]
        out: list[list[float]] = []
        for i in range(0, len(items), self.batch_size):
            out.extend(self._embed_batch(items[i : i + self.batch_size]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([str(text or "unknown")])[0]

    def stats(self) -> dict:
        return {
            "model": self.model,
            "dim": self.dim,
            "batch_size": self.batch_size,
            **self._limiter.stats(),
        }


def sf_rerank_settings() -> tuple[str, str, str]:
    """读取 .env 的 SiliconFlow BGE-Reranker：endpoint 本身就是 .../v1/rerank。"""
    env = config.load_env()
    endpoint = str(
        env.get("siliconflow_api_base") or "https://api.siliconflow.cn/v1/rerank"
    ).strip()
    key = str(env.get("siliconflow_api_key") or "").strip()
    model = str(env.get("siliconflow_model_name") or "BAAI/bge-reranker-v2-m3").strip()
    return endpoint, key, model


class 硅基流动重排器:
    """BGE-Reranker 同步客户端（线程安全，含 TPM 限流与 429 重试）。"""

    def __init__(
        self,
        *,
        model: str | None = None,
        doc_chars: int = 1200,
        candidates: int = 32,
        top_n: int = 8,
        timeout: float = 45.0,
        tpm: int = 420_000,
        rpm: int = 1_200,
    ) -> None:
        endpoint, key, default_model = sf_rerank_settings()
        self.endpoint = endpoint
        self.key = key
        self.model = str(model or default_model).strip()
        self.doc_chars = max(200, min(4000, int(doc_chars)))
        self.candidates = max(1, int(candidates))
        self.top_n = max(1, int(top_n))
        self.timeout = max(5.0, float(timeout))
        self._limiter = _嵌入限流器(tpm=tpm, rpm=rpm)
        self._lock = threading.Lock()
        self._stats = {
            "calls": 0, "failed": 0, "documents": 0,
            "seconds": 0.0, "tokens_estimated": 0,
        }

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> list[dict]:
        docs = [str(d or "")[: self.doc_chars] for d in list(documents)[: self.candidates]]
        if not docs or not self.key:
            return []
        n = max(1, min(int(top_n or self.top_n), len(docs)))
        q = str(query or "")[:1200]
        est = max(1, int((len(q) + sum(len(d) + 1 for d in docs)) / 3.0))
        body = {
            "model": self.model,
            "query": q,
            "documents": docs,
            "top_n": n,
        }
        headers = {
            "Authorization": "Bearer " + self.key,
            "Content-Type": "application/json",
        }
        t0 = time.time()
        rid = self._limiter.acquire(est)
        try:
            r = None
            for attempt in range(3):
                try:
                    r = requests.post(
                        self.endpoint,
                        json=body,
                        headers=headers,
                        timeout=self.timeout,
                    )
                    if r.status_code == 429:
                        if attempt < 2:
                            time.sleep((attempt + 1) * 2.0 + random.uniform(0.0, 1.0))
                            continue
                    r.raise_for_status()
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep((attempt + 1) * 1.5 + random.uniform(0.0, 0.8))
            if r is None:
                raise RuntimeError("rerank 请求未发出")
            data = r.json()
            results: list[dict] = []
            for item in data.get("results") or []:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                score = item.get("relevance_score")
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= len(docs):
                    continue
                try:
                    score = float(score)
                except Exception:  # noqa: BLE001
                    continue
                results.append({"index": idx, "relevance_score": score})
            results.sort(key=lambda x: -x["relevance_score"])
            return results[:n]
        except Exception as exc:  # noqa: BLE001
            print(
                f"[NaiveRAG] Reranker 失败，退回向量召回顺序：{type(exc).__name__}: {exc}",
                file=sys.stderr, flush=True,
            )
            return []
        finally:
            self._limiter.settle(rid, est)
            with self._lock:
                self._stats["calls"] += 1
                self._stats["documents"] += len(docs)
                self._stats["seconds"] += round(time.time() - t0, 3)
                self._stats["tokens_estimated"] += est
                if not r or not getattr(r, "ok", False):
                    self._stats["failed"] += 1

    def stats(self) -> dict:
        with self._lock:
            out = dict(self._stats)
        out.update({
            "model": self.model,
            "endpoint": self.endpoint,
            "doc_chars": self.doc_chars,
            "candidates": self.candidates,
            "top_n": self.top_n,
            **self._limiter.stats(),
        })
        return out
