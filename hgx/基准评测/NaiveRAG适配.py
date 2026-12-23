# -*- coding: utf-8 -*-
"""基准评测适配器：Naive RAG（完整向量召回 + BGE Reranker 重排）+ 讯飞 Spark X2.6。

与 GraphRAG / LightRAG / HyperGraphRAG 的区别：
* 不做图结构，不做社区摘要，不做多跳；
* 完整检索链路保留：
    LangChain 切块 -> BGE-M3 向量召回 top_k -> BGE-Reranker-v2-m3 重排 top_n
* 生成仍走远程讯飞 Spark X2.6 + 统一 JSON schema（公共.unified_rag_answer）；
* 按 select_books 路由到对应指南工作区，与其它 RAG 基线保持一致。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from langchain_core.vectorstores import InMemoryVectorStore

from .公共 import (
    KG_NAIVERAG,
    error_row,
    make_row,
    select_books,
    unified_rag_answer,
)
from .模型 import XunfeiClient
from .NaiveRAG公共 import SiliconFlowBGE3Embeddings, 硅基流动重排器


class NaiveRAG适配器:
    system = "naive_rag"

    def __init__(
        self,
        *,
        workers: int = 4,
        client: XunfeiClient | None = None,
        on_result: Callable[[dict], None] | None = None,
        max_context_chars: int = 24000,
        nr_root: Path | None = None,
        answer_max_tokens: int = 8192,
        recall_top_k: int = 32,
        rerank_top_k: int = 8,
        rerank_candidates: int = 32,
        rerank_doc_chars: int = 1200,
        rerank_model: str | None = None,
        rerank_min_score: float = 0.0,
        rerank_timeout: float = 45.0,
        rerank_tpm: int = 420_000,
        rerank_rpm: int = 1_200,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.client = client or XunfeiClient()
        self.on_result = on_result
        self.max_context_chars = int(max_context_chars)
        self.nr_root = Path(nr_root) if nr_root else KG_NAIVERAG
        self.answer_max_tokens = int(answer_max_tokens)
        self.recall_top_k = max(1, int(recall_top_k))
        self.rerank_top_k = max(1, int(rerank_top_k))
        self.rerank_candidates = max(1, int(rerank_candidates))
        self.rerank_min_score = max(0.0, float(rerank_min_score))
        self.embeddings = SiliconFlowBGE3Embeddings(
            model=embedding_model,
            dim=embedding_dim,
        )
        self.reranker = 硅基流动重排器(
            model=rerank_model,
            doc_chars=rerank_doc_chars,
            candidates=self.rerank_candidates,
            top_n=self.rerank_top_k,
            timeout=rerank_timeout,
            tpm=rerank_tpm,
            rpm=rerank_rpm,
        )
        self._stores: dict[str, InMemoryVectorStore] = {}
        self._store_lock = threading.RLock()
        self._row_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stats = {"queries": 0, "errors": 0, "empty_contexts": 0}

    def _ensure_store(self, book: str) -> InMemoryVectorStore:
        with self._store_lock:
            store = self._stores.get(book)
            if store is not None:
                return store
            path = self.nr_root / book / "vector_store.json"
            if not path.exists():
                raise FileNotFoundError(
                    f"Naive RAG 向量库不存在：{path}；先运行 python 构建NaiveRAG.py --books all"
                )
            store = InMemoryVectorStore.load(str(path), embedding=self.embeddings)
            self._stores[book] = store
            return store

    def _retrieve(
        self, q: dict, books: list[str]
    ) -> tuple[str, list[str], list[str], dict]:
        query = f"{q.get('vignette') or ''}\n问题：{q.get('question') or ''}"
        candidates: list[dict] = []
        used_books: list[str] = []
        warnings: list[str] = []

        for book in books:
            try:
                store = self._ensure_store(book)
                hits = store.similarity_search_with_score(query, k=self.recall_top_k)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"{book}: {type(exc).__name__}: {exc}")
                continue
            if hits:
                used_books.append(book)
            for doc, score in hits:
                candidates.append({
                    "book": book,
                    "doc": doc,
                    "recall_score": float(score),
                })

        if not candidates:
            return "", used_books, warnings, {
                "recall_candidates": 0, "rerank_selected": 0, "rerank_fallback": False,
            }

        candidates.sort(key=lambda x: -x["recall_score"])
        candidates = candidates[: self.rerank_candidates]
        doc_texts = [str(c["doc"].page_content or "") for c in candidates]
        reranked = self.reranker.rerank(query, doc_texts, top_n=self.rerank_top_k)
        selected: list[dict] = []
        rerank_fallback = not bool(reranked)
        if reranked:
            seen: set[int] = set()
            for item in reranked:
                idx = item.get("index")
                score = item.get("relevance_score")
                if isinstance(idx, bool) or not isinstance(idx, int):
                    continue
                if idx < 0 or idx >= len(candidates) or idx in seen:
                    continue
                try:
                    score = float(score)
                except Exception:  # noqa: BLE001
                    score = None
                if self.rerank_min_score and score is not None and score < self.rerank_min_score:
                    continue
                seen.add(idx)
                chosen = dict(candidates[idx])
                chosen["rerank_score"] = score
                selected.append(chosen)
                if len(selected) >= self.rerank_top_k:
                    break
        if not selected:
            rerank_fallback = True
            selected = [
                {**c, "rerank_score": None}
                for c in candidates[: self.rerank_top_k]
            ]

        blocks: list[str] = []
        for rank, cand in enumerate(selected, 1):
            doc = cand["doc"]
            meta = doc.metadata or {}
            chunk_id = str(meta.get("chunk_id") or getattr(doc, "id", "") or "")
            header = (
                f"[rank {rank}] book={cand['book']} chunk={chunk_id} "
                f"recall={cand['recall_score']:.4f}"
            )
            if cand.get("rerank_score") is not None:
                header += f" rerank={float(cand['rerank_score']):.4f}"
            blocks.append(header + "\n" + str(doc.page_content or ""))
        context = (
            "===== Naive RAG 检索上下文（BGE-M3 向量召回 + BGE Reranker 重排） =====\n"
            + "\n\n".join(blocks)
        )
        if not context.strip():
            warnings.append("empty_context")
            with self._stats_lock:
                self._stats["empty_contexts"] += 1
        return context, used_books, warnings, {
            "recall_candidates": len(candidates),
            "rerank_selected": len(selected),
            "rerank_fallback": rerank_fallback,
        }

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        books = select_books(q)
        try:
            context, used_books, warnings, info = self._retrieve(q, books)
            with self._stats_lock:
                self._stats["queries"] += 1
            try:
                unified, raw = unified_rag_answer(
                    self.client,
                    question=str(q.get("question") or ""),
                    vignette=str(q.get("vignette") or ""),
                    context=context,
                    max_context_chars=self.max_context_chars,
                    max_tokens=self.answer_max_tokens,
                )
                extra = {
                    "books": used_books,
                    "warnings": warnings[:5],
                    "context_chars": len(context),
                    "raw_content": raw[:2000],
                    "retrieval": "naiverag_recall_rerank",
                    **info,
                }
                return make_row(self.system, q, unified, elapsed=time.time() - t0, extra=extra)
            except Exception as exc:  # noqa: BLE001
                with self._stats_lock:
                    self._stats["errors"] += 1
                return make_row(
                    self.system, q,
                    {"answer": f"统一回答器失败：{exc}", "confidence": 0.0,
                     "executable": False, "safe_exit": True, "audit_trail": []},
                    elapsed=time.time() - t0,
                    extra={"books": used_books, "warnings": warnings[:5],
                           "context_chars": len(context),
                           "retrieval": "naiverag_recall_rerank", **info},
                    error=f"answer_error:{type(exc).__name__}: {exc}"[:500],
                )
        except Exception as exc:  # noqa: BLE001
            with self._stats_lock:
                self._stats["errors"] += 1
            return error_row(self.system, q, f"{type(exc).__name__}: {exc}", elapsed=time.time() - t0)

    def run(self, questions: list[dict]) -> list[dict]:
        if not questions:
            return []
        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(questions))) as pool:
            futs = {pool.submit(self._one, q): q for q in questions}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception as exc:  # noqa: BLE001
                    row = error_row(self.system, futs[fut], f"{type(exc).__name__}: {exc}")
                with self._row_lock:
                    rows.append(row)
                if self.on_result:
                    self.on_result(row)
        return rows

    def stats(self) -> dict:
        with self._stats_lock:
            out = dict(self._stats)
        out.update({
            "nr_root": str(self.nr_root),
            "retrieval": "naiverag_recall_rerank",
            "embedding": self.embeddings.stats(),
            "reranker": self.reranker.stats(),
            "recall_top_k": self.recall_top_k,
            "rerank_top_k": self.rerank_top_k,
            "rerank_candidates": self.rerank_candidates,
            "rerank_min_score": self.rerank_min_score,
            "loaded_books": sorted(self._stores.keys()),
        })
        return out
