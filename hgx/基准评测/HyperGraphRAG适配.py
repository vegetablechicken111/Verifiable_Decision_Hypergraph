# -*- coding: utf-8 -*-
"""基准评测适配器：HyperGraphRAG(hybrid) 检索上下文 + 讯飞 spark 统一回答器。

与 GraphRAG / LightRAG 适配器保持一致的口径：
* 不调用 HyperGraphRAG 自己的最终生成，只取它官方 hybrid 检索的 context；
* 统一回答器与 judge 使用基准评测传入的 XunfeiClient / UnslothJudge；
* HyperGraphRAG 官方查询会先用 LLM 把问题抽成 hyper-relation / entity 关键词，
  这一步也走同一个 XunfeiClient（Spark X2.6，控制变量）；
* 五个工作区 kg/hypergraphrag/{af,htn,hf,cad1,cad2} 按工作区顺序加载，
  每个工作区检索完再释放，避免多工作区互相干扰；
* HyperGraphRAG 原版没有 reranker，这里不额外加 reranker。
"""
from __future__ import annotations

import asyncio
import io
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable

from .公共 import (
    KG_HYPERGRAPHRAG,
    error_row,
    make_row,
    select_books,
    unified_rag_answer,
)
from .模型 import XunfeiClient
from .HyperGraphRAG接口 import create_rag, ensure_importable

_FAIL_RESPONSE = "Sorry, I'm not able to provide an answer to that question."


class HyperGraphRAG适配器:
    system = "hypergraphrag"

    def __init__(
        self,
        *,
        workers: int = 4,
        client: XunfeiClient | None = None,
        on_result: Callable[[dict], None] | None = None,
        max_context_chars: int = 24000,
        hgr_root: Path | None = None,
        top_k: int = 60,
        max_token_for_text_unit: int = 4000,
        max_token_for_global_context: int = 4000,
        max_token_for_local_context: int = 4000,
        llm_max_tokens: int = 8192,
        answer_max_tokens: int = 8192,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
        repo_root: str | None = None,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.client = client or XunfeiClient()
        self.on_result = on_result
        self.max_context_chars = int(max_context_chars)
        self.hgr_root = Path(hgr_root) if hgr_root else KG_HYPERGRAPHRAG
        self.top_k = max(1, int(top_k))
        self.max_token_for_text_unit = max(100, int(max_token_for_text_unit))
        self.max_token_for_global_context = max(100, int(max_token_for_global_context))
        self.max_token_for_local_context = max(100, int(max_token_for_local_context))
        self.llm_max_tokens = int(llm_max_tokens)
        self.answer_max_tokens = int(answer_max_tokens)
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.repo_root = repo_root
        self._row_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stats = {
            "queries": 0,
            "errors": 0,
            "empty_contexts": 0,
            "context_chars": 0,
        }

    def _make_rag(self, book: str):
        work = self.hgr_root / book
        graph_file = work / "graph_chunk_entity_relation.graphml"
        if not graph_file.exists():
            raise FileNotFoundError(
                f"HyperGraphRAG 工作区不存在：{work}（缺少 graph_chunk_entity_relation.graphml）；"
                "先运行 python 构建HyperGraphRAG.py --books all"
            )
        return create_rag(
            work,
            client=self.client,
            workers=self.workers,
            max_tokens=self.llm_max_tokens,
            embedding_batch_num=4,
            embedding_func_max_async=max(4, self.workers),
            embedding_model=self.embedding_model,
            embedding_dim=self.embedding_dim,
            addon_params={"language": "English"},
            repo_root=self.repo_root,
        )

    async def _retrieve_book(
        self,
        book: str,
        pairs: list[tuple[str, str]],
        on_context: Callable[[str, str], None] | None = None,
    ) -> dict[str, str]:
        from hypergraphrag import QueryParam

        rag = self._make_rag(book)
        sem = asyncio.Semaphore(self.workers)
        out: dict[str, str] = {}
        done = 0
        lock = asyncio.Lock()

        async def _one(qid: str, query: str) -> None:
            nonlocal done
            try:
                param = QueryParam(
                    mode="hybrid",
                    only_need_context=True,
                    top_k=self.top_k,
                    max_token_for_text_unit=self.max_token_for_text_unit,
                    max_token_for_global_context=self.max_token_for_global_context,
                    max_token_for_local_context=self.max_token_for_local_context,
                )
                async with sem:
                    ctx = await rag.aquery(query, param=param)
                text = str(ctx or "").strip()
                if text == _FAIL_RESPONSE or not text:
                    text = ""
                    with self._stats_lock:
                        self._stats["empty_contexts"] += 1
                out[qid] = text
                if on_context is not None:
                    try:
                        on_context(qid, text)
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[HyperGraphRAG] on_context 回调异常：{type(exc).__name__}: {exc}",
                            file=sys.stderr, flush=True,
                        )
            except Exception as exc:  # noqa: BLE001
                out[qid] = ""
                with self._stats_lock:
                    self._stats["errors"] += 1
                print(
                    f"[HyperGraphRAG] 工作区 {book} 问题 {qid} 检索失败：{type(exc).__name__}: {exc}",
                    file=sys.stderr, flush=True,
                )
                if on_context is not None:
                    try:
                        on_context(qid, "")
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                async with lock:
                    done += 1
                    with self._stats_lock:
                        self._stats["queries"] += 1
                        self._stats["context_chars"] += len(out.get(qid) or "")
                if done == len(pairs) or done % 5 == 0:
                    print(
                        f"[HyperGraphRAG] 工作区 {book} 检索 {done}/{len(pairs)}",
                        file=sys.stderr, flush=True,
                    )

        await asyncio.gather(*[_one(qid, q) for qid, q in pairs])
        return out

    def _prepare_pairs(
        self, questions: list[dict]
    ) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[str]]]:
        per_book: dict[str, list[tuple[str, str]]] = {}
        q_books: dict[str, list[str]] = {}
        for q in questions:
            qid = str(q.get("id"))
            books = select_books(q)
            q_books[qid] = books
            query = f"{q.get('vignette') or ''}\n问题：{q.get('question') or ''}"
            for b in books:
                per_book.setdefault(b, []).append((qid, query))
        return per_book, q_books

    def _generate_one(
        self,
        q: dict,
        context: str,
        used_books: list[str],
        warnings: list[str],
    ) -> dict:
        t0 = time.time()
        try:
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
                    "retrieval": "hypergraphrag_hybrid",
                }
                return make_row(self.system, q, unified, elapsed=time.time() - t0, extra=extra)
            except Exception as exc:  # noqa: BLE001
                return make_row(
                    self.system, q,
                    {"answer": f"统一回答器失败：{exc}", "confidence": 0.0,
                     "executable": False, "safe_exit": True, "audit_trail": []},
                    elapsed=time.time() - t0,
                    extra={"books": used_books, "context_chars": len(context),
                           "warnings": warnings[:5], "retrieval": "hypergraphrag_hybrid"},
                    error=f"answer_error:{type(exc).__name__}: {exc}"[:500],
                )
        except Exception as exc:  # noqa: BLE001
            return error_row(self.system, q, f"{type(exc).__name__}: {exc}", elapsed=time.time() - t0)

    def run(self, questions: list[dict]) -> list[dict]:
        if not questions:
            return []
        ensure_importable(self.repo_root)
        per_book, q_books = self._prepare_pairs(questions)
        retrieved: dict[str, dict[str, str]] = {}
        book_finished: set[str] = set()
        submitted: set[str] = set()
        rows: list[dict] = []
        futures: dict[Any, dict] = {}
        submit_lock = threading.RLock()
        pool = ThreadPoolExecutor(max_workers=min(self.workers, len(questions)))

        def _on_done(fut, q: dict) -> None:
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                row = error_row(self.system, q, f"{type(exc).__name__}: {exc}")
            with self._row_lock:
                rows.append(row)
            if self.on_result:
                self.on_result(row)

        def _build_context(qid: str) -> tuple[str, list[str], list[str]]:
            books = q_books.get(qid, [])
            parts: list[str] = []
            used: list[str] = []
            warnings: list[str] = []
            for b in books:
                ctx = str((retrieved.get(b) or {}).get(qid) or "").strip()
                if ctx:
                    parts.append(f"===== HyperGraphRAG hybrid 工作区 {b} =====\n{ctx}")
                    used.append(b)
                else:
                    warnings.append(f"{b}: empty context")
            if not used and not warnings:
                warnings.append("no_retrieval_context")
            return "\n\n".join(parts), used, warnings

        def _submit_ready() -> None:
            with submit_lock:
                for q in questions:
                    qid = str(q.get("id"))
                    if qid in submitted:
                        continue
                    books = q_books.get(qid, [])
                    if not all(
                        (qid in (retrieved.get(b) or {})) or (b in book_finished)
                        for b in books
                    ):
                        continue
                    context, used, warnings = _build_context(qid)
                    submitted.add(qid)
                    fut = pool.submit(self._generate_one, q, context, used, warnings)
                    futures[fut] = q
                    fut.add_done_callback(lambda f, qq=q: _on_done(f, qq))

        def _on_context(book: str, qid: str, ctx: str) -> None:
            with submit_lock:
                retrieved.setdefault(book, {})[qid] = ctx
            _submit_ready()

        try:
            for book, pairs in per_book.items():
                print(
                    f"[HyperGraphRAG] 加载工作区 {book}（{len(pairs)} 个查询）...",
                    file=sys.stderr, flush=True,
                )
                try:
                    with submit_lock:
                        retrieved.setdefault(book, {})
                    # 官方 kg_query 会 print(keyword_result)，用 stdout 重定向吞掉
                    with redirect_stdout(io.StringIO()):
                        got = asyncio.run(
                            self._retrieve_book(
                                book, pairs,
                                on_context=lambda qid, ctx, b=book: _on_context(b, qid, ctx),
                            )
                        )
                    with submit_lock:
                        retrieved[book] = dict(got)
                        book_finished.add(book)
                    print(
                        f"[HyperGraphRAG] 工作区 {book} 检索完成：{len(got)}/{len(pairs)}",
                        file=sys.stderr, flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[HyperGraphRAG] 工作区 {book} 检索失败：{type(exc).__name__}: {exc}",
                        file=sys.stderr, flush=True,
                    )
                    with submit_lock:
                        retrieved.setdefault(book, {})
                        book_finished.add(book)
                _submit_ready()
            _submit_ready()
            for fut in list(futures):
                try:
                    fut.result()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            pool.shutdown(wait=True)
        return rows

    def stats(self) -> dict:
        with self._stats_lock:
            out = dict(self._stats)
        out.update({
            "hgr_root": str(self.hgr_root),
            "retrieval": "hypergraphrag_hybrid",
            "top_k": self.top_k,
            "embedding_model": self.embedding_model or "BAAI/bge-m3",
            "embedding_dim": self.embedding_dim or 1024,
        })
        return out
