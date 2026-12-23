# -*- coding: utf-8 -*-
"""Ablation-3：纯检索 + 重排（类似 GraphRAG/LightRAG）。

这一组回答的问题：
* 如果把 VDH 的符号推理和 Decision model 全部拿掉，只保留 Embedding 召回 + BGE Reranker，
  再把检索到的规则文本交给统一回答器，效果会怎样？

链路：
    患者描述 + 问题
      -> BGE-M3 向量召回（VDH 规则证据库）
      -> BGE Reranker 精排
      -> 拼接检索上下文
      -> 讯飞 Spark X2.6 统一回答器（与 GraphRAG/LightRAG/NaiveRAG 共用）

说明：
* 这里不做三值规则求值，不做冲突裁决，不做 Beam/Decision；
* 使用与 GraphRAG/LightRAG 相同的 ``unified_rag_answer`` 与统一输出 schema；
* 生成模型由外部传入的 ``XunfeiClient`` 决定，基准评测主表仍走 Spark X2.6。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from ..基准评测.公共 import error_row, make_row, unified_rag_answer
from ..基准评测.模型 import XunfeiClient
from ..推理模块.推理证据 import 规则证据库, 本地NLP服务


class RetrievalRerankBaseline:
    system = "ablation_retrieval_rerank"

    def __init__(
        self,
        *,
        workers: int = 4,
        client: XunfeiClient | None = None,
        on_result: Callable[[dict], None] | None = None,
        max_context_chars: int = 24000,
        answer_max_tokens: int = 8192,
        top_k: int = 12,
        use_rerank: bool = True,
        use_cache: bool = True,
        graph_path: Path | None = None,
        nlp: 本地NLP服务 | None = None,
        store: 规则证据库 | None = None,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.client = client or XunfeiClient()
        self.on_result = on_result
        self.max_context_chars = int(max_context_chars)
        self.answer_max_tokens = int(answer_max_tokens)
        self.top_k = max(1, int(top_k))
        self.use_rerank = bool(use_rerank)
        self.nlp = nlp or 本地NLP服务(use_cache=use_cache)
        self.store = store or 规则证据库(
            graph_path,
            nlp=self.nlp,
            use_rerank=self.use_rerank,
            index_dir=Path(graph_path).parent if graph_path else None,
        )
        self._row_lock = threading.Lock()

    def _retrieve_context(self, q: dict) -> tuple[str, list, list[str]]:
        vignette = str(q.get("vignette") or q.get("patient") or "")
        question = str(q.get("question") or "")
        query = f"{vignette}\n问题：{question}"
        items = self.store.search(
            query, facts={}, top_k=self.top_k,
            semantic_candidates=max(32, self.top_k * 3),
            rerank_candidates=max(16, min(32, self.top_k + 8)),
        )
        blocks: list[str] = []
        warnings: list[str] = []
        for rank, item in enumerate(items, 1):
            header = (
                f"[rank {rank}] guideline={item.guideline or '未知'} "
                f"section={item.section or '未知'} rule_id={item.id}"
            )
            if item.rerank_score is not None:
                header += f" rerank={float(item.rerank_score):.4f}"
            body = str(item.text or item.quote or "")
            if item.quote and item.quote != body:
                body += "\nQUOTE: " + str(item.quote)
            blocks.append(header + "\n" + body)
        context = ""
        if blocks:
            context = (
                "===== 指南规则检索上下文（Embedding 召回 + BGE Reranker） =====\n"
                + "\n\n".join(blocks)
            )
        else:
            warnings.append("empty_retrieval")
        return context, items, warnings

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        try:
            context, items, warnings = self._retrieve_context(q)
            unified, raw = unified_rag_answer(
                self.client,
                question=str(q.get("question") or ""),
                vignette=str(q.get("vignette") or ""),
                context=context,
                max_context_chars=self.max_context_chars,
                max_tokens=self.answer_max_tokens,
            )
            extra = {
                "ablation": "retrieval_rerank",
                "components": {
                    "llm": True, "embedding": True, "reranker": self.use_rerank,
                    "decision": False, "beam": False, "symbolic_core": False,
                },
                "retrieval": "embedding_rerank" if self.use_rerank else "embedding_only",
                "candidate_rules": len(items),
                "context_chars": len(context),
                "raw_content": raw[:2000],
                "warnings": warnings[:5],
            }
            return make_row(self.system, q, unified, elapsed=time.time() - t0, extra=extra)
        except Exception as exc:  # noqa: BLE001
            return error_row(self.system, q, f"{type(exc).__name__}: {exc}", elapsed=time.time() - t0)

    def run(self, questions: list[dict]) -> list[dict]:
        if not questions:
            return []
        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(questions))) as pool:
            futs = {pool.submit(self._one, q): q for q in questions}
            for fut in as_completed(futs):
                row = fut.result()
                with self._row_lock:
                    rows.append(row)
                if self.on_result:
                    self.on_result(row)
        return rows

    def stats(self) -> dict:
        return {
            "ablation": "retrieval_rerank",
            "components": {
                "llm": True, "embedding": True, "reranker": self.use_rerank,
                "decision": False, "beam": False, "symbolic_core": False,
            },
            "top_k": self.top_k,
            "nlp_stats": self.nlp.stats,
            "store": self.store.stats(),
        }

    def close(self) -> None:
        try:
            self.nlp.close()
        except Exception:  # noqa: BLE001
            pass
