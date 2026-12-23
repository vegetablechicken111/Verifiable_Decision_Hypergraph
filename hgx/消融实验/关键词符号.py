# -*- coding: utf-8 -*-
"""Ablation-1：纯关键词检索 + 符号推理（去掉所有神经网络模型）。

这一组回答的问题：
* 如果没有 LLM / Embedding / Reranker / Decision，只靠关键词检索和 VDH 符号核心，
  还能做到什么程度？

链路：
    患者描述 + 问题
      -> 确定性正则事实抽取（基础规则抽取，不调用 Head LLM）
      -> BM25 关键词检索（不调用 Embedding/Reranker）
      -> VDH 符号核心（三值逻辑 eval_tail + 优先级/安全出口）
      -> 确定性中文答案（不调用 Tail LLM）

注意：``VDH低参与控制器`` 在 ``enable_decision=False``、``use_beam=False``、
``evidence_packet_k=0`` 时不会访问任何本地 NLP 服务，因此这条链路完全无神经模型。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from ..基准评测.公共 import error_row, make_row
from ..推理模块.推理控制 import VDH低参与控制器
from .公共 import KeywordRuleStore, deterministic_answer


class KeywordSymbolicBaseline:
    system = "ablation_keyword_symbolic"

    def __init__(
        self,
        *,
        workers: int = 1,
        top_k: int = 12,
        on_result: Callable[[dict], None] | None = None,
        graph_path: Path | None = None,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.top_k = max(1, int(top_k))
        self.on_result = on_result
        self.store = KeywordRuleStore(graph_path=graph_path, nlp=None)
        self.controller = VDH低参与控制器(
            self.store,
            nlp=None,
            enable_decision=False,
            max_decision_calls=0,
            top_k=self.top_k,
            evidence_packet_k=0,
            use_beam=False,
        )
        self._row_lock = threading.Lock()

    @staticmethod
    def _input_ir(question: str) -> dict:
        return {
            "schema_version": "vdh-low-input-v1",
            "patient_facts": {},
            "missing_fields": [],
            "uncertain_fields": [],
            "target": question[:120],
            "intent": "other",
            "asks_rule_basis": False,
            "question_type": "other",
        }

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        vignette = str(q.get("vignette") or q.get("patient") or "")
        question = str(q.get("question") or "")
        try:
            result = self.controller.推理(
                self._input_ir(question),
                vignette=vignette,
                question=question,
                answer_format=str(q.get("answer_format") or ""),
            )
            unified = {
                "answer": deterministic_answer(result),
                "confidence": result.get("confidence", 0.5),
                "executable": result.get("executable", False),
                "safe_exit": result.get("safe_exit", True),
                "audit_trail": result.get("audit_trail") or [],
            }
            extra = {
                "ablation": "keyword_symbolic",
                "components": {
                    "llm": False,
                    "embedding": False,
                    "reranker": False,
                    "decision": False,
                    "beam": False,
                    "symbolic_core": True,
                },
                "decision": result.get("decision"),
                "rule_ids": result.get("rule_ids") or [],
                "recommendation_ids": result.get("recommendation_ids") or [],
                "retrieval": "keyword_bm25",
                "candidate_rules": len(result.get("trace", {}).get("candidate_rules") or []),
                "audit_trail_count": len(result.get("audit_trail") or []),
            }
            return make_row(
                self.system, q, unified,
                elapsed=time.time() - t0, extra=extra,
            )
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
            "ablation": "keyword_symbolic",
            "components": {
                "llm": False, "embedding": False, "reranker": False,
                "decision": False, "beam": False, "symbolic_core": True,
            },
            "top_k": self.top_k,
            "store": self.store.stats(),
        }

    def close(self) -> None:
        return None
