# -*- coding: utf-8 -*-
"""基准评测适配器：我们的工作 VDH-Low（Head/Tail LLM + 本地 NLP/Beam/符号核心）。

控制变量：基准评测默认使用 xunfei（.env 的 spark-x2.6），
本地 Embedding/Reranker/Decision/Beam/符号核心保持不变；Judge 仍由独立的 UnslothJudge 调用远程 Unsloth。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from .公共 import error_row, make_row
from ..推理模块.推理大模型 import 推理模型配置
from ..推理模块.推理低参与 import VDH低参与推理器


class VDH_adapter:
    system = "vdh"

    def __init__(
        self,
        *,
        workers: int = 4,
        use_cache: bool = True,
        on_result: Callable[[dict], None] | None = None,
        max_decision_calls: int = 2,
        provider: str = "xunfei",
        top_k: int = 12,
        evidence_packet_k: int = 8,
        use_beam: bool = True,
        beam_width: int = 3,
        beam_depth: int | None = None,
        beam_seed_candidates: int | None = None,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.use_cache = bool(use_cache)
        self.on_result = on_result
        # 控制变量：默认 xunfei（.env 的 XUNFEI_LLM_MODEL=spark-x2.6, low + 4000）
        cfg = 推理模型配置.from_env(provider or "xunfei")
        self.runner = VDH低参与推理器(
            llm_cfg=cfg,
            use_cache=self.use_cache,
            use_rerank=True,
            enable_decision=True,
            max_decision_calls=max(0, int(max_decision_calls)),
            top_k=max(1, int(top_k)),
            evidence_packet_k=max(0, int(evidence_packet_k)),
            use_beam=bool(use_beam),
            beam_width=max(1, int(beam_width)),
            beam_depth=None if beam_depth is None else max(0, int(beam_depth)),
            beam_seed_candidates=(
                None if beam_seed_candidates is None else max(1, int(beam_seed_candidates))
            ),
        )
        self.top_k = max(1, int(top_k))
        self.evidence_packet_k = max(0, int(evidence_packet_k))
        self._lock = threading.Lock()

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        try:
            row = {
                "id": q.get("id", ""),
                "category": q.get("category", ""),
                "vignette": q.get("vignette", ""),
                "question": q.get("question", ""),
                "answer_format": q.get("answer_format", ""),
            }
            res = self.runner.推理一条(row, save_trace=False)
            unified = {
                "answer": res.get("answer", ""),
                "confidence": res.get("confidence", 0.5),
                "executable": res.get("executable", False),
                "safe_exit": res.get("safe_exit", False),
                "audit_trail": res.get("audit_trail") or [],
            }
            extra = {
                "decision": res.get("decision"),
                "action": res.get("action"),
                "recommendation_ids": res.get("recommendation_ids", []),
                "rule_ids": res.get("rule_ids", []),
                "basis": res.get("basis", ""),
                "resolver": res.get("resolver", ""),
                "beam_best": (res.get("beam") or {}).get("best"),
                "tail_claims_count": res.get("tail_claims_count", len(res.get("tail_claims") or [])),
                "evidence_packet_count": res.get("evidence_packet_count", 0),
                "audit_trail_count": len(res.get("audit_trail") or []),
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
                try:
                    row = fut.result()
                except Exception as exc:  # noqa: BLE001
                    row = error_row(self.system, futs[fut], f"{type(exc).__name__}: {exc}")
                with self._lock:
                    rows.append(row)
                if self.on_result:
                    self.on_result(row)
        return rows

    def stats(self) -> dict:
        return {
            "provider": self.runner.llm_cfg.provider,
            "model": self.runner.llm_cfg.model,
            "base_url": self.runner.llm_cfg.base_url,
            "llm_usage": self.runner.llm.usage.as_dict(),
            "nlp_stats": self.runner.nlp.stats,
            "vector_db": self.runner.store.vector_db.stats(),
            "use_beam": self.runner.use_beam,
            "beam_width": self.runner.beam_width,
            "beam_depth": self.runner.controller.beam_depth,
            "beam_seed_candidates": (
                self.runner.controller.beam.seed_limit
                if self.runner.controller.beam is not None else None
            ),
            "max_decision_calls": self.runner.controller.max_decision_calls,
            "top_k": self.top_k,
            "evidence_packet_k": self.evidence_packet_k,
        }

    def close(self) -> None:
        try:
            self.runner.close()
        except Exception:  # noqa: BLE001
            pass
