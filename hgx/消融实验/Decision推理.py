# -*- coding: utf-8 -*-
"""Ablation-2：纯 Decision model 推理（去掉符号逻辑引擎）。

这一组回答的问题：
* 如果不做 VDH 的三值规则求值、冲突裁决、Beam 搜索，只保留神经检索和 Decision model，
  由 Decision model 直接在候选规则中选一条，能做到什么程度？

链路：
    患者描述 + 问题
      -> Embedding 召回 + BGE Reranker（神经检索）
      -> 候选规则转成 Decision model 的 options
      -> Decision model 直接选规则 / ABSTAIN
      -> 按选中规则极性映射成 recommend / safe_exit（不做 eval_tail、不做符号推理）

注意：这条链路仍然使用 Embedding、Reranker、Decision，但**不调用 VDH 符号核心**，
也不调用 Head/Tail 生成式 LLM。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from ..基准评测.公共 import error_row, make_row
from ..推理模块.推理证据 import 规则证据库, 本地NLP服务
from .公共 import clamp_confidence, is_negative_rule


class DecisionOnlyBaseline:
    system = "ablation_decision_only"

    def __init__(
        self,
        *,
        workers: int = 4,
        top_k: int = 12,
        candidate_options: int = 6,
        option_chars: int = 300,
        on_result: Callable[[dict], None] | None = None,
        use_cache: bool = True,
        graph_path: Path | None = None,
        nlp: 本地NLP服务 | None = None,
        store: 规则证据库 | None = None,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.top_k = max(1, int(top_k))
        self.candidate_options = max(1, int(candidate_options))
        self.option_chars = max(80, int(option_chars))
        self.on_result = on_result
        self._use_cache = bool(use_cache)
        self.nlp = nlp or 本地NLP服务(use_cache=self._use_cache)
        self.store = store or 规则证据库(
            graph_path,
            nlp=self.nlp,
            use_rerank=True,
            index_dir=Path(graph_path).parent if graph_path else None,
        )
        self._row_lock = threading.Lock()

    @staticmethod
    def _empty_input_ir(question: str) -> dict:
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

    @staticmethod
    def _match_option(answer: dict, options: dict[str, str]) -> tuple[str | None, str]:
        """把 Decision model 返回的 label 归一成 options key。"""
        raw_label = str(answer.get("label") or "").strip()
        if raw_label in options:
            return raw_label, "exact"
        low = raw_label.lower()
        for key in options:
            if key.lower() == low:
                return key, "casefold"
        for key in options:
            if key.lower() in low:
                return key, "substring"
        probs = answer.get("probabilities") or {}
        if isinstance(probs, dict):
            ranked = sorted(
                ((str(k), float(v or 0)) for k, v in probs.items() if str(k) in options),
                key=lambda x: -x[1],
            )
            if ranked:
                return ranked[0][0], "probabilities"
        return None, "unmatched"

    def _select_with_decision(
        self, q: dict, items: list
    ) -> tuple[str | None, dict, dict[str, str], dict[str, Any]]:
        options: dict[str, str] = {}
        option_items: dict[str, Any] = {}
        for item in items:
            if len(options) >= self.candidate_options:
                break
            key = f"C{len(options) + 1}"
            text = str(item.text or item.quote or "")[: self.option_chars]
            options[key] = (
                f"[{item.guideline or '指南'} / {item.section or '章节'}] "
                f"{text}"
            )
            option_items[key] = item
        options["ABSTAIN"] = "以上候选规则均不适用，或患者信息不足，不能直接执行"

        state = (
            f"患者描述：\n{q.get('vignette') or ''}\n\n"
            f"问题：\n{q.get('question') or ''}\n\n"
            "候选指南规则（只能从中选择）：\n"
            + "\n".join(f"{k}: {v}" for k, v in options.items())
        )
        prompt = (
            "请从候选规则中选择最适用于该患者问题的一条；"
            "若候选都不适用或信息不足，选择 ABSTAIN。"
            "只输出候选 label，不要输出解释。"
        )
        ans = self.nlp.decide(state, prompt, options)
        key, matched_by = self._match_option(ans, options)
        return key, option_items, options, {
            "matched_by": matched_by,
            "raw_label": ans.get("label"),
            "decision_confidence": ans.get("confidence"),
            "probabilities": ans.get("probabilities") or {},
            "decision_model": ans.get("model") or "",
        }

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        vignette = str(q.get("vignette") or q.get("patient") or "")
        question = str(q.get("question") or "")
        query = f"{vignette}\n问题：{question}"
        try:
            items = self.store.search(
                query, facts={}, top_k=self.top_k,
                semantic_candidates=max(24, self.top_k * 2),
                rerank_candidates=max(12, min(32, self.top_k + 4)),
            )
            if not items:
                return make_row(
                    self.system, q,
                    {
                        "answer": "未检索到候选规则，信息不足，保守安全退出。",
                        "confidence": 0.2,
                        "executable": False,
                        "safe_exit": True,
                        "audit_trail": [],
                    },
                    elapsed=time.time() - t0,
                    extra={
                        "ablation": "decision_only",
                        "components": {
                            "llm": False, "embedding": True, "reranker": True,
                            "decision": True, "beam": False, "symbolic_core": False,
                        },
                        "decision": "abstain",
                        "retrieval": "embedding_rerank",
                        "candidate_rules": 0,
                    },
                )

            key, option_items, options, decision_info = self._select_with_decision(q, items)
            chosen = option_items.get(key or "")
            if key == "ABSTAIN" or chosen is None:
                answer_text = "候选规则均不适用或信息不足，保守安全退出。"
                unified = {
                    "answer": answer_text,
                    "confidence": clamp_confidence(decision_info.get("decision_confidence"), 0.5),
                    "executable": False,
                    "safe_exit": True,
                    "audit_trail": [],
                }
                decision = "abstain"
                extra = {
                    "ablation": "decision_only",
                    "components": {
                        "llm": False, "embedding": True, "reranker": True,
                        "decision": True, "beam": False, "symbolic_core": False,
                    },
                    "decision": decision,
                    "selected_rule_id": None,
                    "retrieval": "embedding_rerank",
                    "candidate_rules": len(items),
                    "decision_model": decision_info.get("decision_model"),
                    "decision_match": decision_info.get("matched_by"),
                    "decision_raw_label": decision_info.get("raw_label"),
                    "decision_probabilities": decision_info.get("probabilities"),
                    "options": options,
                }
                return make_row(self.system, q, unified, elapsed=time.time() - t0, extra=extra)

            negative = is_negative_rule(chosen)
            quote = str(chosen.quote or chosen.text or "")[:500]
            if negative:
                decision = "safe_exit"
                action = "stop"
                executable, safe_exit = False, True
                answer_text = (
                    f"命中指南禁忌/高风险规则（{chosen.guideline}/{chosen.section}）："
                    f"{quote}。因此不建议执行，转安全退出。"
                )
            else:
                decision = "recommend"
                action = "recommend"
                executable, safe_exit = True, False
                answer_text = (
                    f"根据检索到的指南规则（{chosen.guideline}/{chosen.section}）："
                    f"{quote}。"
                )
            unified = {
                "answer": answer_text,
                "confidence": clamp_confidence(decision_info.get("decision_confidence"), 0.5),
                "executable": executable,
                "safe_exit": safe_exit,
                "audit_trail": [chosen.as_evidence()],
            }
            extra = {
                "ablation": "decision_only",
                "components": {
                    "llm": False, "embedding": True, "reranker": True,
                    "decision": True, "beam": False, "symbolic_core": False,
                },
                "decision": decision,
                "action": action,
                "selected_rule_id": chosen.id,
                "selected_recommendation_id": chosen.recommendation_id,
                "retrieval": "embedding_rerank",
                "candidate_rules": len(items),
                "decision_model": decision_info.get("decision_model"),
                "decision_match": decision_info.get("matched_by"),
                "decision_raw_label": decision_info.get("raw_label"),
                "decision_probabilities": decision_info.get("probabilities"),
                "options": options,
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
        decision_name = ""
        try:
            decision_name = str(
                getattr(self.nlp.services.settings, "decision_provider", "")
            )
        except Exception:  # noqa: BLE001
            pass
        return {
            "ablation": "decision_only",
            "components": {
                "llm": False, "embedding": True, "reranker": True,
                "decision": True, "beam": False, "symbolic_core": False,
            },
            "top_k": self.top_k,
            "candidate_options": self.candidate_options,
            "decision_provider": decision_name,
            "nlp_stats": self.nlp.stats,
            "store": self.store.stats(),
        }

    def close(self) -> None:
        try:
            self.nlp.close()
        except Exception:  # noqa: BLE001
            pass
