# -*- coding: utf-8 -*-
"""VDH-Low 推理入口：头 LLM 翻译 → 本地 NLP + 确定性图推理 → 尾 LLM 总结。

命令行：
    python -m hgx.推理模块.推理低参与 --self-check
    python -m hgx.推理模块.推理低参与 --vignette "..." --question "..."
    python -m hgx.推理模块.推理低参与 --input data/疑难评测pilot_100题.json --limit 5 --out out/vdh_low_pilot.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import 配置 as config
from ..变量表 import CORE
from .推理大模型 import 推理大模型, 推理模型配置
from .推理证据 import 本地NLP服务, 规则证据库
from .推理控制 import VDH低参与控制器, 规范化患者事实, _is_missing_value

SCHEMA_VERSION = "vdh-low-input-v1"
PROMPT_VERSION = "vdh-low-infer-v1"


def _变量词表(limit: int = 170) -> str:
    """给入口 LLM 的紧凑 canonical 变量提示（来自变量表和现有规则前件）。"""
    names: list[str] = list(CORE.keys())
    # 额外补充常见但在 CORE 之外、规则尾部会出现的变量
    extras = [
        "on_warfarin", "on_digoxin", "on_anticoagulant", "on_protease_inhibitor",
        "on_long_acting_nitrate", "pde5_inhibitor", "nsaid_use", "mechanical_valve",
        "valvular", "ccd", "ccd_present", "stemi", "st_elevation", "st_depression",
        "troponin_positive", "pci_recent", "days_post_mi", "beta_blocker_naive",
        "surgery_scheduled", "resting_hr", "af_duration_h", "inr", "cha2ds2_vasc",
        "lvef", "nyha_class", "egfr", "potassium", "weight", "albuminuria_mg_g",
        "digoxin_toxicity_suspected", "digoxin_monitoring_indication", "resistant_htn",
        "hemodynamic_instability", "hemodynamically_stable", "recent_hf_decompensation",
        "hiv", "protease_inhibitor_use", "chest_pain", "acute_target_organ_damage",
        "fluid_retention", "hf_present", "hf_type", "hf_stage", "af_present", "af_type",
        "af_symptomatic", "sinus_rhythm", "stroke_history", "bleeding_history",
        "hypertension", "diabetes", "ckd", "ckd_stage", "sbp", "dbp", "age", "sex",
        "pregnant", "pregnancy_planning_or_pregnant", "qrs_duration", "qrs_morphology",
        "lbbb", "on_gdmt", "on_mra", "hypokalemia", "acute_ischemic_stroke",
        "tpa_eligible", "ischemic", "ischemia_evidence", "triple_therapy",
        "multivessel_cad", "lad_involved", "ascvd", "acs_present", "icd",
        "cardiac_surgery", "ahre_min", "ahre_duration_min", "fmc_to_device_min",
        "symptom_to_presentation_h", "ldl_c", "very_high_risk", "refractory_angina",
    ]
    for x in extras:
        if x not in names:
            names.append(x)
    return ", ".join(names[:limit])


_HEAD_SYSTEM = """你是 VDH-Low 推理系统的入口翻译器，不是临床答题器。
你的唯一任务：把患者描述和问题翻译成严格的 JSON 结构化输入。禁止直接给最终临床答案、推荐、safe_exit 或可执行判断。

必须只输出一个 JSON object，不要 Markdown 围栏和解释。字段固定：
{
  "schema_version": "vdh-low-input-v1",
  "patient_facts": { "canonical_variable": value },
  "missing_fields": ["明确缺失且影响问题的字段"],
  "uncertain_fields": ["描述模糊无法确认的字段"],
  "target": "问题所问的临床决策目标，简短英文或中文",
  "intent": "treatment_decision | rule_basis_comparison | explain_why_not | audit_trace | dose_monitoring | missing_information | other",
  "asks_rule_basis": false,
  "question_type": "yes_no | drug_choice | dose_adjust | monitor | rule_audit | risk | other"
}

规则：
1. patient_facts 是患者事实字典，不是回答。优先使用下面 canonical 变量名，变量名用 lowercase_snake_case。
2. 只抽取病历明确写出或由明确表述可直接规范化的事实；未写明不要猜，更不要把 null 当 false。
3. 数值写数字：age, sbp, dbp, lvef, egfr, inr, potassium, weight, qrs_duration, resting_hr, af_duration_h 等。
4. 布尔写 true/false；分类写标准值：sex=male/female；nyha_class=I/II/III/IV；af_type=preexcited/persistent/paroxysmal 等。
5. 允许保守推导明确同义事实：房颤→af_present=true；心力衰竭/HFrEF→hf_present=true；高血压→hypertension=true；糖尿病→diabetes=true；冠心病/慢性冠脉综合征→ccd=true 且 ccd_present=true 且 ascvd=true；STEMI→stemi=true、acs_present=true；妊娠/怀孕→pregnant="current"；预激房颤→af_type="preexcited"、preexcitation=true；服华法林→on_warfarin=true；服地高辛→on_digoxin=true；肾衰/eGFR下降→egfr 或 ckd；未记录的关键字段写入 missing_fields，不要写入 patient_facts 的 false。
6. asks_rule_basis=true 仅当问题明确要求“依据哪条规则/裁决依据/差异/权衡/冲突比较”；普通问是否治疗、选什么药时为 false。
7. 不要输出 gold_answer 或任何越权结论。

canonical 变量参考：
"""

_TAIL_CANDIDATE_LIMIT = 12
_TAIL_TEXT_CHARS = 3200
_TAIL_AUDIT_LIMIT = 20
_TAIL_EVIDENCE_PACKET_LIMIT = 8

_TAIL_SYSTEM = """你是 VDH-Low 推理系统的出口总结器。DecisionTrace 已由确定性符号核心冻结，绝不可以修改 decision、executable、safe_exit、rule_ids、quote 或 confidence。
允许你基于冻结的 DecisionTrace 与只读 evidence_packet 补充解释、替代方案和监测建议；但只可使用其中出现的证据，不得编造新指南内容或引入证据外的临床事实。
每个新增临床声明必须绑定 quote（必须逐字摘自 evidence_packet 或冻结轨迹的原文片段），并尽量给出 section_path / rule_id。冻结轨迹已有的结论句不需要放进 claims；任何解释、替代方案、监测建议等新增声明都必须放进 claims。
只输出一个严格 JSON object，不要 Markdown 围栏或其他字段：
{
  "answer": "中文回答（简洁、直接回答原问题；先明确冻结结论，再给出证据内补充）",
  "claims": [
    {"text": "新增临床解释/替代方案/监测建议", "quote": "直接摘自证据包或冻结轨迹的原文片段", "section_path": ["指南","章节"], "rule_id": "可选"}
  ]
}
规则：
- 不得改变决策结论、executable、safe_exit、rule_ids、confidence；
- 没有额外证据内声明时 claims 为空列表；
- quote 必须逐字存在于提供的证据/轨迹文本中，否则不要输出该声明；
- 不得把未记录信息当作否定，也不得越过冻结的安全出口。"""


def _normalize_quote(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _validated_tail_claims(raw_claims: Any, payload: dict) -> tuple[list[dict], list[str]]:
    """校验 Tail 新增声明：每条 claim 的 quote 必须逐字可回查证据/轨迹。"""
    if not isinstance(raw_claims, list):
        return [], ["claims 必须是 list（无新增声明时返回 []）"]
    records: list[tuple[str, list[str], str]] = []

    def _record(text: Any, section_path: Any, rule_id: Any = "") -> None:
        norm = _normalize_quote(str(text or ""))
        if len(norm) < 4:
            return
        if isinstance(section_path, (list, tuple)):
            sec = [str(x) for x in section_path if str(x).strip()]
        elif section_path:
            sec = [str(section_path)]
        else:
            sec = []
        records.append((norm, sec, str(rule_id or "")))

    for j in payload.get("candidate_rules") or []:
        if not isinstance(j, dict):
            continue
        sec = j.get("section_path") or ([j.get("guideline"), j.get("section")] if j.get("guideline") or j.get("section") else [])
        rid = j.get("rule_id") or ""
        _record(j.get("text"), sec, rid)
        _record(j.get("quote"), sec, rid)
        guard = j.get("guard") if isinstance(j.get("guard"), dict) else {}
        _record(guard.get("exception"), sec, rid)
        head = j.get("head") if isinstance(j.get("head"), dict) else {}
        _record(head.get("quote"), sec, rid)
        for d in (j.get("details") or j.get("tail_details") or []):
            if isinstance(d, dict):
                _record(d.get("quote"), sec, rid)
    for a in payload.get("audit_trail") or []:
        if isinstance(a, dict):
            _record(a.get("quote"), a.get("section_path"), a.get("rule_id") or a.get("rule_ids") or "")
    for p in payload.get("evidence_packet") or []:
        if not isinstance(p, dict):
            continue
        sec = p.get("section_path") or ([p.get("guideline"), p.get("section")] if p.get("guideline") or p.get("section") else [])
        rid = p.get("id") or p.get("rule_id") or ""
        _record(p.get("text"), sec, rid)
        _record(p.get("quote"), sec, rid)
        guard = p.get("guard") if isinstance(p.get("guard"), dict) else {}
        _record(guard.get("exception"), sec, rid)
        head = p.get("head") if isinstance(p.get("head"), dict) else {}
        _record(head.get("quote"), sec, rid)

    valid: list[dict] = []
    invalid: list[str] = []
    seen: set[tuple[str, str]] = set()
    for idx, raw in enumerate(raw_claims):
        if not isinstance(raw, dict):
            invalid.append(f"claims[{idx}] 不是 object")
            continue
        text = str(raw.get("text") or raw.get("claim") or "").strip()
        quote = str(raw.get("quote") or "").strip()
        if not text:
            invalid.append(f"claims[{idx}] 缺少 text")
            continue
        if not quote:
            invalid.append(f"claims[{idx}] 缺少 quote")
            continue
        nq = _normalize_quote(quote)
        if len(nq) < 4:
            invalid.append(f"claims[{idx}] quote 太短，无法回查")
            continue
        match = None
        for norm_src, sec, rid in records:
            if nq in norm_src:
                match = (sec, rid)
                break
        if match is None:
            invalid.append(f"claims[{idx}] quote 未在 evidence_packet/DecisionTrace 中找到：{quote[:60]}")
            continue
        sec, rid = match
        if not sec:
            sec = [str(x) for x in (raw.get("section_path") or []) if str(x).strip()]
        key = (text[:300], nq[:300])
        if key in seen:
            continue
        seen.add(key)
        valid.append({
            "text": text[:1200],
            "quote": quote[:3200],
            "section_path": sec,
            "rule_id": rid,
            "source": "tail_claim",
        })
    return valid, invalid


def 校验入口结构(obj: dict) -> dict:
    if not isinstance(obj, dict):
        raise ValueError("入口输出必须是 JSON object")
    if obj.get("schema_version") not in {None, "", SCHEMA_VERSION}:
        # 允许模型漏写或写成近似值，但记录规范化为当前版本
        pass
    facts = obj.get("patient_facts")
    if not isinstance(facts, dict):
        raise ValueError("patient_facts 必须是 object")
    clean_facts: dict[str, Any] = {}
    for k, v in facts.items():
        key = str(k or "").strip()
        if not key or _is_missing_value(v):
            continue
        if isinstance(v, (dict, list)):
            value = v
        else:
            value = v
        clean_facts[key] = value
    missing = obj.get("missing_fields") or []
    uncertain = obj.get("uncertain_fields") or []
    if not isinstance(missing, list):
        missing = [str(missing)]
    if not isinstance(uncertain, list):
        uncertain = [str(uncertain)]
    intent = str(obj.get("intent") or "other").strip()
    allowed_intents = {
        "treatment_decision", "rule_basis_comparison", "explain_why_not",
        "audit_trace", "dose_monitoring", "missing_information", "other",
    }
    if intent not in allowed_intents:
        intent = "other"
    qtype = str(obj.get("question_type") or "other").strip()
    return {
        "schema_version": SCHEMA_VERSION,
        "patient_facts": clean_facts,
        "missing_fields": [str(x) for x in missing if str(x).strip()],
        "uncertain_fields": [str(x) for x in uncertain if str(x).strip()],
        "target": str(obj.get("target") or "").strip(),
        "intent": intent,
        "asks_rule_basis": bool(obj.get("asks_rule_basis", False)),
        "question_type": qtype,
    }


class VDH低参与推理器:
    def __init__(
        self,
        *,
        llm_cfg: 推理模型配置 | None = None,
        use_cache: bool = True,
        use_rerank: bool = True,
        enable_decision: bool = True,
        max_decision_calls: int = 2,
        top_k: int = 12,
        evidence_packet_k: int = 8,
        use_beam: bool = True,
        beam_width: int = 3,
        beam_depth: int | None = None,
        beam_seed_candidates: int | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.llm_cfg = llm_cfg or 推理模型配置.from_env()
        self.llm = 推理大模型(self.llm_cfg, use_cache=use_cache, cache_dir=cache_dir)
        self.nlp = 本地NLP服务(use_cache=use_cache)
        self.store = 规则证据库(
            config.GRAPH_AGENT_JSON, nlp=self.nlp, use_rerank=use_rerank,
            index_dir=config.CACHE_DIR / "vdh_low",
        )
        self.top_k = max(1, int(top_k))
        self.evidence_packet_k = max(0, int(evidence_packet_k))
        self.use_beam = bool(use_beam)
        self.beam_width = max(1, int(beam_width))
        self.beam_depth = max_decision_calls if beam_depth is None else max(0, int(beam_depth))
        self.controller = VDH低参与控制器(
            self.store, self.nlp, enable_decision=enable_decision,
            max_decision_calls=max_decision_calls, top_k=self.top_k,
            evidence_packet_k=self.evidence_packet_k,
            use_beam=use_beam, beam_width=beam_width, beam_depth=beam_depth,
            beam_seed_candidates=beam_seed_candidates,
        )
        self._var_prompt = _变量词表()

    def close(self) -> None:
        self.nlp.close()

    def _head_translate(self, vignette: str, question: str, answer_format: str = "") -> tuple[dict, str]:
        user = (
            f"患者描述：\n{vignette}\n\n问题：\n{question}\n"
            + (f"\n期望作答形式：{answer_format}\n" if answer_format else "")
        )
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                obj = self.llm.chat_json(_HEAD_SYSTEM + self._var_prompt, user, max_tokens=4096, retries=1)
                return 校验入口结构(obj), ""
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                # 二次尝试：加重 JSON 与字段约束提示
                user2 = user + "\n注意：上一次没有返回合法 JSON schema。请立刻返回一个严格合法的 JSON object。"
                try:
                    obj = self.llm.chat_json(_HEAD_SYSTEM + self._var_prompt, user2, max_tokens=4096, retries=0)
                    return 校验入口结构(obj), ""
                except Exception as exc2:  # noqa: BLE001
                    last_exc = exc2
        # 保守兜底：不让整批崩溃，也不编造事实
        return {
            "schema_version": SCHEMA_VERSION,
            "patient_facts": {},
            "missing_fields": [],
            "uncertain_fields": [],
            "target": question[:120],
            "intent": "other",
            "asks_rule_basis": False,
            "question_type": "other",
        }, f"head_failed: {last_exc}"

    def _tail_summarize(self, question: str, trace: dict) -> tuple[str, str, list[dict]]:
        # 冻结 trace 之内的结论不可改；Tail 可以用 expanded trace + 只读 evidence_packet
        # 补全解释/替代方案/监测建议，但每条新增声明必须绑定可回查 quote。
        chosen: list[dict] = []
        for j in (trace.get("candidate_rules") or [])[:_TAIL_CANDIDATE_LIMIT]:
            details = j.get("tail_details") or j.get("details") or []
            chosen.append({
                "rank": j.get("rank"),
                "rule_id": j.get("rule_id"),
                "recommendation_id": j.get("recommendation_id"),
                "guideline": j.get("guideline"),
                "section": j.get("section"),
                "section_path": j.get("section_path") or [],
                "kind": j.get("kind"),
                "risk_level": j.get("risk_level"),
                "status": j.get("status"),
                "status_reason": j.get("status_reason") or j.get("reason") or "",
                "negative": j.get("negative"),
                "action": j.get("action"),
                "text": str(j.get("text") or "")[:_TAIL_TEXT_CHARS],
                "quote": str(j.get("quote") or j.get("text") or "")[:_TAIL_TEXT_CHARS],
                "guard": j.get("guard") or {},
                "head": j.get("head") or {},
                "details": details[:16],
                "rerank_score": j.get("rerank_score"),
                "embed_score": j.get("embed_score"),
            })
        packet = list(trace.get("evidence_packet") or [])
        beam = trace.get("beam") or {}
        beam_payload = {
            "best": beam.get("best"),
            "supporting_chains": (beam.get("supporting_chains") or [])[:8],
            "divergent_chains": (beam.get("divergent_chains") or [])[:8],
            "pruned_states": (beam.get("pruned_states") or [])[:4],
            "budget_used": beam.get("budget_used"),
        }
        payload = {
            "decision": trace.get("decision"),
            "executable": trace.get("executable"),
            "safe_exit": trace.get("safe_exit"),
            "confidence": trace.get("confidence"),
            "action": trace.get("action"),
            "basis": trace.get("basis"),
            "resolver": trace.get("resolver"),
            "facts_normalized": trace.get("facts_normalized") or {},
            "missing_fields": trace.get("missing_fields") or trace.get("head_missing_fields") or [],
            "uncertain_fields": trace.get("uncertain_fields") or trace.get("head_uncertain_fields") or [],
            "audit_trail": (trace.get("audit_trail") or [])[:_TAIL_AUDIT_LIMIT],
            "conflicts": (trace.get("conflicts") or [])[:12],
            "beam": beam_payload,
            "candidate_rules": chosen,
        }
        validation_payload = {**payload, "evidence_packet": packet}
        base_user = (
            f"问题：{question}\n\n冻结的 DecisionTrace：\n"
            + json.dumps(payload, ensure_ascii=False, indent=1)
            + "\n\n只读 evidence_packet（仅可用于补充解释/替代方案/监测建议，不得改变冻结结论）：\n"
            + json.dumps(packet, ensure_ascii=False, indent=1)
            + '\n\n请只返回严格 JSON object：{"answer":"...","claims":[{"text":"...","quote":"...","section_path":["..."],"rule_id":"..."}]}；'
              "不得改变 decision/executable/safe_exit。"
        )
        user = base_user
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                obj = self.llm.chat_json(_TAIL_SYSTEM, user, max_tokens=4096, retries=1)
                ans = str(obj.get("answer") or "").strip()
                if not ans:
                    raise ValueError("空 answer")
                if "claims" not in obj:
                    raise ValueError("缺少 claims 字段（无新增声明时请返回 []）")
                valid, invalid = _validated_tail_claims(obj.get("claims"), validation_payload)
                if invalid:
                    raise ValueError("claims 校验失败：" + "；".join(invalid[:4]))
                return ans, "", valid
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    user = (
                        base_user
                        + "\n\n上次输出未通过校验：" + str(exc)[:600]
                        + "\n请只输出严格 JSON；删除或改写无法在 evidence_packet/DecisionTrace 中找到原文 quote 的新增声明。"
                    )
                    continue
                break
        # 校验失败兜底：只使用冻结 trace 原文，不输出任何未绑定证据的新增声明
        ev = trace.get("audit_trail") or []
        quote = str(ev[0].get("quote", ""))[:300] if ev else ""
        fallback = f"{trace.get('basis') or trace.get('decision')}"
        if quote:
            fallback += f"。依据：{quote}"
        return fallback, f"tail_failed: {last_exc}", []

    def 推理一条(self, row: dict, *, save_trace: bool = False) -> dict:
        vignette = str(row.get("vignette") or row.get("patient") or row.get("question_context") or "")
        question = str(row.get("question") or row.get("query") or "")
        answer_format = str(row.get("answer_format") or "")
        t0 = time.time()
        input_ir, head_error = self._head_translate(vignette, question, answer_format)
        result = self.controller.推理(
            input_ir, vignette=vignette, question=question, answer_format=answer_format,
        )
        trace = result["trace"]
        # 把 head 失败等元信息写入 trace，但保持决策冻结
        trace["head_error"] = head_error
        answer, tail_error, tail_claims = self._tail_summarize(question, trace)
        trace["tail_error"] = tail_error
        trace["tail_claims"] = tail_claims
        audit_trail = list(result.get("audit_trail") or [])
        for c in tail_claims:
            audit_trail.append({
                "type": "evidence",
                "quote": c.get("quote", ""),
                "section_path": c.get("section_path") or [],
                "rule_id": c.get("rule_id", ""),
                "source": "tail_claim",
                "claim": c.get("text", ""),
            })
        evidence_packet = result.get("evidence_packet") or []
        out = {
            "id": row.get("id") or "",
            "category": row.get("category") or "",
            "vignette": vignette,
            "question": question,
            "answer_format": answer_format,
            "answer": answer,
            "decision": result["decision"],
            "executable": result["executable"],
            "safe_exit": result["safe_exit"],
            "confidence": result["confidence"],
            "action": result["action"],
            "resolver": result["resolver"],
            "basis": result["basis"],
            "audit_trail": audit_trail,
            "evidence": result["evidence"],
            "tail_claims": tail_claims,
            "tail_claims_count": len(tail_claims),
            "evidence_packet_count": len(evidence_packet),
            "evidence_packet_ids": [str(x.get("id") or "") for x in evidence_packet],
            "rule_ids": result["rule_ids"],
            "recommendation_ids": result["recommendation_ids"],
            "beam": result.get("beam"),
            "input_ir": input_ir,
            "facts": result["facts"],
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        if save_trace:
            out["trace"] = trace
        return out

    def self_check(self, *, live: bool = False, question: dict | None = None) -> dict:
        checks: dict[str, Any] = {}
        checks["llm_config"] = {
            "provider": self.llm_cfg.provider,
            "model": self.llm_cfg.model,
            "base_url": self.llm_cfg.base_url,
        }
        checks["llm_health"] = self.llm.health()
        checks["local_nlp_health"] = self.nlp.health(check_decision=True)
        checks["vector_db"] = self.store.vector_db.stats()
        checks["beam"] = {
            "enabled": self.use_beam,
            "width": self.beam_width,
            "depth": self.beam_depth,
            "max_decision_calls": self.controller.max_decision_calls,
        }
        checks["retrieval_trace"] = {
            "top_k": self.top_k,
            "evidence_packet_k": self.evidence_packet_k,
            "tail_candidate_limit": _TAIL_CANDIDATE_LIMIT,
            "tail_text_chars": _TAIL_TEXT_CHARS,
            "tail_audit_limit": _TAIL_AUDIT_LIMIT,
        }
        # schema / fact normalization / engine 小自检
        sample = {
            "schema_version": SCHEMA_VERSION,
            "patient_facts": {"age": 60, "af_present": True, "af_type": "preexcited", "lvef": 32},
            "missing_fields": [],
            "intent": "treatment_decision",
        }
        cleaned = 校验入口结构(sample)
        facts = 规范化患者事实({**cleaned["patient_facts"], "__vignette__": "60岁男性房颤伴预激，LVEF 32%"})
        checks["schema_check"] = bool(cleaned["patient_facts"].get("af_present") and facts.get("preexcitation") is True)
        checks["facts_normalized"] = facts
        if live:
            row = question or {
                "id": "SELF-CHECK", "vignette": "72岁男性，房颤伴预激，血流动力学稳定。",
                "question": "该患者是否可以使用房室结阻滞剂？",
            }
            checks["live_output"] = self.推理一条(row, save_trace=True)
        checks["ok"] = bool(
            checks["llm_health"].get("ok")
            and checks["local_nlp_health"].get("embedding")
            and checks["local_nlp_health"].get("rerank")
            and checks["local_nlp_health"].get("decision")
            and checks["vector_db"].get("ok")
            and checks["schema_check"]
        )
        return checks


def _load_input(path: str | None, question_id: str | None, limit: int | None) -> list[dict]:
    if not path:
        return []
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    rows = raw.get("questions") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise ValueError(f"输入文件必须包含 questions 列表：{p}")
    if question_id:
        rows = [r for r in rows if str(r.get("id")) == str(question_id)]
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hgx.推理模块.推理低参与", description="VDH-Low 推理：头尾 LLM + 本地 Embedding/Reranker/Decision + 符号核心")
    ap.add_argument("--self-check", action="store_true", help="检查 LLM 端点、本地三服务和 schema")
    ap.add_argument("--self-check-live", action="store_true", help="自检并跑一条最小端到端问题")
    ap.add_argument("--vignette", default=None, help="单条患者描述")
    ap.add_argument("--question", default=None, help="单条问题")
    ap.add_argument("--answer-format", default="", help="答题形式提示（可选，不参与临床推理）")
    ap.add_argument("--input", default=None, help="批量 JSON（例如 data/疑难评测pilot_100题.json）")
    ap.add_argument("--question-id", default=None, help="只跑某题 id")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题")
    ap.add_argument("--out", default=None, help="输出 JSON/JSONL 路径")
    ap.add_argument("--provider", default=None, choices=["xunfei", "nvidia", "unsloth", "local"],
                    help="LLM 平台；默认读 .env 的 vdh_low_llm_provider（基准评测默认显式 xunfei）")
    ap.add_argument("--model", default=None, help="覆盖模型名")
    ap.add_argument("--thinking", action="store_true", help="打开 LLM thinking（默认关）")
    ap.add_argument("--thinking-effort", type=int, default=1000, help="thinking budget，默认 1000")
    ap.add_argument("--no-cache", action="store_true", help="禁用 LLM/NLP 缓存")
    ap.add_argument("--no-rerank", action="store_true", help="调试用：关闭本地 Reranker（默认启用）")
    ap.add_argument("--no-decision", action="store_true", help="调试用：关闭本地 Decision 判定（默认启用）")
    ap.add_argument("--max-decision-calls", type=int, default=2, help="每题最多本地 Decision 补证次数（Beam 预算），默认 2")
    ap.add_argument("--no-beam", action="store_true", help="关闭 Jev/Decision-guided Beam，仅用贪心补证（消融）")
    ap.add_argument("--beam-width", type=int, default=3, help="Beam 宽度 K，默认 3")
    ap.add_argument("--beam-depth", type=int, default=None, help="Beam 最大补证深度，默认等于 max-decision-calls")
    ap.add_argument("--beam-seed-candidates", type=int, default=None, help="Beam 初始候选规则数量，默认 max(K+2,4)")
    ap.add_argument("--top-k", type=int, default=12, help="候选规则检索数量，默认 12")
    ap.add_argument("--evidence-packet-k", type=int, default=8,
                    help="只读 evidence_packet 再召回规则条数，默认 8；0 关闭")
    ap.add_argument("--workers", type=int, default=1, help="批量并发数，默认 1；本地服务内部串行锁")
    ap.add_argument("--save-trace", action="store_true", help="在输出中保存完整决策 trace")
    args = ap.parse_args(argv)

    cfg = 推理模型配置.from_env(args.provider, args.model)
    cfg.thinking = bool(args.thinking)
    cfg.thinking_effort = int(args.thinking_effort)
    runner = VDH低参与推理器(
        llm_cfg=cfg, use_cache=not args.no_cache, use_rerank=not args.no_rerank,
        enable_decision=not args.no_decision, max_decision_calls=args.max_decision_calls,
        top_k=args.top_k, evidence_packet_k=args.evidence_packet_k,
        use_beam=not args.no_beam, beam_width=args.beam_width,
        beam_depth=args.beam_depth, beam_seed_candidates=args.beam_seed_candidates,
    )
    try:
        if args.self_check or args.self_check_live:
            check = runner.self_check(live=args.self_check_live)
            print(json.dumps(check, ensure_ascii=False, indent=2))
            return 0 if check.get("ok") else 2

        rows: list[dict] = []
        if args.input:
            rows = _load_input(args.input, args.question_id, args.limit)
        elif args.vignette and args.question:
            rows = [{"id": args.question_id or "CLI", "vignette": args.vignette,
                     "question": args.question, "answer_format": args.answer_format}]
        else:
            ap.error("需要 --self-check 或 --input 或同时提供 --vignette 与 --question")

        if not rows:
            print(json.dumps({"error": "没有可运行的问题"}, ensure_ascii=False))
            return 1

        results: list[dict] = []
        if len(rows) == 1 or args.workers <= 1:
            for i, row in enumerate(rows, 1):
                print(f"[VDH-Low] {i}/{len(rows)} {row.get('id', '')}", file=sys.stderr, flush=True)
                results.append(runner.推理一条(row, save_trace=args.save_trace))
        else:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = {pool.submit(runner.推理一条, row, save_trace=args.save_trace): row for row in rows}
                done = 0
                for fut in as_completed(futs):
                    done += 1
                    row = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        res = {"id": row.get("id", ""), "category": row.get("category", ""),
                               "error": str(exc)[:500], "decision": "error",
                               "executable": False, "safe_exit": False, "confidence": 0.0}
                    results.append(res)
                    print(f"[VDH-Low] {done}/{len(rows)} {res.get('id', '')}", file=sys.stderr, flush=True)
            # 按原始顺序输出
            order = {str(r.get("id")): i for i, r in enumerate(rows)}
            results.sort(key=lambda r: order.get(str(r.get("id")), 0))

        payload = {
            "meta": {
                "schema": "vdh-low-output-v1",
                "prompt_version": PROMPT_VERSION,
                "provider": runner.llm_cfg.provider,
                "model": runner.llm_cfg.model,
                "base_url": runner.llm_cfg.base_url,
                "thinking": runner.llm.thinking,
                "thinking_effort": runner.llm.thinking_effort,
                "use_rerank": not args.no_rerank,
                "enable_decision": not args.no_decision,
                "max_decision_calls": args.max_decision_calls,
                "use_beam": not args.no_beam,
                "beam_width": args.beam_width,
                "beam_depth": runner.beam_depth,
                "top_k": args.top_k,
                "vector_db": runner.store.vector_db.stats(),
                "count": len(results),
                "llm_usage": runner.llm.usage.as_dict(),
                "nlp_stats": runner.nlp.stats,
            },
            "results": results,
        }
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[VDH-Low] saved -> {p}", file=sys.stderr, flush=True)
        else:
            print(json.dumps(payload if len(results) != 1 else results[0], ensure_ascii=False, indent=2))
        return 0
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
