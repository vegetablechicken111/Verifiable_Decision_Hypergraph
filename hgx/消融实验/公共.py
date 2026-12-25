# -*- coding: utf-8 -*-
"""消融实验公共组件：纯关键词检索、确定性回答与输出工具。

设计边界
========
* 本模块**不调用任何神经网络模型**，不访问网络；
* 只读 ``data/超图_智能体.json``，不修改规则图；
* ``KeywordRuleStore`` 与 VDH 的 ``规则证据库`` 提供相似接口，方便复用符号控制器；
* 输出统一走 ``基准评测.公共.make_row``，保证可以直接进入同一套 LLM Judge。
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import 配置 as config

ABLATION_SYSTEM_NAMES = {
    "ablation_keyword_symbolic": "Ablation-1 关键词检索+符号推理（无神经模型）",
    "ablation_decision_only": "Ablation-2 纯 Decision 推理（无符号逻辑）",
    "ablation_retrieval_rerank": "Ablation-3 纯检索+重排（类似 GraphRAG/LightRAG）",
    "ablation_greedy_decode": "Ablation-4 Greedy Decode 贪婪补证（无 Beam）",
}

# 中文临床词 -> 英文术语：关键词检索没有 Embedding，必须靠这张表把中文病历
# 映射到指南原文里的英文术语。表内容与 LightRAG 适配器保持一致。
CLINICAL_ZH_EN: tuple[tuple[str, str], ...] = (
    ("心房颤动", "atrial fibrillation"), ("房颤", "atrial fibrillation"),
    ("预激", "preexcitation"), ("旁路", "accessory pathway"),
    ("心力衰竭", "heart failure"), ("心衰", "heart failure"), ("射血分数", "lvef"),
    ("高血压", "hypertension"), ("血压", "blood pressure"), ("降压", "blood pressure"),
    ("冠心病", "coronary artery disease"), ("冠脉", "coronary artery disease"),
    ("心肌梗死", "myocardial infarction"), ("心梗", "myocardial infarction"),
    ("急性冠脉综合征", "acute coronary syndrome"), ("心绞痛", "angina"),
    ("抗凝", "anticoagulation"), ("抗血小板", "antiplatelet"),
    ("华法林", "warfarin"), ("阿司匹林", "aspirin"), ("氯吡格雷", "clopidogrel"),
    ("替格瑞洛", "ticagrelor"), ("达比加群", "dabigatran"), ("利伐沙班", "rivaroxaban"),
    ("阿哌沙班", "apixaban"), ("肝素", "heparin"), ("低分子肝素", "low molecular weight heparin"),
    ("β阻滞剂", "beta blockers"), ("β受体阻滞剂", "beta blockers"),
    ("钙通道阻滞剂", "calcium channel blockers"), ("维拉帕米", "verapamil"),
    ("地尔硫䓬", "diltiazem"), ("地高辛", "digoxin"), ("胺碘酮", "amiodarone"),
    ("普罗帕酮", "propafenone"), ("伊布利特", "ibutilide"), ("普鲁卡因胺", "procainamide"),
    ("消融", "catheter ablation"), ("导管消融", "catheter ablation"),
    ("起搏", "pacing"), ("除颤器", "icd"), ("再同步化", "crt"),
    ("妊娠", "pregnancy"), ("怀孕", "pregnancy"), ("产后", "postpartum"),
    ("出血", "bleeding"), ("卒中", "stroke"), ("脑卒中", "stroke"),
    ("血栓", "thromboembolism"), ("栓塞", "embolism"), ("糖尿病", "diabetes"),
    ("肾功能", "renal function"), ("肾功能不全", "chronic kidney disease"),
    ("透析", "dialysis"), ("机械瓣", "mechanical valve"), ("二尖瓣", "mitral valve"),
    ("主动脉瓣", "aortic valve"), ("肺动脉", "pulmonary artery"),
    ("哮喘", "asthma"), ("慢阻肺", "copd"), ("甲状腺", "thyroid"),
    ("低钾", "hypokalemia"), ("高钾", "hyperkalemia"),
    ("心率", "heart rate"), ("心室率", "ventricular rate"),
    ("节律控制", "rhythm control"), ("心率控制", "rate control"),
    ("心衰住院", "heart failure hospitalization"), ("利尿剂", "diuretic"),
    ("螺内酯", "spironolactone"), ("沙库巴曲", "sacubitril"),
    ("ACEI", "ace inhibitor"), ("ARB", "arb"), ("他汀", "statin"),
    ("降脂", "lipid lowering"), ("PCI", "pci"), ("支架", "stent"),
    ("搭桥", "cabg"), ("冠状动脉造影", "coronary angiography"),
    ("监测", "monitoring"), ("复查", "recheck"), ("剂量", "dose"),
    ("禁忌", "contraindicated"), ("不良反应", "adverse effect"),
    ("相互作用", "interaction"), ("哺乳", "breastfeeding"),
    ("高龄", "older adults"), ("房扑", "atrial flutter"),
    ("室上速", "supraventricular tachycardia"), ("室性心律失常", "ventricular arrhythmia"),
    ("心动过速", "tachycardia"), ("心动过缓", "bradycardia"),
    ("传导阻滞", "conduction block"), ("左室肥厚", "left ventricular hypertrophy"),
    ("蛋白尿", "albuminuria"), ("CHA2DS2", "cha2ds2 vasc"),
)

_NEGATIVE_PATTERN = re.compile(
    r"\b(?:should\s+not|must\s+not|do\s+not|does\s+not|is\s+not\s+recommended|"
    r"are\s+not\s+recommended|not\s+recommended|not\s+be\s+administered|"
    r"not\s+be\s+used|contraindicated|avoid(?:ed)?|harmful|increases?\s+risk|"
    r"no\s+benefit|not\s+indicated|not\s+be\s+performed|should\s+be\s+avoided)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the", "and", "with", "for", "that", "this", "from", "are", "is", "was", "were",
    "have", "has", "had", "not", "but", "or", "to", "of", "in", "on", "at", "by",
    "be", "as", "an", "a", "patients", "patient", "should", "can", "may", "if",
}


@dataclass
class EvidenceItem:
    """与 VDH``证据项``兼容的轻量证据对象（纯字符串/数值，不含神经网络输出）。"""

    id: str
    recommendation_id: str
    guideline: str
    section: str
    kind: str
    risk: str
    text: str
    quote: str
    tail_vars: tuple[str, ...] = ()
    head_var: str = ""
    head_value: Any = None
    negative: bool = False
    embed_score: float = 0.0
    rerank_score: float | None = None
    score: float = 0.0

    def as_evidence(self) -> dict:
        return {
            "type": "evidence",
            "quote": self.quote or self.text,
            "section_path": [self.guideline] + ([self.section] if self.section else []),
            "document": "",
            "rule_id": self.id,
            "recommendation_id": self.recommendation_id,
            "kind": self.kind,
            "guideline": self.guideline,
        }


def _tokenize(text: str, *, expand_zh: bool = True) -> list[str]:
    raw = str(text or "")
    tokens: list[str] = []
    # 英文/变量名 token：保留 af_present、HFrEF、lv_ef 这类专有词
    tokens.extend(
        t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]*", raw.lower())
        if len(t) >= 2 and t not in _STOPWORDS
    )
    if expand_zh:
        for zh, en in CLINICAL_ZH_EN:
            if zh in raw:
                tokens.extend(
                    t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]*", en.lower())
                    if len(t) >= 2 and t not in _STOPWORDS
                )
    # 中文连续片段按二元组切分，作为无 Embedding 时的兜底（对中文问题更稳）
    for run in re.findall(r"[\u4e00-\u9fff]+", raw):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def _negative_from_edge(edge: dict) -> bool:
    if str(edge.get("kind") or "") == "safety_exit":
        return True
    head = edge.get("head") if isinstance(edge.get("head"), dict) else {}
    if isinstance(head.get("value"), bool) and head.get("value") is False:
        return True
    marker = " ".join([
        str(edge.get("text") or ""),
        str(head.get("quote") or ""),
        str(head.get("value") if not isinstance(head.get("value"), bool) else ""),
    ])
    return bool(_NEGATIVE_PATTERN.search(marker))


class KeywordRuleStore:
    """纯关键词（BM25）规则检索库：提供与 ``规则证据库`` 相近的只读接口。

    它不加载 Embedding、Reranker、Decision，也不读取 ``data/向量库``。
    ``VDH低参与控制器`` 只依赖 ``graph_path / search / by_recommendation /
    evidence_packet``，所以能直接复用它做符号推理。
    """

    def __init__(
        self,
        graph_path: Path | None = None,
        *,
        nlp: Any | None = None,
    ) -> None:
        self.graph_path = Path(graph_path or config.GRAPH_AGENT_JSON)
        # 纯符号基线没有本地 NLP 服务；控制器在 enable_decision=False 时不会访问它
        self.nlp = nlp
        self._items: list[EvidenceItem] = []
        self._by_id: dict[str, EvidenceItem] = {}
        self._by_rec: dict[str, list[EvidenceItem]] = {}
        self._load_graph()
        self._doc_tokens: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0
        self._build_index()

    def _load_graph(self) -> None:
        raw = json.loads(self.graph_path.read_text(encoding="utf-8"))
        for edge in raw.get("hyperedges") or []:
            eid = str(edge.get("id") or "")
            if not eid:
                continue
            rid = str(edge.get("recommendation_id") or "")
            text = str(edge.get("text") or edge.get("support_text") or "").strip()
            quote = str(edge.get("text") or edge.get("support_text") or "").strip()
            if not text:
                quote = str((edge.get("head") or {}).get("quote") or "").strip()
                text = quote or eid
            tail_vars = tuple(sorted({
                str(a.get("var") or "")
                for a in (edge.get("tail") or [])
                if isinstance(a, dict) and a.get("var")
            }))
            head = edge.get("head") if isinstance(edge.get("head"), dict) else {}
            item = EvidenceItem(
                id=eid,
                recommendation_id=rid,
                guideline=str(edge.get("guideline") or ""),
                section=str(edge.get("section") or ""),
                kind=str(edge.get("kind") or "rule"),
                risk=str(edge.get("risk_level") or ""),
                text=text,
                quote=quote or text,
                tail_vars=tail_vars,
                head_var=str(head.get("var") or ""),
                head_value=head.get("value"),
                negative=_negative_from_edge(edge),
            )
            self._items.append(item)
            self._by_id[eid] = item
            if rid:
                self._by_rec.setdefault(rid, []).append(item)

    def _doc_text(self, item: EvidenceItem) -> str:
        return " ".join([
            item.text, item.quote, item.guideline, item.section,
            item.kind, item.risk, " ".join(item.tail_vars), item.head_var,
        ])

    def _build_index(self) -> None:
        self._doc_tokens = [
            _tokenize(self._doc_text(item), expand_zh=False)
            for item in self._items
        ]
        df: Counter = Counter()
        total_len = 0
        for toks in self._doc_tokens:
            total_len += len(toks)
            df.update(set(toks))
        n = max(1, len(self._items))
        self._idf = {
            term: math.log((n + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }
        self._avgdl = total_len / n if n else 0.0

    def stats(self) -> dict:
        return {
            "edges": len(self._items),
            "recommendations": len(self._by_rec),
            "index_terms": len(self._idf),
            "avg_doc_tokens": round(self._avgdl, 1),
            "retrieval": "keyword_bm25",
            "neural_models": False,
        }

    def get(self, edge_id: str) -> EvidenceItem | None:
        return self._by_id.get(edge_id)

    def by_recommendation(self, rec_id: str) -> list[EvidenceItem]:
        return self._by_rec.get(rec_id, [])

    def search(
        self,
        query: str,
        *,
        facts: dict[str, Any] | None = None,
        top_k: int = 12,
        semantic_candidates: int = 36,
        rerank_candidates: int = 16,
    ) -> list[EvidenceItem]:
        facts = facts or {}
        # 关键词查询 = 病历/问题文本 + 已规范化 fact 变量名/值
        query_text = str(query or "")
        if facts:
            query_text += " " + " ".join(
                f"{k} {v}" for k, v in facts.items() if not str(k).startswith("__")
            )
        q_tokens = _tokenize(query_text, expand_zh=True)
        q_count = Counter(q_tokens)
        if not q_count:
            return []
        k1, b = 1.2, 0.75
        ranked: list[tuple[float, int]] = []
        total_docs = max(1, len(self._items))
        for idx, toks in enumerate(self._doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for term, qn in q_count.items():
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = f + k1 * (1.0 - b + b * dl / max(1.0, self._avgdl))
                score += idf * (f * (k1 + 1.0) / denom) * qn
            if score > 0:
                ranked.append((score, idx))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        top_k = max(1, int(top_k))
        out: list[EvidenceItem] = []
        for score, idx in ranked[:top_k]:
            base = self._items[idx]
            item = EvidenceItem(**{f: getattr(base, f) for f in base.__dataclass_fields__})
            item.embed_score = 0.0
            item.rerank_score = None
            item.score = float(score)
            out.append(item)
        return out

    def evidence_packet(
        self,
        query: str,
        *,
        facts: dict[str, Any] | None = None,
        top_k: int = 8,
        exclude_ids: set[str] | None = None,
        max_chars: int = 3200,
    ) -> list[dict]:
        if int(top_k) <= 0:
            return []
        exclude = {str(x) for x in (exclude_ids or set())}
        hits = self.search(query, facts=facts, top_k=max(int(top_k) + len(exclude), 1))
        out: list[dict] = []
        for item in hits:
            if item.id in exclude:
                continue
            out.append({
                "id": item.id,
                "recommendation_id": item.recommendation_id,
                "guideline": item.guideline,
                "section": item.section,
                "section_path": [x for x in (item.guideline, item.section) if x],
                "kind": item.kind,
                "risk_level": item.risk,
                "text": str(item.text or "")[:max_chars],
                "quote": str(item.quote or item.text or "")[:max_chars],
                "embed_score": round(float(item.score), 5),
                "tail_vars": list(item.tail_vars)[:16],
                "source": "纯关键词 BM25 检索",
            })
            if len(out) >= int(top_k):
                break
        return out


def clamp_confidence(value: Any, default: float = 0.5) -> float:
    try:
        return round(max(0.05, min(0.98, float(value))), 3)
    except (TypeError, ValueError):
        return default


def is_negative_rule(item: EvidenceItem | dict) -> bool:
    if isinstance(item, dict):
        kind = str(item.get("kind") or item.get("risk_level") or "")
        marker = " ".join([
            str(item.get("text") or ""),
            str(item.get("quote") or ""),
        ])
    else:
        kind = str(item.kind or "")
        marker = " ".join([str(item.text or ""), str(item.quote or "")])
    return kind == "safety_exit" or bool(_NEGATIVE_PATTERN.search(marker))


def deterministic_answer(result: dict) -> str:
    """把冻结的 DecisionTrace 转成简短中文答案（不调用生成式 LLM）。"""
    decision = str(result.get("decision") or "abstain")
    basis = str(result.get("basis") or "").strip()
    rule_ids = {str(x) for x in (result.get("rule_ids") or [])}
    quotes: list[str] = []
    for ev in result.get("audit_trail") or []:
        if not isinstance(ev, dict):
            continue
        if rule_ids and str(ev.get("rule_id") or "") not in rule_ids:
            continue
        q = str(ev.get("quote") or "").strip()
        if q and q not in quotes:
            quotes.append(q)
        if len(quotes) >= 2:
            break
    if decision == "recommend":
        prefix = "可执行建议"
    elif decision == "safe_exit":
        prefix = "安全退出（不建议执行）"
    elif decision == "flag_conflict":
        prefix = "存在规则冲突，需要裁决"
    else:
        prefix = "信息不足，保守安全退出"
    text = f"{prefix}：{basis}" if basis else prefix
    if quotes:
        text += "。指南依据：" + quotes[0][:500]
    return text
