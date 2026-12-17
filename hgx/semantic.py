# -*- coding: utf-8 -*-
"""语义校验层（Semantic verification layer）。

设计原则
--------
1. **只用判别式模型**：NLI、实体链接、共指都是冻结权重的小模型，不调用生成式大模型，
   因此推理阶段依旧零模型调用，论文的「验证不调 LLM」主张不变。
2. **符号检查不删**：字符偏移、集合关系等确定性检查保留，语义分是叠加证据。
3. **分数必须校准**：原始 logits 不能直接定阈值，见 ``calibrate.py``。
4. **可离线批量**：所有分数一次算完落盘到 ``out/semantic_scores.json``，引擎只读文件。

命令行
------
    python -m hgx.semantic --graph data/hypergraph.json --out out/semantic_scores.json --limit 20
    python -m hgx.semantic --graph data/hypergraph.json --backend fake   # 装模型前先跑通链路
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------


@dataclass
class SemanticConfig:
    nli_model: str = "cross-encoder/nli-MiniLM2-L6-H768"
    device: str = "cpu"
    batch_size: int = 16
    max_length: int = 512
    # 默认阈值，未校准前只是占位；校准后由 calibrate.py 覆盖
    tau_entail: float = 0.16  # 新图 a62f5b6、人工复核 120 条校准的 balanced 工作点（P0.79/R0.84）
    tau_contradiction: float = 0.70
    tau_link: float = 0.80
    delta_necessity: float = 0.18  # 新图 100 条人工标注校准的必要性阈值（P0.93/R0.54，偏保守）
    min_population_overlap: float = 0.5  # 冲突要求人群前件交集达到该比例，避免"共享一个 af_present"就算同一群人


    @classmethod
    def from_calibration(cls, path: str | Path, operating_point: str = "balanced", **kwargs) -> "SemanticConfig":
        """从 calibration.json 读阈值。

        ``operating_point``：``balanced``（漏检与误报同价，错误总数最小）或 ``safety``
        （误报更贵，阈值更高，宁可多送人工复核）。阈值随图与标注变化，换图必须重校。
        """
        cfg = cls(**kwargs)
        p = Path(path)
        if not p.exists():
            return cfg
        data = json.loads(p.read_text(encoding="utf-8"))
        entail = data.get("tasks", {}).get("entail", {})
        key = "threshold_on_raw_safety" if operating_point == "safety" else "threshold_on_raw_balanced"
        thr = (entail.get(key) or entail.get("threshold_on_raw", {})).get("threshold")
        if thr is not None:
            cfg.tau_entail = float(thr)
        nec = data.get("tasks", {}).get("necessity", {}).get("threshold_on_delta", {}).get("threshold")
        if nec is not None:
            cfg.delta_necessity = float(nec)
        return cfg
    premise_chars: int = 1600


# --------------------------------------------------------------------------------------
# NLI
# --------------------------------------------------------------------------------------

OP_WORDS = {
    "eq": "is",
    "neq": "is not",
    "gt": "is greater than",
    "gte": "is at least",
    "lt": "is less than",
    "lte": "is at most",
    "in": "is one of",
    "exists": "is present",
    "not_exists": "is absent",
}


def humanize(name: str) -> str:
    return (name or "").replace("_", " ").strip()


DECISION_HINTS = (    "recommend", "useful", "benefit", "required", "reasonable", "indicated",
    "advised", "considered", "preferred", "referral", "testing", "monitoring",
)


def _is_decision_var(var: str) -> bool:
    v = (var or "").lower()
    return any(h in v for h in DECISION_HINTS)


def verbalize_atom(atom: dict) -> str:
    var = humanize(atom.get("var", ""))
    op = OP_WORDS.get(str(atom.get("op") or "eq"), "is")
    val = atom.get("value")
    if isinstance(val, bool):
        # 决策型变量用 recommended / should not be used；
        # 属性型变量用 present / absent（否则 "hypertension is recommended" 这种假设不成立）。
        if _is_decision_var(atom.get("var", "")):
            text = f"{var} is recommended" if val else f"{var} should not be used"
        else:
            text = f"{var} is present" if val else f"{var} is absent"
    elif val is None:
        text = var
    else:
        text = f"{var} {op} {val}"
    if atom.get("negated"):
        text = f"not ({text})"
    return text


def verbalize_rule(rule: dict) -> str:
    tail = rule.get("tail") or []
    head = rule.get("head") or {}
    conds = "; ".join(verbalize_atom(a) for a in tail) or "no explicit condition"
    act = humanize(head.get("var", ""))
    val = head.get("value")
    if isinstance(val, bool):
        act = act if val else f"no {act}"
    elif val is not None:
        act = f"{act} = {val}"
    return f"If {conds}, then {act}."


class NliScorer:
    """句对蕴含打分。懒加载，模型下载后本地离线推理。"""

    def __init__(self, cfg: SemanticConfig):
        self.cfg = cfg
        self._tok = None
        self._model = None
        self._id2label: dict[int, str] = {}
        self.calls = 0

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.cfg.nli_model)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.cfg.nli_model)
        self._model.eval().to(self.cfg.device)
        self._id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        self._torch = torch

    def score(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """返回每对的 {entail, neutral, contradiction} 概率。"""
        if not pairs:
            return []
        self._load()
        torch = self._torch
        out: list[dict] = []
        for i in range(0, len(pairs), self.cfg.batch_size):
            batch = pairs[i : i + self.cfg.batch_size]
            prem = [p[: self.cfg.premise_chars] for p, _ in batch]
            hypo = [h for _, h in batch]
            enc = self._tok(
                prem, hypo, padding=True, truncation=True,
                max_length=self.cfg.max_length, return_tensors="pt",
            ).to(self.cfg.device)
            with torch.no_grad():
                logits = self._model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                d = {"entail": 0.0, "neutral": 0.0, "contradiction": 0.0}
                for idx, p in enumerate(row):
                    label = self._id2label.get(idx, "")
                    if "entail" in label:
                        d["entail"] = round(float(p), 4)
                    elif "contra" in label:
                        d["contradiction"] = round(float(p), 4)
                    elif "neutral" in label:
                        d["neutral"] = round(float(p), 4)
                out.append(d)
            self.calls += len(batch)
        return out


class FakeNli:
    """不加载模型时的占位实现：用词面重叠 + 否定词做粗糙估计，只为跑通链路。"""

    NEG = ("not ", "no ", "never", "avoid", "contraindicated", "should not")

    def __init__(self, cfg: SemanticConfig | None = None):
        self.calls = 0

    @staticmethod
    def _toks(s: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2}

    def score(self, pairs):
        out = []
        for premise, hypo in pairs:
            a, b = self._toks(premise), self._toks(hypo)
            overlap = len(a & b) / max(1, len(b))
            neg_p = any(n in premise.lower() for n in self.NEG)
            neg_h = any(n in hypo.lower() for n in self.NEG)
            contra = 0.9 if (neg_p != neg_h and overlap > 0.3) else 0.05
            entail = max(0.0, min(1.0, overlap)) * (1 - contra)
            out.append({
                "entail": round(entail, 4),
                "neutral": round(max(0.0, 1 - entail - contra), 4),
                "contradiction": round(contra, 4),
            })
            self.calls += 1
        return out


# --------------------------------------------------------------------------------------
# 实体链接（轻量版：别名 + 缩写展开；UMLS 作为可插拔后端）
# --------------------------------------------------------------------------------------

SYNONYMS = {
    "acei": "ace_inhibitor",
    "ace inhibitor": "ace_inhibitor",
    "angiotensin-converting enzyme inhibitor": "ace_inhibitor",
    "angiotensin converting enzyme inhibitor": "ace_inhibitor",
    "arb": "arb",
    "angiotensin receptor blocker": "arb",
    "raasi": "raasi",
    "renin-angiotensin-aldosterone system inhibitor": "raasi",
    "egfr": "egfr",
    "estimated glomerular filtration rate": "egfr",
    "ckd": "ckd",
    "chronic kidney disease": "ckd",
    "hfpef": "hfpef",
    "hfref": "hfref",
    "bp": "blood_pressure",
    "blood pressure": "blood_pressure",
}

# 上位概念：RAASi 包含 ACEI / ARB
HYPERNYM = {"raasi": {"ace_inhibitor", "arb"}}


class SimpleLinker:
    """把 mention 归一到受控概念名。UMLS 后端接入时只需实现同样的 ``link()``。"""

    def __init__(self):
        self.alias = dict(SYNONYMS)

    def link(self, mention: str) -> str | None:
        # 先走项目已有的变量注册表（438 行的别名归一），命中就不必再查词典
        try:
            from . import registry

            canon, changed = registry.normalize_var(mention or "")
            if changed and canon and canon != "unnamed":
                return canon
        except Exception:  # noqa: BLE001 - 注册表不可用时退回内置词典
            pass
        key = re.sub(r"[^a-z0-9\- ]+", " ", (mention or "").lower()).strip()
        key = re.sub(r"\s+", " ", key)
        if key in self.alias:
            return self.alias[key]
        key_nospace = key.replace(" ", "_")
        if key_nospace in self.alias:
            return self.alias[key_nospace]
        return self.alias.get(key.split(" ")[0]) if key else None

    def related(self, a: str | None, b: str | None) -> bool:
        if not a or not b:
            return False
        if a == b:
            return True
        return b in HYPERNYM.get(a, set()) or a in HYPERNYM.get(b, set())


# --------------------------------------------------------------------------------------
# 数值关系
# --------------------------------------------------------------------------------------

NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


def _interval(atom: dict) -> tuple[float, float, bool, bool] | None:
    """把 gte/lte/gt/lt/eq 的数值原子转成区间 (lo, hi, lo_closed, hi_closed)。"""
    try:
        v = float(atom.get("value"))
    except (TypeError, ValueError):
        return None
    op = str(atom.get("op") or "eq")
    if op == "gte":
        return (v, math.inf, True, False)
    if op == "gt":
        return (v, math.inf, False, False)
    if op == "lte":
        return (-math.inf, v, False, True)
    if op == "lt":
        return (-math.inf, v, False, False)
    if op == "eq":
        return (v, v, True, True)
    return None


def numeric_relation(a: dict, b: dict) -> str:
    """同变量两原子的数值关系：same / overlap / disjoint / unknown。"""
    if a.get("var") != b.get("var"):
        return "unknown"
    ia, ib = _interval(a), _interval(b)
    if not ia or not ib:
        return "unknown"
    lo = max(ia[0], ib[0])
    hi = min(ia[1], ib[1])
    if lo > hi or (lo == hi and not (ia[2] and ib[2])):
        return "disjoint"
    if ia == ib:
        return "same"
    return "overlap"


# --------------------------------------------------------------------------------------
# 共指（启发式；专用模型作为可插拔后端）
# --------------------------------------------------------------------------------------

PRONOUN_RE = re.compile(r"\b(these|such|those|this)\s+(patients|individuals|persons|adults)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def load_coref_cache(path: str | Path | None = None) -> dict:
    """读取离线神经共指标注（由 work/coref_annotate.py 用 fastcoref 生成）。"""
    p = Path(path) if path else (Path("out") / "coref.json")
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def resolve_coref_heuristic(section_text: str) -> list[dict]:
    """把 ``these patients`` 指回同段上一句的主语短语。

    指南文本里这类代词几乎总在同一小节、上一句，启发式覆盖率高且零成本；
    找不到上一句时返回空，由上游标记 ``population_unknown``。
    """
    sents = [s.strip() for s in SENT_SPLIT.split(section_text or "") if s.strip()]
    out = []
    for i, sent in enumerate(sents):
        m = PRONOUN_RE.search(sent)
        if not m:
            continue
        if i == 0:
            out.append({"pronoun": m.group(0), "antecedent": None, "sentence": i})
            continue
        prev = sents[i - 1]
        # 取上一句里 "in/for adults with ..." 之类的介词短语，否则取整句
        mm = re.search(r"\b(?:in|for|among)\s+([^,.;]{8,120})", prev, re.I)
        antecedent = mm.group(1).strip() if mm else prev.strip()[:120]
        out.append({
            "pronoun": m.group(0),
            "antecedent": antecedent,
            "sentence": i,
            "prev_sentence": prev[:200],
        })
    return out


# --------------------------------------------------------------------------------------
# 四个打分入口
# --------------------------------------------------------------------------------------


def _premise_for_atom(rule: dict, atom: dict, cfg: SemanticConfig) -> str:
    """取原子对应的原文窗口：引文前后各 250 字符。

    新版抽取把整段推荐文字放进 ``text``（平均 3,400 字符）。整段当前提有两个问题：
    推理慢约 6 倍，而且大段无关内容会稀释判断。用引文附近的窗口既快又准。
    """
    text = (rule.get("text") or "").strip()
    if not text:
        return _premise_for(rule, cfg)
    qs = atom.get("quote_start", -1)
    qe = atom.get("quote_end", -1)
    if isinstance(qs, int) and isinstance(qe, int) and 0 <= qs < qe <= len(text):
        return text[max(0, qs - 250) : min(len(text), qe + 250)]
    return text[: cfg.premise_chars]


def _premise_for(rule: dict, cfg: SemanticConfig) -> str:
    """取规则对应的原文。

    quote_start/quote_end 是相对推荐原句（text）的偏移，所以优先用 text；
    support_text 往往是上下文背景（旧版数据里常是上一段），拿错会直接毁掉打分。
    """
    text = (rule.get("text") or "").strip()
    if len(text) >= 40:
        return text[: cfg.premise_chars]
    return ((rule.get("support_text") or "")[: cfg.premise_chars]) or text


CUI_STOP_WORDS = {
    "setting", "condition", "presentation", "monitoring", "referral", "lifestyle", "management",
    "risk", "patient", "patients", "treatment", "therapy", "state", "status", "time", "type",
    "sex", "relationship", "combination", "current", "result", "value", "effect", "benefit",
    "use", "change", "score", "level", "group", "rate", "dose", "plan", "cause", "timing",
    "community", "procedure", "history", "risk factor", "care", "support", "assessment",
}


def load_abbr_map(path: str | Path | None = None) -> dict:
    """读取离线缩写表（tools/build_umls_abbr.py 生成）：缩写 -> 全称。"""
    q = Path(path) if path else (Path("out") / "umls_abbr.json")
    if not q.exists():
        return {}
    try:
        return json.loads(q.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _cui_candidates(var: str, abbr: dict) -> list[str]:
    """变量名 -> 候选概念短语。

    规则：
    * 去掉 _present / _recommended 等后缀；
    * 缩写（af / hf / lvef…）**只查展开后的全称**，不查缩写本身
      （UMLS 里 CCD=颅骨锁骨发育不全、HF=胎儿水肿，直接查缩写会得到错误概念）；
    * 单个泛词（setting / condition / plan…）不查，避免指向无关概念。
    """
    v = (var or "").lower()
    for suf in SUFFIXES:
        if v.endswith(suf):
            v = v[: -len(suf)]
    toks = [t for t in v.split("_") if t]
    if not toks:
        return []
    if len(toks) == 1:
        t = toks[0]
        if t in abbr:
            phrase = abbr[t]
        elif t in CUI_STOP_WORDS:
            return []
        else:
            phrase = t
        return [] if phrase in CUI_STOP_WORDS else [phrase]
    expanded = [abbr.get(t, t) for t in toks]
    phrase = " ".join(expanded) if expanded != toks else " ".join(toks)
    return [] if phrase in CUI_STOP_WORDS else [phrase]


def _cui_for(atom: dict, umls: dict | None, abbr: dict | None = None) -> str | None:
    if not umls:
        return None
    for phrase in _cui_candidates(atom.get("var", "") or "", abbr or {}):
        key = _norm_mention(phrase)
        if key in umls:
            return umls[key]["cui"]
    # 旧的引文整串匹配：短引文经常就是概念名（如 "atrial fibrillation"）
    return mention_to_cui(atom.get("quote", "") or "", umls)


def load_umls_map(path: str | Path | None = None) -> dict:
    """读取离线 UMLS 映射（tools/build_umls_map.py 生成）。"""
    p = Path(path) if path else (Path("out") / "umls_links.json")
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


SUFFIXES = ("_present", "_recommended", "_useful", "_required", "_absent", "_history",
            "_status", "_effective", "_beneficial", "_reasonable", "_considered")


def _norm_mention(text: str) -> str:
    key = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).replace("_", " ")
    return re.sub(r"\s+", " ", key).strip()


def mention_to_cui(mention: str, umls: dict) -> str | None:
    """把短语对到 UMLS CUI：只接受整串命中，或去掉常见后缀后的整串命中。

    不做任意 n-gram 窗口匹配——那会把引文里无关的短语（"admitted to"、"changing"）
    当成原子的概念，制造大量假链接。
    """
    if not umls:
        return None
    key = _norm_mention(mention)
    if not key:
        return None
    if key in umls:
        return umls[key]["cui"]
    for suf in SUFFIXES:
        if key.endswith(suf.replace("_", " ")):
            stem = key[: -len(suf.replace("_", " "))].strip()
            if stem in umls:
                return umls[stem]["cui"]
    return None


def score_anchor(rule: dict, nli, linker: SimpleLinker, cfg: SemanticConfig, umls: dict | None = None,
                 abbr: dict | None = None) -> list[dict]:
    """逐 atom 打分：偏移 + 概念 + 蕴含。每个原子用自己引文附近的原文窗口。"""
    atoms = list(rule.get("tail") or []) + [rule.get("head") or {}]
    atoms = [a for a in atoms if a]
    pairs = [(_premise_for_atom(rule, a, cfg), verbalize_atom(a)) for a in atoms]
    scores = nli.score(pairs)
    out = []
    for a, s in zip(atoms, scores):
        start = a.get("quote_start", -1)
        out.append({
            "var": a.get("var"),
            "offset_hit": bool(start is not None and start >= 0),
            "concept": linker.link(a.get("var", "")) or linker.link(a.get("quote", "")),
            "entail": s["entail"],
            "neutral": s["neutral"],
            "contradiction": s["contradiction"],
            "cui": _cui_for(a, umls, abbr),
            "quote_words": len((a.get("quote") or "").split()),
        })
    return out


def score_necessity(rule: dict, nli, cfg: SemanticConfig) -> dict:
    """遮掉 atom 对应的原文片段，看蕴含是否下降。"""
    text = _premise_for(rule, cfg)
    hypo = verbalize_rule(rule)
    full = nli.score([(text, hypo)])[0]["entail"]
    out = {}
    for a in rule.get("tail") or []:
        s, e = a.get("quote_start", -1), a.get("quote_end", -1)
        if s is None or e is None or s < 0 or e <= s or e > len(text):
            continue
        masked = text[:s] + " " + text[e:]
        m = nli.score([(masked, hypo)])[0]["entail"]
        out[a.get("var")] = {"full": full, "masked": m, "delta": round(full - m, 4)}
    return out


def decision_signature(rule: dict) -> dict:
    """把规则压成"决策对象": (结论变量, 取值, 前件变量集合)。"""
    head = rule.get("head") or {}
    var = head.get("var")
    val = head.get("value")
    if isinstance(val, bool):
        val = bool(val)
    tails = {a.get("var") for a in rule.get("tail") or [] if a.get("var")}
    return {"var": var, "value": val, "tails": tails}


def _polarity_opposite(a, b) -> bool:
    """布尔取值相反（True vs False）视为相反决策；其余取值的相等/不等单独处理。"""
    if isinstance(a, bool) and isinstance(b, bool):
        return a != b
    return False


def _numeric_head_relation(rule_a: dict, rule_b: dict) -> str:
    """比较两条规则里同名数值前件的区间关系（disjoint 表示两者无法同时成立）。"""
    ta = {a.get("var"): a for a in rule_a.get("tail") or []}
    tb = {a.get("var"): a for a in rule_b.get("tail") or []}
    for var in set(ta) & set(tb):
        rel = numeric_relation(ta[var], tb[var])
        if rel == "disjoint":
            return "disjoint"
    return "unknown"


def _values_compatible(a: dict, b: dict) -> bool:
    """两个同名前件的取值是否可能同时成立。

    ``lbbb=True`` 与 ``lbbb=False`` 不可能同时成立；``nyha_class=I`` 与 ``III`` 也是。
    数值型交给 numeric_relation 判区间。
    """
    va, vb = a.get("value"), b.get("value")
    if va is None or vb is None:
        return True  # 缺取值时保守认为可能兼容
    if isinstance(va, bool) or isinstance(vb, bool):
        return va == vb
    if va == vb:
        return True
    rel = numeric_relation(a, b)
    if rel in ("same", "overlap"):
        return True
    if rel == "disjoint":
        return False
    # 非数值且不相等：视为不同人群（如 I vs III）
    return False


def _population_overlap(rule_a: dict, rule_b: dict) -> tuple[set, float]:
    """前件交集——只算「取值兼容」的那些变量。"""
    ta = {a.get("var"): a for a in rule_a.get("tail") or [] if a.get("var")}
    tb = {a.get("var"): a for a in rule_b.get("tail") or [] if a.get("var")}
    compatible = {v for v in ta.keys() & tb.keys() if _values_compatible(ta[v], tb[v])}
    union = set(ta) | set(tb)
    return compatible, len(compatible) / max(1, len(union))


_NON_REC_SECTIONS = ("future research", "appendix", "references", "take-home",
                      "author relationships", "reviewer relationships", "abbreviation")


def _is_non_recommendation(rule: dict) -> bool:
    head = (rule.get("text") or "")[:200].lower()
    return any(k in head for k in _NON_REC_SECTIONS)


def score_conflict(rule_a: dict, rule_b: dict, nli=None, cfg: SemanticConfig | None = None) -> dict:
    """冲突判定：先对齐决策对象，再看人群是否重叠，NLI 只用于人群短语。

    整句 NLI 判矛盾在本数据上是假阳性机器："不应单用抗血小板" 与 "应长期抗凝" 会被判
    矛盾 1.00，但两者在决策上完全一致。所以这里改成三步：

    1. **决策对象是否同一个**：head.var 必须相同，否则根本不是同一件事；
    2. **取值是否相反**：布尔值相反才算冲突候选（True vs False）；
    3. **人群是否重叠**：前件变量有交集才算"同一群人"，交集为空则只是不同人群的不同建议。

    三项都满足才判冲突；nli 仅用于可选的人群短语等价，不参与整句矛盾判断。
    """
    cfg = cfg or SemanticConfig()
    sa, sb = decision_signature(rule_a), decision_signature(rule_b)
    out = {"conflict": False, "reason": "", "overlap": 0.0, "nli": None}

    if not sa["var"] or sa["var"] != sb["var"]:
        out["reason"] = "different_head"
        return out
    if sa["var"] in GENERIC_HEAD_VARS:
        # 折叠后的通用决策变量无法承载"同一件事"的语义，判冲突没有意义
        out["reason"] = "generic_head"
        return out

    # 同一段原文被抽成两条规则（常见于附录/综述段落），头变量相反只是抽取重复，
    # 不是指南之间的矛盾。
    if _is_non_recommendation(rule_a) or _is_non_recommendation(rule_b):
        out["reason"] = "non_recommendation_section"
        return out

    text_a = (rule_a.get("text") or "").strip()
    text_b = (rule_b.get("text") or "").strip()
    if text_a and text_a == text_b:
        out["reason"] = "same_source"
        return out

    inter, overlap = _population_overlap(rule_a, rule_b)
    out["overlap"] = round(overlap, 4)
    out["shared"] = sorted(inter)

    # 1) 取值相反 + 人群重叠 → 真冲突候选
    if _polarity_opposite(sa["value"], sb["value"]):
        if not inter:
            out["reason"] = "disjoint_population"
            return out
        if overlap < cfg.min_population_overlap:
            out["reason"] = "weak_population_overlap"
            return out
        out["conflict"] = True
        out["reason"] = "opposite_decision_same_population"
        if nli is not None:
            pa = " and ".join(sorted(sa["tails"]))
            pb = " and ".join(sorted(sb["tails"]))
            sc = nli.score([(pa, pb)])[0]
            out["nli"] = {"population_entail": sc["entail"],
                          "population_contradiction": sc["contradiction"]}
        return out

    # 2) 取值不相反：同名数值前件区间互斥（且去掉该变量后人群仍重叠）才算冲突
    num = _numeric_head_relation(rule_a, rule_b)
    out["numeric"] = num
    if num != "disjoint":
        out["reason"] = "same_polarity"
        return out
    rest_overlap = len(sa["tails"] & sb["tails"]) / max(1, len(sa["tails"] | sb["tails"]))
    # 数值互斥意味着两条规则不可能同时触发（{eGFR<30} 与 {eGFR>=30}），
    # 这是「互斥」而不是「冲突」——冲突要求两条规则可以同时适用于同一患者。
    out["conflict"] = False
    out["reason"] = "mutually_exclusive_numeric"
    return out


# --------------------------------------------------------------------------------------
# 批量入口
# --------------------------------------------------------------------------------------


# 这些结论变量被本体折叠成"大口袋"（ontology.py 把 185 个 head 折到 23 个），
# 同一个变量底下混着不同主题（lifestyle 里既有饮食又有饮酒），因此不能用来判冲突。
GENERIC_HEAD_VARS = {
    "lifestyle", "monitoring", "rhythm_control", "revascularization", "diagnostic_testing",
    "referral", "risk_assessment", "hospitalization", "procedure", "condition", "action",
    "antiplatelet_therapy", "statin", "gdmt",
}

# 这些变量是抽象的决策名词，无法构成可判定的自然语言假设（"gdmt is present" 无法验证），
# 对它们只做词面/概念层判断并显式标注 basis=lexical，避免制造假阴性。
LEXICAL_ONLY_VARS = {
    "referral", "clinical_recommendation_pending", "clinician_review_required",
    "rhythm_control", "revascularization", "diagnostic_testing", "monitoring",
    "lifestyle", "gdmt", "antiplatelet_therapy", "hospitalization", "statin",
    "condition", "action", "procedure", "contraindication",
}


def atom_status(atom_score: dict, cfg: SemanticConfig) -> str:
    """把分数映射成四档状态。

    ``pass``            偏移命中且蕴含达标
    ``pass_paraphrase`` 偏移没命中（模型改写了引文），但蕴含达标且有概念链接
    ``review``          介于两者之间，进人工复核队列
    ``reject``          蕴含很低，或与原文矛盾
    """
    if atom_score.get("var") in LEXICAL_ONLY_VARS:
        return "pass" if atom_score.get("offset_hit") else "review"
    if atom_score.get("contradiction", 0.0) >= 0.9:
        return "reject"
    # 引文只有 1–2 个词（AF / HFrEF / LVEF, 41%-49%）时不能按长度直接卡死：
    # 蕴含分是对「引文前后 ±250 字符的窗口」算的，用上游语境判断更合理。
    # 达标 → pass；不达标 → review（不判 reject，因为引文短，证据不足以否证）。
    if 0 < atom_score.get("quote_words", 99) < 3:
        if atom_score.get("offset_hit") and atom_score.get("entail", 0.0) >= cfg.tau_entail:
            return "pass"
        if not atom_score.get("offset_hit") and atom_score.get("entail", 0.0) >= cfg.tau_entail and atom_score.get("concept"):
            return "pass_paraphrase"
        return "review"
    e = atom_score.get("entail", 0.0)
    if atom_score.get("offset_hit") and e >= cfg.tau_entail:
        return "pass"
    if not atom_score.get("offset_hit") and e >= cfg.tau_entail and atom_score.get("concept"):
        return "pass_paraphrase"
    if e >= cfg.tau_entail * 0.6:
        return "review"
    return "reject"


def apply_status(payload: dict, cfg: SemanticConfig | None = None) -> dict:
    """给已算好的分数补状态（不重新推理，可反复调整阈值）。"""
    cfg = cfg or SemanticConfig()
    counts: dict[str, int] = {"pass": 0, "pass_paraphrase": 0, "review": 0, "reject": 0}
    basis: dict[str, int] = {"semantic": 0, "lexical": 0}
    for rule in payload["rules"].values():
        statuses = []
        for a in rule.get("anchor", []):
            st = atom_status(a, cfg)
            a["status"] = st
            a["quote_short"] = bool(0 < a.get("quote_words", 99) < 3)
            a["basis"] = "lexical" if a.get("var") in LEXICAL_ONLY_VARS else "semantic"
            counts[st] = counts.get(st, 0) + 1
            basis[a["basis"]] += 1
            statuses.append(st)
        if "reject" in statuses:
            rule["status"] = "reject"
        elif "review" in statuses:
            rule["status"] = "review"
        elif "pass_paraphrase" in statuses:
            rule["status"] = "pass_paraphrase"
        else:
            rule["status"] = "pass" if statuses else "empty"
    payload.setdefault("config", {})["thresholds_applied"] = {
        "tau_entail": cfg.tau_entail,
        "delta_necessity": cfg.delta_necessity,
    }
    payload["status_counts"] = counts
    payload["basis_counts"] = basis
    return payload


def export_review(payload: dict, out_dir: str | Path) -> dict:
    """把待复核 / 被拒绝的原子导成两份 jsonl，便于人工处理。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    review, rejected = [], []
    for rid, rule in payload.get("rules", {}).items():
        for a in rule.get("anchor", []):
            row = {
                "rule": rid,
                "var": a.get("var"),
                "status": a.get("status"),
                "basis": a.get("basis"),
                "entail": a.get("entail"),
                "contradiction": a.get("contradiction"),
                "offset_hit": a.get("offset_hit"),
                "concept": a.get("concept"),
            }
            if a.get("status") == "review":
                review.append(row)
            elif a.get("status") == "reject":
                rejected.append(row)
    for name, rows in (("needs_review.jsonl", review), ("rejected.jsonl", rejected)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"review": len(review), "rejected": len(rejected)}


def resolve_coref(text: str, cache: dict | None = None) -> list[dict]:
    """优先用神经共指缓存，缺失时退回启发式。"""
    if cache:
        k = __import__("hashlib").sha256((text or "").encode("utf-8")).hexdigest()[:16]
        if k in cache:
            return cache[k]
    return resolve_coref_heuristic(text)


def build_scores(
    graph_path: str | Path,
    out_path: str | Path,
    cfg: SemanticConfig | None = None,
    backend: str = "real",
    limit: int | None = None,
    coref_path: str | Path | None = None,
    umls_path: str | Path | None = None,
    umls_abbr_path: str | Path | None = None,
) -> dict:
    cfg = cfg or SemanticConfig()
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    umls = load_umls_map(umls_path)
    abbr = load_abbr_map(umls_abbr_path)
    edges = graph.get("hyperedges") or []
    if limit:
        edges = edges[:limit]
    nli = NliScorer(cfg) if backend == "real" else FakeNli()
    linker = SimpleLinker()
    coref_cache = load_coref_cache(coref_path)

    results = {}
    for e in edges:
        rid = e.get("id")
        results[rid] = {
            "anchor": score_anchor(e, nli, linker, cfg, umls, abbr),
            "necessity": score_necessity(e, nli, cfg),
            "coref": resolve_coref(e.get("support_text") or e.get("text") or "", coref_cache),
            "meta": {"guideline": e.get("guideline"), "origin": e.get("origin")},
        }

    payload = {
        "graph_id": (graph.get("meta") or {}).get("graph_id"),
        "config": {
            "nli_model": cfg.nli_model if backend == "real" else "fake-nli",
            "backend": backend,
            "tau_entail": cfg.tau_entail,
            "tau_contradiction": cfg.tau_contradiction,
            "delta_necessity": cfg.delta_necessity,
        },
        "calls": getattr(nli, "calls", 0),
        "rules": results,
    }
    apply_status(payload, cfg)
    export_review(payload, Path(out_path).parent)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="语义校验层：批量给规则打语义分")
    ap.add_argument("--graph", default="data/hypergraph.json")
    ap.add_argument("--out", default="out/semantic_scores.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", choices=["real", "fake"], default="real")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nli-model", default=SemanticConfig.nli_model)
    ap.add_argument("--rethreshold", default="", help="只对已有分数重算状态，不做推理")
    ap.add_argument("--coref-cache", default=None, help="神经共指结果 out/coref.json")
    ap.add_argument("--umls-map", default=None, help="UMLS 映射 out/umls_links.json")
    ap.add_argument("--calibration", default=None, help="out/calibration.json，从中读取阈值")
    args = ap.parse_args(argv)

    cfg = (SemanticConfig.from_calibration(args.calibration, device=args.device, nli_model=args.nli_model)
           if args.calibration else SemanticConfig(device=args.device, nli_model=args.nli_model))
    if args.rethreshold:
        payload = json.loads(Path(args.rethreshold).read_text(encoding="utf-8"))
        apply_status(payload, cfg)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"rethresholded -> {args.out} counts={payload['status_counts']}")
        return 0
    payload = build_scores(args.graph, args.out, cfg, args.backend, args.limit, args.coref_cache, args.umls_map)
    rules = payload["rules"]
    n_atoms = sum(len(r["anchor"]) for r in rules.values())
    print(f"rules={len(rules)} atoms={n_atoms} calls={payload['calls']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
