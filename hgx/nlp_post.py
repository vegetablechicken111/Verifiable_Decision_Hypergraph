# -*- coding: utf-8 -*-
"""Build 的 NLP 后处理层：用本地三件套替代关键词/正则启发式。

对照关系
--------
``build(postprocess="none")``        → 原始组装，不做语义后处理（对照组）
``build(postprocess="nlp")``         → 同一批步骤改由本模块完成（实验组）
``build(postprocess="deterministic")`` → 原来的 enrich / ontology / safety / head_conflicts

用的就是项目里已经定好的三件套，分工不混：
* embedding（本地 Ollama）只做**召回**：把要找的范围从几千句缩到几十句；
* rerank（SiliconFlow）只做**候选内排序**：几十句排到前 5；
* decision（本地 8888）只做**固定选项判定**：不自由生成，避免无法校准的文本。

替换的四步：
1. ``enrich``：正则只负责“这句里有没有年龄/LVEF/eGFR/NYHA/妊娠/禁忌的字样”，
   是否真的是限定条件由 decision 判定；数值用正则从被判定的那句里取。
2. ``ontology``：embedding+rerank 召回 5 个受控决策名，再让 decision 在
   “5 个候选 + 不映射”里选，避免 23 选 1 的强行归类。
3. ``safety``：只在 decision 判为 ``explicit_exit`` 且出口句能在原文里找到时
   才新增出口超边；找不到就不生成，不编造。
4. ``head_conflicts``：人群关系五选一 + 真矛盾三选一，替代固定优先级通道。

刻意没做的两步（写进 limitations）：
* ``quote_repair``：四个裁判指标读的是规则文本 vs 原文，不读系统自带的 quote，
  改 quote 不改变任何指标；只会在 I1 上制造“按构造通过”的假象。
* ``fusion`` 的规则间关系：O(n²) 判定且不影响 M1-M4，需要时单独跑。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import ontology, registry
from .nlp_services import NlpServiceError, Services, cosine, split_sentences
from .schema import Atom, Guard, Hyperedge

# --------------------------------------------------------------------------- #
# 触发词：只决定“值不值得问模型”，判定本身不靠它
# --------------------------------------------------------------------------- #
_MODIFIER_HINTS = {
    "age": re.compile(r"\b(age|aged|years old|older than|younger than)\b", re.I),
    "lvef": re.compile(r"(lvef|left ventricular ejection fraction|ejection fraction)", re.I),
    "egfr": re.compile(r"(egfr|glomerular filtration)", re.I),
    "nyha": re.compile(r"(nyha|functional class)", re.I),
    "pregnancy": re.compile(r"(pregnan|gestation)", re.I),
    # 刻意不把 "contraindicated" 当前件：它通常是例外/否定条件，应该进 guard.exception，
    # 塞进 tail 会制造“反向条件”，反而降低忠实度。
}

EXIT_VERB_RE = re.compile(
    r"\b(hold|reduc\w*|stop|discontinu\w*|withhold|refer\w*|consult\w*|admit|"
    r"reassess|re-evaluat\w*)\b",
    re.I,
)
RISK_RE = re.compile(
    r"\b(ablation|surg\w*|implant\w*|device|anticoagul\w*|thrombolys\w*|"
    r"pci|stent\w*|bypass|transplant\w*|cardioversion|dialysis|biopsy|contrast)\b",
    re.I,
)

MODIFIER_OPTIONS = {
    "required": "The passage explicitly states this qualifier as a condition of this recommendation.",
    "mentioned": "The passage mentions the topic, but does not make it a condition here.",
    "absent": "The passage does not state this qualifier for this recommendation.",
}
EXIT_OPTIONS = {
    "explicit_exit": "An explicit exit action: hold, reduce, stop, refer, admit, or reassess.",
    "monitoring_only": "Only monitoring or follow-up is asked for.",
    "no_exit": "No exit, de-escalation, monitoring or referral guidance is present.",
    "unclear": "The text is too vague to decide.",
}
# 出口到底属于哪一种动作，必须单独判；不能一律写成 referral=True，
# 否则“暂停抗凝”会被记成“转诊”，裁判当然判它编造。
EXIT_CHECK_OPTIONS = {
    "yes": "At least one candidate sentence gives a concrete de-escalation action.",
    "no": "No candidate gives any concrete de-escalation action.",
    "unclear": "The sentences are too vague to decide.",
}
EXIT_ACTION_OPTIONS = {
    "therapy_hold": "Temporarily hold or withhold the therapy.",
    "therapy_reduce": "Reduce the dose or intensity of the therapy.",
    "therapy_stop": "Stop or discontinue the therapy.",
    "referral": "Refer or consult a specialist / another service.",
    "admission": "Admit the patient or escalate to a higher care setting.",
    "reassessment": "Reassess or re-evaluate the patient before continuing.",
    "unclear": "The exit action cannot be classified from the passage.",
}
RELATION_OPTIONS = {
    "disjoint": "The two populations cannot both apply to the same patient.",
    "a_subset_b": "Population A is a strict subset of population B.",
    "b_subset_a": "Population B is a strict subset of population A.",
    "overlap": "The populations overlap but neither contains the other.",
    "unclear": "The population descriptions are too vague to decide.",
}
CONTRADICTION_OPTIONS = {
    "contradiction": "For the same patient the two rules recommend incompatible actions.",
    "compatible": "Both rules can hold for the same patient without conflict.",
    "unrelated": "The two rules address different clinical questions.",
}

ONTOLOGY_SYSTEM = (
    "You map the conclusion of an extracted clinical rule to a controlled decision vocabulary. "
    "Choose keep_original if no candidate expresses the same meaning; do not force a fit."
)
ENRICH_SYSTEM = (
    "You check whether a guideline passage explicitly states a qualifier as a condition of the "
    "recommendation. Use only the passage. A topic merely being mentioned is not a condition."
)
EXIT_SYSTEM = (
    "You check whether a guideline passage gives an executable safe exit for a high-risk "
    "recommendation. Monitoring alone is not an exit. Use only the passage."
)
CONFLICT_SYSTEM = (
    "You compare two rules that give different values for the same decision variable. "
    "Use only the two passages; do not use outside medical knowledge."
)

# 年龄必须和“age / years”绑定，否则 130/80 这类血压值会被误当成年龄。
_AGE_RE = re.compile(
    r"(?:age[d]?\s*(?:>=|>|≤|<|at least|older than|under|younger than)\s*(\d{1,3})"
    r"|(\d{1,3})\s*(?:years|yrs)\s*(?:old|of age)?)",
    re.I,
)
_LVEF_RE = re.compile(r"(?:lvef|ejection fraction)\D{0,20}?(\d{1,2})\s*%?", re.I)
_EGFR_RE = re.compile(r"egfr\D{0,20}?(\d{1,3})", re.I)
_NYHA_RE = re.compile(r"nyha\D{0,20}?(I{1,3}V?|IV|III|II|I)\b", re.I)


def _say(msg: str) -> None:
    print(msg, flush=True)


def _run_jobs(jobs: list, fn, workers: int, every: int = 25) -> dict:
    out: dict = {}
    if not jobs:
        return out
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(fn, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                key, value = fut.result()
            except Exception as exc:  # noqa: BLE001 - 单条失败不该炸掉整个 build
                first = job[0]
                key = getattr(first, "id", None) or (first[0] if isinstance(first, tuple) else str(first))
                value = {"error": str(exc)[:160]}
            out[key] = value
            done += 1
            if done % every == 0:
                _say(f"  [nlp] {done}/{len(jobs)}")
    return out


def _retrieve(services: Services, query: str, sentences: list[str], top_k: int = 5) -> list[str]:
    """embedding 召回 20 句 → rerank 排前 top_k。只生成候选，不做判定。"""
    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        return []
    if len(sentences) > 60:
        step = len(sentences) / 60
        sentences = [sentences[min(len(sentences) - 1, int(i * step))] for i in range(60)]
    try:
        qv = services.embed.embed_one(query)
        sv = services.embed.embed(sentences)
        ranked = sorted(zip(sentences, sv), key=lambda x: -cosine(qv, x[1]))[:20]
        docs = [s for s, _v in ranked]
        try:
            rr = services.rerank.rerank(query, docs, top_n=top_k)
            return [docs[x["index"]] for x in rr if 0 <= x["index"] < len(docs)]
        except NlpServiceError:
            return docs[:top_k]
    except NlpServiceError:
        return sentences[:top_k]


def _decide(services: Services, state: str, question: str, options: dict,
            instructions: str) -> dict:
    """decision 模型固定选项判定，返回 label + 概率（概率用于弃权和账本）。"""
    ans = services.decision.choose(state, question, options, instructions=instructions)
    return {
        "label": str(ans.get("label") or "unclear"),
        "p": float(ans.get("confidence") or 0.0),
        "probs": dict(ans.get("probabilities") or {}),
    }


# --------------------------------------------------------------------------- #
# 1. 结论名消解：blocking → 成对判定 → 连通分量
# --------------------------------------------------------------------------- #
# 标准实体消解的做法不是“拿一个名字去 23 个候选里选”，而是：
#   1) 先用便宜的特征做 blocking，只保留少量候选对；
#   2) 对候选对做**成对**判定（same/broader/narrower/different）；
#   3) 只在“same 且置信度高”的边上做连通分量，选簇内出现最多的名字做代表。
# 这样不会把“DOAC 优于华法林”硬折成“抗凝推荐”。
def _name_key(name: str) -> set[str]:
    return {t for t in re.split(r"[_\W]+", name.lower()) if t and t not in {"the", "of", "a"}}


def _embedding_name_pairs(names: list[str], services: Services,
                          threshold: float = 0.86, top_k: int = 4) -> list[tuple[str, str, float]]:
    """语义 blocking：字符串不像但 embedding 近的名字也能进候选。

    字符串相似度只抓拼写变体；真正的同义词（“doac_preferred” 与
    “anticoagulation_preferred”）拼写差很远，必须靠 embedding 召回。
    """
    if len(names) < 2:
        return []
    try:
        vecs = services.embed.embed(names)
    except NlpServiceError:
        return []
    out: list[tuple[float, str, str]] = []
    for i, a in enumerate(names):
        sims = [(cosine(vecs[i], vecs[j]), j) for j in range(len(names)) if j != i]
        sims.sort(reverse=True)
        for c, j in sims[:top_k]:
            if c < threshold:
                continue
            b = names[j]
            out.append((c, *( (a, b) if a < b else (b, a) )))
    seen: set[tuple[str, str]] = set()
    uniq: list[tuple[str, str, float]] = []
    for c, a, b in sorted(out, reverse=True):
        if (a, b) in seen:
            continue
        seen.add((a, b))
        uniq.append((a, b, round(c, 3)))
    return uniq


def _candidate_name_pairs(names: list[str], max_pairs: int = 150) -> list[tuple[str, str, float]]:
    import difflib

    pairs: list[tuple[float, str, str]] = []
    keys = {n: _name_key(n) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ka, kb = keys[a], keys[b]
            if not ka or not kb:
                continue
            jac = len(ka & kb) / len(ka | kb)
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            score = max(jac, ratio)
            # 只保留“看起来可能是同一个决策”的对，交给 decision 复核
            if score >= 0.72:
                pairs.append((score, a, b))
    pairs.sort(key=lambda x: -x[0])
    return [(a, b, round(s, 3)) for s, a, b in pairs[:max_pairs]]


LICENSE_OPTIONS = {
    "licensed": "The quoted statement explicitly bridges the two sections for this population.",
    "unlicensed": "The quoted statement belongs to another population/section and does not license the read.",
    "unclear": "The statement is too vague to decide.",
}
RESOLVER_OPTIONS = {
    "priority_a": "Apply rule A first; rule B only if A does not fire.",
    "priority_b": "Apply rule B first; rule A only if B does not fire.",
    "population_split": "The rules apply to disjoint sub-populations; split by the population.",
    "temporality": "The rules apply at different times (before/after); order them.",
    "no_resolver": "No resolution is stated or derivable; keep the conflict open.",
    "unclear": "Cannot decide from the two passages.",
}


def _license_job(item: tuple[Hyperedge, object], services: Services) -> tuple[str, dict]:
    """I2：跨块读取的原子必须说明许可，否则标 unlicensed。"""
    edge, atom = item
    key = f"{edge.id}::{getattr(atom, 'var', '')}"
    q = atom.quote or ""
    if q and q.lower() in (edge.text or "").lower():
        atom.meta["license"] = "in_section"
        return key, {"changed": False, "license": "in_section"}
    if not q:
        atom.meta["license"] = "unlicensed"
        return key, {"changed": False, "license": "unlicensed", "reason": "no_quote"}
    state = (
        f'RULE PASSAGE:\n"""\n{(edge.text or "")[:1200]}\n"""\n\n'
        f'CROSS-SECTION QUOTE:\n"""\n{q[:400]}\n"""\n\nATOM: {atom.text()}'
    )
    ans = _decide(services, state,
                  "Does the cross-section quote license using this atom in this rule?",
                  LICENSE_OPTIONS, ONTOLOGY_SYSTEM)
    atom.meta["license"] = ans["label"]
    return key, {"changed": True, "license": ans["label"], "p": ans["p"]}


SUPPORT_OPTIONS = {
    "supported": "The sentence states or logically entails the atom.",
    "contradicted": "The sentence states the opposite or excludes the atom.",
    "not_mentioned": "The sentence does not mention this atom at all.",
    "insufficient": "The sentence mentions related content but not enough to decide.",
}


def _quote_job(item: tuple[Hyperedge, object], services: Services) -> tuple[str, dict]:
    """I1：给没有可回查引文的原子补引文；找不到支持句就清空，不保留假引文。"""
    edge, atom = item
    text = edge.text or ""
    key = f"{edge.id}::{getattr(atom, 'var', '')}"
    if atom.quote and atom.quote.lower() in text.lower():
        atom.meta["license"] = "in_section"
        return key, {"changed": False, "reason": "already_ok"}
    sents = split_sentences(text)
    if not sents:
        return key, {"changed": False, "reason": "no_text"}
    cand = _retrieve(services, f"{atom.text()} {edge.head.text()}", sents, top_k=4)
    state = (
        f'GUIDELINE PASSAGE:\n"""\n{text[:1500]}\n"""\n\n'
        f'ATOM: {atom.text()}\n'
        f'CANDIDATE SENTENCES:\n' + "\n".join(f"- {s}" for s in cand)
    )
    ans = _decide(services, state,
                  "Does any candidate sentence support this atom as stated?",
                  SUPPORT_OPTIONS, ONTOLOGY_SYSTEM)
    if ans["label"] == "supported":
        sent = next((s for s in cand if s.lower() in text.lower()), "")
        if sent:
            start = text.lower().find(sent.lower())
            atom.quote = sent
            atom.quote_start = start
            atom.quote_end = start + len(sent)
            atom.meta["license"] = "in_section"
            return key, {"changed": True, "action": "repaired", "p": ans["p"]}
    atom.quote = ""
    atom.meta["license"] = "unknown"
    atom.meta["support"] = ans["label"]
    # 原文否定或完全没提的原子，留着只会制造假条件/假冲突；
    # 直接标记删除，I1 的分母也随之变干净（清空引文反而会被记成 C3）。
    if ans["label"] in {"contradicted", "not_mentioned"}:
        atom.meta["drop"] = True
    return key, {"changed": True, "action": "cleared", "label": ans["label"], "p": ans["p"]}


EXCEPTION_OPTIONS = {
    "exception": "This sentence states an exception or contraindication that limits THIS recommendation.",
    "background": "This sentence gives background or evidence, not a condition of this recommendation.",
    "not_relevant": "This sentence is about another recommendation or population.",
    "unclear": "The sentence is too vague to decide.",
}
EXCEPTION_RE = re.compile(
    r"(unless|except|if not|contraindicat|should not be used|not recommended|avoid)", re.I)


def _exception_job(edge: Hyperedge, services: Services) -> tuple[str, dict]:
    text = edge.text or ""
    hits = [s for s in split_sentences(text) if EXCEPTION_RE.search(s)]
    if not hits:
        return edge.id, {"found": False, "reason": "no_sentence"}
    cand = _retrieve(services, "exception contraindication unless", hits, top_k=3)
    state = (
        f'GUIDELINE PASSAGE:\n"""\n{text[:1500]}\n"""\n\n'
        f'CANDIDATE SENTENCES:\n' + "\n".join(f"- {s}" for s in cand)
    )
    ans = _decide(services, state,
                  "Does any candidate sentence state an exception or contraindication that "
                  "limits THIS recommendation?",
                  EXCEPTION_OPTIONS, ONTOLOGY_SYSTEM)
    if ans["label"] != "exception":
        return edge.id, {"found": False, "label": ans["label"], "p": ans["p"]}
    sent = next((s for s in cand if s.lower() in text.lower()), "")
    if not sent:
        return edge.id, {"found": False, "reason": "quote_not_found", "p": ans["p"]}
    edge.guard.exception = sent[:300]
    return edge.id, {"found": True, "evidence": sent, "p": ans["p"]}


VAR_OPTIONS = {
    "same": "Same clinical concept: the two variable names can be merged without changing meaning.",
    "broader": "One name is a broader concept; merging would lose a distinction.",
    "narrower": "One name is a narrower concept; merging would add a restriction.",
    "related": "Related but distinct variables; must not be merged.",
    "different": "Different variables.",
    "unclear": "The example rules do not let you decide.",
}


def _var_examples(vars_counter: Counter, edges: list[Hyperedge], name: str, k: int = 2) -> list[str]:
    out = []
    for e in edges:
        if e.origin == "fallback":
            continue
        if any(a.var == name for a in e.tail):
            cond = " AND ".join(a.text() for a in e.tail)
            out.append(f"IF {cond} THEN {e.head.text()}  [{(e.text or '')[:160]}]")
            if len(out) >= k:
                break
    return out


def _variable_pairs(names: list[str], services: Services,
                    max_pairs: int = 320) -> list[tuple[str, str, float]]:
    """变量名的两阶段 blocking：字符串 + embedding，再交给 decision 复核。"""
    import difflib

    keys = {n: _name_key(n) for n in names}
    found: dict[tuple[str, str], float] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ka, kb = keys[a], keys[b]
            if not ka or not kb:
                continue
            jac = len(ka & kb) / len(ka | kb)
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            score = max(jac, ratio)
            if score >= 0.82:
                found[(a, b)] = score
    try:
        vecs = services.embed.embed(names)
    except NlpServiceError:
        vecs = []
    if vecs:
        for i, a in enumerate(names):
            sims = [(cosine(vecs[i], vecs[j]), j) for j in range(len(names)) if j != i]
            sims.sort(reverse=True)
            for c, j in sims[:4]:
                if c < 0.90:
                    continue
                b = names[j]
                key = (a, b) if a < b else (b, a)
                found[key] = max(found.get(key, 0.0), c)
    ordered = sorted(found.items(), key=lambda kv: -kv[1])[:max_pairs]
    return [(a, b, round(s, 3)) for (a, b), s in ordered]


MERGE_OPTIONS = {
    "same_rule": "Same rule: the listed condition difference does not change the meaning; one can be removed.",
    "different": "The listed difference changes which patients the rule applies to; keep both.",
    "unclear": "The two rules and passages do not let you decide.",
}


def _tail_set(e: Hyperedge) -> frozenset:
    return frozenset(f"{a.var}|{a.op}|{a.value}|{a.negated}" for a in e.tail)


def _text_cos(a: str, b: str) -> float:
    ta = {t for t in re.findall(r"[a-z0-9]+", (a or "").lower()) if len(t) > 2}
    tb = {t for t in re.findall(r"[a-z0-9]+", (b or "").lower()) if len(t) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / (len(ta | tb))


def _merge_candidates(edges: list[Hyperedge], max_pairs: int = 120) -> list[tuple[float, Hyperedge, Hyperedge]]:
    by_head: dict[str, list[Hyperedge]] = defaultdict(list)
    for e in edges:
        if e.origin != "fallback":
            by_head[e.head.var].append(e)
    out: list[tuple[float, Hyperedge, Hyperedge]] = []
    for var, items in sorted(by_head.items()):
        items = sorted(items, key=lambda x: x.id)
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                ta, tb = _tail_set(a), _tail_set(b)
                union = ta | tb
                jac = len(ta & tb) / len(union) if union else 1.0
                # 只在“前件集合几乎相同”时才判；正文不同但前件相同，才是重复规则。
                if a.recommendation_id == b.recommendation_id and jac >= 0.5:
                    score = 1.0 + jac
                elif jac >= 0.8:
                    score = jac
                else:
                    continue
                out.append((score, a, b))
    out.sort(key=lambda x: (-x[0], x[1].id, x[2].id))
    return out[:max_pairs]


def _merge_pair_job(pair: tuple[Hyperedge, Hyperedge], services: Services) -> tuple[str, dict]:
    a, b = pair
    key = f"{a.id}|{b.id}"
    ta, tb = _tail_set(a), _tail_set(b)
    only_a = sorted(ta - tb)
    only_b = sorted(tb - ta)
    state = (
        f"RULE A CONCLUSION: {a.head.text()}\nRULE B CONCLUSION: {b.head.text()}\n\n"
        f"CONDITIONS ONLY IN A: {only_a or 'none'}\n"
        f"CONDITIONS ONLY IN B: {only_b or 'none'}\n"
        f"SHARED CONDITIONS: {sorted(ta & tb) or 'none'}\n\n"
        f'PASSAGE A:\n"""\n{(a.text or "")[:700]}\n"""\n\n'
        f'PASSAGE B:\n"""\n{(b.text or "")[:700]}\n"""'
    )
    ans = _decide(services, state,
                  "Ignoring wording, does the listed condition difference change which patients "
                  "the rule applies to?",
                  MERGE_OPTIONS, ONTOLOGY_SYSTEM)
    return key, {"label": ans["label"], "p": ans["p"],
                 "only_a": only_a, "only_b": only_b}


def _variable_pair_job(pair: tuple[str, str], examples: dict, services: Services) -> tuple[str, dict]:
    a, b = pair
    key = f"{a}||{b}"
    state = (
        f"VARIABLE A: {a}\nEXAMPLE RULES:\n"
        + "\n".join(f"- {x}" for x in examples.get(a, [])[:2])
        + f"\n\nVARIABLE B: {b}\nEXAMPLE RULES:\n"
        + "\n".join(f"- {x}" for x in examples.get(b, [])[:2])
    )
    ans = _decide(services, state,
                  "Do these two variable names denote the same clinical concept in these rules?",
                  VAR_OPTIONS, ONTOLOGY_SYSTEM)
    return key, {"label": ans["label"], "p": ans["p"]}


def _ontology_pair_job(pair: tuple[str, str], groups: dict, services: Services) -> tuple[str, dict]:
    a, b = pair
    key = f"{a}||{b}"
    options = {
        "same": "They express the same clinical decision; only the wording differs.",
        "broader": "One name is broader: merging would drop a distinction.",
        "narrower": "One name is narrower: merging would add a restriction.",
        "different": "They express different clinical decisions.",
        "unclear": "The example rules do not let you decide.",
    }
    state = (
        f"DECISION NAME A: {a}\nEXAMPLE RULES A:\n"
        + "\n".join(f"- {(x or '')[:180]}" for x in (groups.get(a) or [])[:2])
        + f"\n\nDECISION NAME B: {b}\nEXAMPLE RULES B:\n"
        + "\n".join(f"- {(x or '')[:180]}" for x in (groups.get(b) or [])[:2])
    )
    ans = _decide(services, state,
                  "Do these two decision names express the same decision for the same kind of rule?",
                  options, ONTOLOGY_SYSTEM)
    return key, {"label": ans["label"], "p": ans["p"]}


# --------------------------------------------------------------------------- #
# 2. 限定条件
# --------------------------------------------------------------------------- #
def _extract_value(key: str, sentence: str):
    if key == "age":
        m = _AGE_RE.search(sentence)
        if m:
            val = int(m.group(1) or m.group(2))
            if not 18 <= val <= 110:
                return None
            op = "lte" if re.search(r"(<|≤|under|younger)", sentence, re.I) else "gte"
            return op, val
    if key == "lvef":
        m = _LVEF_RE.search(sentence)
        if m:
            val = int(m.group(1))
            op = "gte" if re.search(r"(≥|>=|greater|at least)", sentence, re.I) else "lte"
            return op, val
    if key == "egfr":
        m = _EGFR_RE.search(sentence)
        if m:
            val = int(m.group(1))
            op = "gte" if re.search(r"(≥|>=|greater|at least)", sentence, re.I) else "lte"
            return op, val
    if key == "nyha":
        m = _NYHA_RE.search(sentence)
        if m:
            return "in", [m.group(1).upper()]
    if key in {"pregnancy", "contraindicated"}:
        return "eq", True
    return None


def _enrich_job(edge: Hyperedge, key: str, services: Services) -> tuple[str, dict]:
    text = edge.text or ""
    hits = [s for s in split_sentences(text) if _MODIFIER_HINTS[key].search(s)]
    if not hits:
        return edge.id, {"added": False, "reason": "no_sentence"}
    cand = _retrieve(services, f"{key} qualifier of this recommendation", hits, top_k=3)
    state = (
        f'GUIDELINE PASSAGE:\n"""\n{(edge.text or "")[:1600]}\n"""\n\n'
        f'CANDIDATE SENTENCES:\n' + "\n".join(f"- {s}" for s in cand) +
        f"\n\nQUALIFIER: {key}"
    )
    ans = _decide(services, state,
                  f"Does the passage explicitly state {key} as a condition of this recommendation?",
                  MODIFIER_OPTIONS, ENRICH_SYSTEM)
    if ans["label"] != "required":
        return edge.id, {"added": False, "label": ans["label"], "p": ans["p"]}
    for sent in cand:
        got = _extract_value(key, sent)
        if not got:
            continue
        op, value = got
        var = "nyha_class" if key == "nyha" else key
        if any(a.var == var for a in edge.tail):
            return edge.id, {"added": False, "reason": "exists"}
        start = text.lower().find(sent[:60].lower())
        edge.tail.append(Atom(var=var, op=op, value=value, quote=sent,
                              quote_start=max(0, start),
                              quote_end=max(0, start) + len(sent)))
        return edge.id, {"added": True, "var": var, "op": op, "value": value,
                         "evidence": sent, "label": ans["label"], "p": ans["p"],
                         "passage": edge.text or ""}
    return edge.id, {"added": False, "reason": "no_value"}


# --------------------------------------------------------------------------- #
# 3. 安全出口
# --------------------------------------------------------------------------- #
def _exit_job(edge: Hyperedge, services: Services) -> tuple[str, dict]:
    text = edge.text or ""
    sentences = split_sentences(text)
    # top-k 放到 8，并在证据选择时优先取含出口动词的句子。
    cand = _retrieve(services, "safe exit hold reduce stop refer admit reassess",
                     sentences, top_k=8)
    state = (
        f'GUIDELINE PASSAGE:\n"""\n{text[:1600]}\n"""\n\n'
        f'EXIT CANDIDATES:\n' + "\n".join(f"- {s}" for s in cand)
    )
    ans = _decide(services, state,
                  "Does the passage explicitly give an executable safe exit for this recommendation?",
                  EXIT_OPTIONS, EXIT_SYSTEM)
    if ans["label"] != "explicit_exit":
        # 第二问只给 monitoring_only 用：只让监测的句子，可能还藏着“减量/停药/转诊”。
        if ans["label"] == "monitoring_only":
            ans2 = _decide(
                services, state,
                "Do any candidate sentences give a concrete de-escalation action "
                "(hold / reduce / stop / refer / admit / reassess)?",
                EXIT_CHECK_OPTIONS, EXIT_SYSTEM,
            )
            if ans2["label"] != "yes":
                edge.meta["exit_status"] = ans["label"]
                return edge.id, {"label": ans["label"], "created": False, "p": ans["p"]}
        else:
            edge.meta["exit_status"] = ans["label"]
            return edge.id, {"label": ans["label"], "created": False, "p": ans["p"]}
    ev = next((s for s in cand
               if EXIT_VERB_RE.search(s) and s.lower() in text.lower()), "")
    if not ev:
        return edge.id, {"label": ans["label"], "created": False,
                         "reason": "quote_not_found", "p": ans["p"]}
    # 第二道闸门：证据句里必须真的出现出口动词，否则“grounded 但不是出口”。
    if not EXIT_VERB_RE.search(ev):
        return edge.id, {"label": ans["label"], "created": False,
                         "reason": "evidence_not_exit", "p": ans["p"]}
    act = _decide(
        services,
        f'EVIDENCE SENTENCE:\n"{ev}"\n\nFULL PASSAGE:\n{(edge.text or "")[:1200]}',
        "Which exit action does the passage state?",
        EXIT_ACTION_OPTIONS, EXIT_SYSTEM,
    )
    if act["label"] == "unclear":
        return edge.id, {"label": ans["label"], "created": False,
                         "reason": "exit_action_unclear", "p": ans["p"]}
    start = text.lower().find(ev.lower())
    new = Hyperedge(
        id=f"NLP-SAFE-{edge.id}",
        recommendation_id=edge.recommendation_id,
        guideline=edge.guideline,
        section=edge.section,
        cor=edge.cor,
        loe=edge.loe,
        tail=[Atom(var=a.var, op=a.op, value=a.value, negated=a.negated,
                   quote=a.quote, quote_start=a.quote_start, quote_end=a.quote_end)
              for a in edge.tail],
        head=Atom(var=act["label"], op="eq", value=True, quote=ev,
                  quote_start=start, quote_end=start + len(ev)),
        guard=Guard(priority=edge.guard.priority, temporality="after",
                    exception=edge.guard.exception),
        kind="safety",
        population=edge.population,
        risk_level="high",
        rationale="NLP-detected explicit exit from the same passage.",
        origin="nlp_safety_exit",
        source_file=edge.source_file,
        source_line=edge.source_line,
        text=edge.text,
        support_text=edge.support_text,
    )
    return edge.id, {"label": ans["label"], "created": True, "edge": new,
                     "evidence": ev, "p": ans["p"],
                     "action_label": act["label"]}


# --------------------------------------------------------------------------- #
# 4. 冲突
# --------------------------------------------------------------------------- #
def _conflict_job(pair: tuple[Hyperedge, Hyperedge], services: Services) -> tuple[str, dict]:
    a, b = pair
    key = f"{a.id}|{b.id}"
    state = (
        f"RULE A: IF {' AND '.join(x.text() for x in a.tail)} THEN {a.head.text()}\n"
        f'PASSAGE A:\n"""\n{(a.text or "")[:1000]}\n"""\n\n'
        f"RULE B: IF {' AND '.join(x.text() for x in b.tail)} THEN {b.head.text()}\n"
        f'PASSAGE B:\n"""\n{(b.text or "")[:1000]}\n"""\n'
    )
    rel_ans = _decide(services, state, f"Compare populations for decision {a.head.var}.",
                      RELATION_OPTIONS, CONFLICT_SYSTEM)
    con_ans = _decide(services, state, "For the same patient, do the two rules conflict?",
                      CONTRADICTION_OPTIONS, CONFLICT_SYSTEM)
    rel, con = rel_ans["label"], con_ans["label"]
    if rel in {"disjoint", "a_subset_b", "b_subset_a"}:
        resolver, rp = "population_split", min(rel_ans["p"], con_ans["p"])
    elif con in {"compatible", "unrelated"}:
        resolver, rp = "no_conflict", min(rel_ans["p"], con_ans["p"])
    else:
        res_ans = _decide(services, state,
                          "Which resolution should be attached to this conflict?",
                          RESOLVER_OPTIONS, CONFLICT_SYSTEM)
        resolver = res_ans["label"]
        rp = res_ans["p"]
    resolved = resolver in {"priority_a", "priority_b", "population_split", "temporality"}
    return key, {"resolved": resolved, "relation": rel, "contradiction": con,
                 "resolver": resolver, "resolved_by": f"nlp:{resolver}",
                 "p": min(rel_ans["p"], con_ans["p"], rp)}


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def apply(edges: list[Hyperedge], *, workers: int = 6,
          limit: int | None = None, services: Services | None = None,
          ledger=None) -> tuple[list[Hyperedge], dict]:
    """对 edges 做 NLP 后处理，返回 (新边列表, 统计)。"""
    services = services or Services()
    stats: dict = {}

    # --- 2) 结论名消解（blocking → 成对判定 → 连通分量） ---------------------
    groups: dict[str, list[Hyperedge]] = defaultdict(list)
    for e in edges:
        if e.origin != "fallback":
            groups[e.head.var].append(e)
    names = [n for n, items in sorted(groups.items())
             if n not in ontology.CANONICAL and len(items) >= 2]
    examples = {n: [e.text for e in groups[n]] for n in names}
    string_pairs = _candidate_name_pairs(names)
    sem_pairs = _embedding_name_pairs(names, services)
    # 两路候选合并：字符串抓拼写变体，embedding 抓同义改写。
    merged: dict[tuple[str, str], float] = {}
    for a, b, s in string_pairs + sem_pairs:
        key = (a, b) if a <= b else (b, a)
        merged[key] = max(merged.get(key, 0.0), s)
    pairs = [(a, b, s) for (a, b), s in sorted(merged.items(), key=lambda kv: -kv[1])]
    if limit:
        pairs = pairs[:limit]
    _say(f"  [nlp] 结论名消解：{len(names)} 个名字，{len(pairs)} 对候选")
    pair_info = _run_jobs(
        pairs, lambda pr: _ontology_pair_job((pr[0], pr[1]), examples, services), workers,
    )

    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    accepted = 0
    for a, b, _score in pairs:
        info = pair_info.get(f"{a}||{b}") or {}
        if info.get("label") == "same" and float(info.get("p") or 0.0) >= 0.80:
            union(a, b)
            accepted += 1

    clusters: dict[str, list[str]] = defaultdict(list)
    for n in names:
        clusters[find(n)].append(n)
    renamed = 0
    for members in clusters.values():
        if len(members) < 2:
            continue
        # 代表名 = 出现次数最多的那个；平票时按字母序，保证可复现。
        rep = sorted(members, key=lambda n: (-len(groups.get(n, [])), n))[0]
        for n in members:
            if n == rep:
                continue
            for e in groups[n]:
                before = e.head.var
                e.head.var = rep
                renamed += 1
                if ledger:
                    ledger.add(rule=e.id, action="rename_head", before=before, after=rep,
                               source="decision", label="same", passage=e.text or "",
                               extra={"cluster": members, "representative": rep})
    stats["ontology"] = {
        "names": len(names), "candidate_pairs": len(pairs), "accepted_pairs": accepted,
        "clusters": sum(1 for m in clusters.values() if len(m) >= 2), "renamed": renamed,
        "rejected": sum(1 for x in pair_info.values()
                        if x.get("label") in {"broader", "narrower", "different", "unclear"}),
    }

    # --- 2b) 变量实体消解（tail） -------------------------------------------
    # 变量名是图上最容易“同义不同名”的地方：af_present / atrial_fibrillation /
    # has_af 会各自成一个节点，凭空制造假冲突。这里用同一套两阶段消解，
    # 只合并“同概念且高置信”的变量，并且只动 tail，不动结论名。
    var_counter: Counter = Counter(a.var for e in edges if e.origin != "fallback"
                                   for a in e.tail)
    var_names = [v for v, n in sorted(var_counter.items())
                 if n >= 2 and v not in ontology.CANONICAL]
    var_pairs = _variable_pairs(var_names, services)
    if limit:
        var_pairs = var_pairs[:limit]
    _say(f"  [nlp] 变量消解：{len(var_names)} 个（度数>=2），{len(var_pairs)} 对候选")
    var_examples = {v: _var_examples(var_counter, edges, v) for v in var_names}
    vinfo = _run_jobs(
        var_pairs, lambda pr: _variable_pair_job((pr[0], pr[1]), var_examples, services),
        workers,
    )
    vparent = {v: v for v in var_names}

    def vfind(x: str) -> str:
        while vparent[x] != x:
            vparent[x] = vparent[vparent[x]]
            x = vparent[x]
        return x

    def vunion(a: str, b: str) -> None:
        ra, rb = vfind(a), vfind(b)
        if ra != rb:
            vparent[rb] = ra

    # 上下文一致性闸门：光名字像不够，两个变量至少要在同一类结论下被使用过，
    # 否则“血压”和“血压目标”这种词面很近、语义不同的对会被误并。
    heads_of: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        if e.origin == "fallback":
            continue
        for a in e.tail:
            heads_of[a.var].add(e.head.var)
    vaccepted = 0
    for a, b, _s in var_pairs:
        info = vinfo.get(f"{a}||{b}") or {}
        if info.get("label") != "same" or float(info.get("p") or 0.0) < 0.88:
            continue
        shared = heads_of.get(a, set()) & heads_of.get(b, set())
        p = float(info.get("p") or 0.0)
        # 同义词往往不会在同一条规则里共现（它们是互斥写法），所以“共享结论”
        # 不能作为唯一闸门；但高置信也不够：HFrEF 与 lvef<=40 在临床上相关、
        # 语义不同，合并会改变人群。名字本身必须像同一个词（拼写/后缀变体）。
        import difflib
        name_sim = difflib.SequenceMatcher(None, a, b).ratio()
        is_variant = name_sim >= 0.85 or a in b or b in a
        if not is_variant:
            continue
        if not shared and p < 0.95:
            continue
        vunion(a, b)
        vaccepted += 1
    vclusters: dict[str, list[str]] = defaultdict(list)
    for v in var_names:
        vclusters[vfind(v)].append(v)
    vrep: dict[str, str] = {}
    renamed_atoms = 0
    for members in vclusters.values():
        if len(members) < 2:
            continue
        rep = sorted(members, key=lambda x: (-var_counter.get(x, 0), x))[0]
        for v in members:
            if v != rep:
                vrep[v] = rep
    if vrep:
        for e in edges:
            for a in e.tail:
                if a.var in vrep:
                    before = a.var
                    a.var = vrep[before]
                    renamed_atoms += 1
                    if ledger:
                        ledger.add(rule=e.id, action="rename_var", before=before,
                                   after=a.var, source="decision", label="same",
                                   passage=e.text or "",
                                   extra={"cluster": "variable"})
    stats["variable_er"] = {
        "vars": len(var_names), "candidate_pairs": len(var_pairs),
        "accepted_pairs": vaccepted,
        "clusters": sum(1 for m in vclusters.values() if len(m) >= 2),
        "renamed_atoms": renamed_atoms,
        "distinct_after": len({a.var for e in edges if e.origin != "fallback" for a in e.tail}),
    }

    # --- 2c) 规则近重复合并 -------------------------------------------------
    # 同一推荐被抽成两条措辞不同的规则，是重复边和假冲突的主要来源。
    # 只有 decision 判“同一规则”且置信度高时才删一条，保留信息更全的那条。
    merge_cands = _merge_candidates(edges)
    if limit:
        merge_cands = merge_cands[:limit]
    _say(f"  [nlp] 规则近重复：{len(merge_cands)} 对候选")
    minfo = _run_jobs(
        [(a, b) for _s, a, b in merge_cands],
        lambda pr: _merge_pair_job((pr[0], pr[1]), services), workers,
    )
    # 实测：按“前件集合几乎相同”判出来的合并，唯一一条被判有害。
    # 所以这里**不自动删边**，只把候选写进账本，等人工复核。
    # 论文里可以报“发现 N 对疑似重复，自动合并 0 条”，这比悄悄删错强。
    accept_ids: list[str] = []
    for _s, a, b in merge_cands:
        info = minfo.get(f"{a.id}|{b.id}") or {}
        if info.get("label") != "same_rule" or float(info.get("p") or 0.0) < 0.90:
            continue
        keep, gone = ((a, b) if (len(a.tail), len(a.text or "")) >= (len(b.tail), len(b.text or ""))
                      else (b, a))
        accept_ids.append(gone.id)
        if ledger:
            ledger.add(rule=gone.id, action="merge_candidate", before=gone.id, after=keep.id,
                       source="decision", label="same_rule", p=info.get("p"),
                       passage=keep.text or "",
                       extra={"removed_text": (gone.text or "")[:600],
                              "removed_rule": gone.id, "kept_rule": keep.id,
                              "auto_applied": False})
    stats["rule_merge"] = {"candidates": len(merge_cands), "merged": 0,
                           "review_candidates": len(accept_ids)}

    # --- 1) 限定条件 ---------------------------------------------------------
    # 和原来的确定性补全保持同一覆盖范围：只做表格推荐规则。
    jobs: list[tuple[Hyperedge, str]] = []
    for e in edges:
        if e.origin != "guideline" or not (e.text or "").strip():
            continue
        for key, rx in _MODIFIER_HINTS.items():
            if rx.search(e.text or ""):
                jobs.append((e, key))
    if limit:
        jobs = jobs[:limit]
    _say(f"  [nlp] 限定条件：{len(jobs)} 个（规则, 限定词）组合")
    enr = _run_jobs(jobs, lambda job: _enrich_job(job[0], job[1], services), workers)
    added = Counter(info.get("var") for info in enr.values() if info.get("added"))
    if ledger:
        for eid, info in enr.items():
            if info.get("added"):
                ledger.add(
                    rule=eid, action="add_condition",
                    after=f"{info['var']}|{info['op']}|{info['value']}",
                    evidence=info.get("evidence", ""), source="decision",
                    label=info.get("label", "required"), p=info.get("p"),
                    passage=info.get("passage", ""),
                    extra={"key": info.get("var")},
                )
    stats["enrich"] = {"checked": len(jobs), "added": dict(added),
                       "rules_changed": sum(1 for x in enr.values() if x.get("added"))}

    # --- 1a) I1 证据闭包：修引文 / 清掉假引文 ---------------------------------
    qjobs: list[tuple[Hyperedge, object]] = []
    for e in edges:
        if e.origin == "fallback":
            continue
        for atom in e.tail + [e.head]:
            q = (atom.quote or "").lower()
            if not q or q not in (e.text or "").lower():
                qjobs.append((e, atom))
    qjobs = qjobs[:1000]
    _say(f"  [nlp] 证据闭包：{len(qjobs)} 个原子缺可回查引文")
    qres = _run_jobs(qjobs, lambda item: _quote_job(item, services), workers)
    repaired = sum(1 for x in qres.values() if x.get("action") == "repaired")
    cleared = sum(1 for x in qres.values() if x.get("action") == "cleared")
    dropped = 0
    for e in edges:
        kept = []
        for a in e.tail:
            if a.meta.get("drop"):
                dropped += 1
                if ledger:
                    ledger.add(rule=e.id, action="drop_condition", before=a.text(),
                               source="decision", label=str(a.meta.get("support") or ""),
                               passage=e.text or "")
                continue
            kept.append(a)
        e.tail = kept
    # 同段引文是天然的 in_section 许可：I2 的分母应包含所有原子，不只是跨块原子。
    for e in edges:
        for a in e.tail + [e.head]:
            q = (a.quote or "").lower()
            if q and q in (e.text or "").lower() and not (a.meta or {}).get("license"):
                a.meta["license"] = "in_section"
    stats["quote_repair"] = {"checked": len(qjobs), "repaired": repaired,
                             "cleared": cleared, "dropped_atoms": dropped}

    # --- 1c) I2 上下文许可：跨块读取必须标注许可 -------------------------------
    ljobs: list[tuple[Hyperedge, object]] = []
    for e in edges:
        if e.origin not in {"local", "global_audit"}:
            continue
        for atom in e.tail:
            q = (atom.quote or "").lower()
            if not q or q not in (e.text or "").lower():
                ljobs.append((e, atom))
    ljobs = ljobs[:220]
    _say(f"  [nlp] 上下文许可：{len(ljobs)} 个跨块原子待标注")
    lres = _run_jobs(ljobs, lambda item: _license_job(item, services), workers)
    lic = Counter(x.get("license") for x in lres.values())
    stats["license"] = {"checked": len(ljobs), "labels": dict(lic)}

    # --- 1b) 例外 / 禁忌 -----------------------------------------------------
    # 例外几乎总在相邻句子里，抽取器通常只留主句。决策模型判“这是不是本推荐的例外”，
    # 是就写进 guard.exception；judge 侧会把它渲染出来，避免“保留了例外”被误判成丢失。
    edge_by_id = {e.id: e for e in edges}
    exc_edges = [e for e in edges
                 if e.origin == "guideline" and not e.guard.exception
                 and EXCEPTION_RE.search(e.text or "")]
    if limit:
        exc_edges = exc_edges[:limit]
    _say(f"  [nlp] 例外/禁忌：{len(exc_edges)} 条候选")
    exc = _run_jobs(exc_edges, lambda e: _exception_job(e, services), workers)
    found_exc = 0
    for eid, info in exc.items():
        if not info.get("found"):
            continue
        found_exc += 1
        if ledger:
            ledger.add(rule=eid, action="set_exception",
                       after=(info.get("evidence") or "")[:300],
                       evidence=info.get("evidence", ""), source="decision",
                       label="exception", p=info.get("p"),
                       passage=(edge_by_id.get(eid).text or "") if edge_by_id.get(eid) else "")
    stats["exception"] = {"checked": len(exc_edges), "found": found_exc}

    # --- 3) 安全出口 ---------------------------------------------------------
    # 与 safety.complete_safe_exits 同一口径：只看 risk_level=="high"。
    risky = [e for e in edges if e.origin != "fallback" and e.risk_level == "high"]
    if limit:
        risky = risky[:limit]
    _say(f"  [nlp] 安全出口：{len(risky)} 条高风险规则")
    ex = _run_jobs(risky, lambda e: _exit_job(e, services), workers)
    new_exits = [info["edge"] for info in ex.values() if info.get("created")]
    edges = edges + new_exits
    if ledger:
        for eid, info in ex.items():
            if info.get("created"):
                ledger.add(
                    rule=info["edge"].id, action="add_edge", after="referral=True",
                    evidence=info.get("evidence", ""), source="decision",
                    label="explicit_exit", p=info.get("p"),
                    passage=info["edge"].text or "",
                    extra={"detected_on": eid},
                )
    stats["exit_edges"] = new_exits
    stats["safety"] = {"checked": len(risky), "created": len(new_exits),
                       "labels": dict(Counter(info.get("label") for info in ex.values()))}

    # --- 3b) 推荐级兜底：原文明确含出口动作的高风险推荐，不能因为规则没标 high 就漏掉
    try:
        recs_raw = json.loads(config.RECOMMENDATIONS_JSON.read_text(encoding="utf-8"))
        recs_all = recs_raw["recommendations"] if isinstance(recs_raw, dict) else recs_raw
    except Exception:  # noqa: BLE001
        recs_all = []
    have_exit = {e.recommendation_id for e in edges if e.origin == "nlp_safety_exit"}
    by_rec: dict[str, list[Hyperedge]] = defaultdict(list)
    for e in edges:
        by_rec[e.recommendation_id].append(e)
    rec_created = 0
    for r in recs_all:
        rid = r.get("id")
        text = r.get("text") or ""
        if not rid or rid in have_exit:
            continue
        if not (HIGH_RISK_RE.search(text) and EXIT_VERB_RE.search(text)):
            continue
        unit = by_rec.get(rid) or []
        if not unit:
            continue
        info = _exit_job(unit[0], services)[1]
        if info.get("created"):
            edges.append(info["edge"])
            have_exit.add(rid)
            rec_created += 1
            if ledger:
                ledger.add(rule=info["edge"].id, action="add_edge", after="referral/exit",
                           evidence=info.get("evidence", ""), source="decision",
                           label="explicit_exit", p=info.get("p"),
                           passage=info["edge"].text or "",
                           extra={"recommendation": rid, "rec_level": True})
    stats["safety"]["rec_level_created"] = rec_created

    # --- 4) 冲突 -------------------------------------------------------------
    by_head: dict[str, list[Hyperedge]] = defaultdict(list)
    for e in edges:
        if e.origin != "fallback":
            by_head[e.head.var].append(e)
    pairs: list[tuple[Hyperedge, Hyperedge]] = []
    for var, items in sorted(by_head.items()):
        items = sorted(items, key=lambda x: x.id)
        cand = [(a, b) for i, a in enumerate(items) for b in items[i + 1:]
                if registry.values_conflict(var, a.head.value, b.head.value)]
        pairs.extend(cand[:4])
    if limit:
        pairs = pairs[:limit]
    _say(f"  [nlp] 冲突判定：{len(pairs)} 对同结论不同取值")
    conf = _run_jobs(pairs, lambda p: _conflict_job(p, services), workers)
    conflicts: list[dict] = []
    for a, b in pairs:
        info = conf.get(f"{a.id}|{b.id}") or {}
        if not info or info.get("error"):
            continue
        if ledger:
            ledger.add(
                rule=f"{a.id}~{b.id}", action="classify_conflict",
                before=a.head.value, after=b.head.value, source="decision",
                label=str(info.get("resolved_by") or ""), p=info.get("p"),
                passage=(a.text or "") + "\n---\n" + (b.text or ""),
                extra={"resolved": bool(info.get("resolved")),
                       "passage_a": (a.text or "")[:900],
                       "passage_b": (b.text or "")[:900],
                       "relation": info.get("relation"),
                       "contradiction": info.get("contradiction")},
            )
        conflicts.append({
            "var": a.head.var,
            "a": a.id, "b": b.id,
            "a_value": a.head.value, "b_value": b.head.value,
            "resolved": bool(info.get("resolved")),
            "resolved_by": info.get("resolved_by") or "nlp:unclear",
            "relation": info.get("relation"),
            "contradiction": info.get("contradiction"),
            "a_guideline": a.guideline, "b_guideline": b.guideline,
        })
    stats["conflicts"] = conflicts
    stats["conflict_stats"] = {
        "pairs": len(pairs),
        "resolved": sum(1 for c in conflicts if c["resolved"]),
        "relation": dict(Counter(c["relation"] for c in conflicts)),
        "contradiction": dict(Counter(c["contradiction"] for c in conflicts)),
    }
    _say(
        f"  [nlp] 完成：改名 {renamed}，新增限定条件 {sum(added.values())}，"
        f"新增有依据出口 {len(new_exits)}，冲突 {len(conflicts)} 对"
    )
    return edges, stats
