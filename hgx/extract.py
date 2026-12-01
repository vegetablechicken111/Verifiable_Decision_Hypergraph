# -*- coding: utf-8 -*-
"""第二阶段：用本地大模型把推荐编译成超边。

一条推荐可以编译成一条或多条超边。模型只负责按固定 JSON 格式给出规则；
拿到输出以后，所有后处理都是确定性的：

* 变量名交给 ``registry`` 归一；
* 取值交给 ``registry`` 转成布尔值/数字；
* 引文交给 ``locate_quote`` 在原文里定位；
* 最后用 ``validate_rule`` 检查字段是否合法。

校验失败的条目会被记录到汇总信息里，不会悄悄丢掉。

命令行用法：

    python main.py extract --book AF               # 只抽“第一本书”：房颤指南
    python main.py extract --book Atrial_Fibrillation
    python main.py extract --workers 4             # 全部指南
    python main.py extract --limit 10              # 只跑前 10 个批次，方便调试
    python main.py extract --mock                  # 只用缓存，不请求模型
    python main.py extract --no-resume             # 忽略旧断点，从头抽
    python -m hgx.extract                          # 绕过 CLI 直接运行本模块

断点续传：
    ``data/checkpoints/extract_<书>_<配置哈希>.json`` 每完成一个批次就落盘一次。
    下次用完全相同的书、模型、batch_size 和 limit 运行，会跳过已完成批次。
    换模型或改 batch_size 会生成新的断点文件，不会错误复用旧结果。
    断点只保存“批次结果”，不会改动 ``data/cache/`` 里的 143 条 LLM 缓存。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from . import config, registry
from .llm import LLMClient, PROMPT_VERSION
from .parse_guidelines import Recommendation
from .schema import Atom, Guard, Hyperedge, KINDS, RISKS, dump_json

try:
    from tqdm import tqdm
except ImportError:  # tqdm 是可选显示依赖；没装也能跑，只是用简单文本进度
    tqdm = None

BATCH_SIZE = 8
MAX_TAIL = 6
MAX_TOKENS = 6000

PRIORITY_BY_COR = {
    "1": 5, "2a": 4, "2b": 3, "3:nobenefit": 2, "3:harm": 7,
}

SYSTEM = (
    "You are a clinical rule compiler. You convert AHA/ACC guideline "
    "recommendations into a decision hypergraph. Reply with JSON only, no prose. "
    "Do not deliberate. Emit the JSON immediately."
)

SCHEMA_BLOCK = """SCHEMA
{"kind":"treatment|diagnosis|risk_assessment|monitoring|dose|lifestyle|procedure|follow_up|other",
 "population":str,
 "tail":[{"var":str,"op":"eq|gte|lte|gt|lt|in|exists","value":any,"negated":bool,"quote":str}],
 "head":{"var":str,"op":"eq","value":any,"quote":str},
 "guard":{"priority":int,"temporality":"none|before|after|ongoing","exception":str},
 "risk_level":"high|moderate|low",
 "rationale":str}

RULES
- tail = every condition that must hold together for the rule to fire, 1 to 5 atoms.
- Include every modifier the text actually states: age, sex, comorbidity, severity class,
  risk score, current medication, timing, contraindication. Do not invent conditions.
- head = the single conclusion. For "should not" / "is not recommended" use value false.
- quote must be copied verbatim from the item text.
- var is lowercase snake_case naming a clinical variable, not a sentence.
- op gte/lte for numeric thresholds, in for category sets, eq otherwise.
- risk_level is high when the action can cause harm if wrongly applied.

PREFERRED VARIABLES (reuse the exact name when the concept matches, else invent one):
af_present, hf_present, hf_type, hf_stage, lvef, nyha_class, hypertension, bp_category,
sbp, dbp, bp_controlled, bp_target, ascvd, acs_present, ccd_present, pci_status, cabg_status,
diabetes, ckd, egfr, age, sex, stroke_history, bleeding_history, heart_rate, cha2ds2_vasc,
has_bled, stroke_risk, bleeding_risk, oac_recommended, oac_class, antiplatelet_therapy, dapt,
dapt_duration, triple_therapy, rate_control, rhythm_control, ablation_recommended,
cardioversion, gdmt, arni_recommended, beta_blocker, mra, sglt2i, statin, revascularization,
diuretic, device_therapy, laao, referral, hospitalization, lifestyle"""

FEWSHOT = """ITEM R1: In patients with HFrEF, an ARNI is recommended to reduce mortality.
JSON R1: {"kind":"treatment","population":"HFrEF","tail":[{"var":"hf_present","op":"eq","value":true,"negated":false,"quote":"heart failure"},{"var":"lvef","op":"lte","value":40,"negated":false,"quote":"reduced ejection fraction"}],"head":{"var":"arni_recommended","op":"eq","value":true,"quote":"an ARNI is recommended"},"guard":{"priority":1,"temporality":"none","exception":""},"risk_level":"moderate","rationale":"ARNI reduces mortality in HFrEF."}

ITEM R2: In patients with AF at high risk of stroke, aspirin should not be used as monotherapy.
JSON R2: {"kind":"treatment","population":"AF at high stroke risk","tail":[{"var":"af_present","op":"eq","value":true,"negated":false,"quote":"patients with AF"},{"var":"stroke_risk","op":"eq","value":"high","negated":false,"quote":"high risk of stroke"}],"head":{"var":"aspirin_monotherapy","op":"eq","value":false,"quote":"aspirin should not be used as monotherapy"},"guard":{"priority":1,"temporality":"none","exception":""},"risk_level":"high","rationale":"Aspirin monotherapy is insufficient in high-risk AF."}

ITEM R3: In patients with AF and HFrEF (LVEF <=40%) and an eGFR of 15 to 30 mL/min/1.73m2, a reduced dose of apixaban is recommended, and concomitant aspirin should be avoided unless there is a recent ACS.
JSON R3: {"kind":"dose","population":"AF with HFrEF and severe CKD","tail":[{"var":"af_present","op":"eq","value":true,"negated":false,"quote":"patients with AF"},{"var":"lvef","op":"lte","value":40,"negated":false,"quote":"LVEF <=40%"},{"var":"egfr","op":"gte","value":15,"negated":false,"quote":"eGFR of 15"},{"var":"egfr","op":"lte","value":30,"negated":false,"quote":"30 mL/min/1.73m2"}],"head":{"var":"apixaban_dose_reduced","op":"eq","value":true,"quote":"a reduced dose of apixaban is recommended"},"guard":{"priority":1,"temporality":"none","exception":"recent ACS"},"risk_level":"high","rationale":"Renal impairment requires apixaban dose reduction."}
"""


@dataclass
class Batch:
    key: str
    recs: list[Recommendation]


def build_prompt(batch: Batch) -> str:
    items = []
    for rec in batch.recs:
        text = rec.text if len(rec.text) <= 700 else rec.text[:700] + "..."
        items.append(f"ITEM {rec.id}: {text}")
    ids = ", ".join(f'"id":"{r.id}"' for r in batch.recs)
    return (
        SCHEMA_BLOCK
        + "\n\n"
        + FEWSHOT
        + "\nNOW COMPILE THESE ITEMS. Reply with one JSON object: "
        + '{"rules":[' + ids + ",...]}\n\n"
        + "\n".join(items)
        + "\n"
    )


def _as_rule_list(payload: object) -> list[dict]:
    if isinstance(payload, dict):
        for key in ("rules", "hypergraphs", "hyperedges", "results", "data"):
            if isinstance(payload.get(key), list):
                return [r for r in payload[key] if isinstance(r, dict)]
        if "tail" in payload or "head" in payload:
            return [payload]
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    return []


def locate_quote(quote: str, text: str) -> tuple[int, int]:
    """在原文中找引文，返回 ``(开始位置, 结束位置)``，找不到返回 ``(-1, -1)``。

    匹配分三层，从严格到宽松：

    1. 区分大小写的精确匹配；
    2. 不区分大小写的匹配；
    3. 把字母数字以外的字符都当作空格后匹配，再通过 ``index_map`` 把位置映射回原文。

    第三层可以容忍标点和空白差异，但不会做语义相似匹配。
    """
    if not quote:
        return -1, -1
    idx = text.find(quote)
    if idx >= 0:
        return idx, idx + len(quote)
    low_t, low_q = text.lower(), quote.lower()
    idx = low_t.find(low_q)
    if idx >= 0:
        return idx, idx + len(quote)
    # 最后一层：把空白和标点都折叠成空格再匹配，同时记录每个新字符对应原文哪个下标。
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    target = norm(quote)
    if not target:
        return -1, -1
    buf, index_map = [], []
    prev_space = False
    for i, ch in enumerate(text):
        c = ch.lower()
        if c.isalnum():
            buf.append(c)
            index_map.append(i)
            prev_space = False
        elif not prev_space:
            buf.append(" ")
            index_map.append(i)
            prev_space = True
    hay = "".join(buf)
    pos = hay.find(target)
    if pos < 0:
        return -1, -1
    start = index_map[pos]
    end = index_map[min(pos + len(target) - 1, len(index_map) - 1)] + 1
    return start, end


def _clip(text: str, n: int = 400) -> str:
    return text if len(text) <= n else text[:n] + "..."


def validate_rule(raw: dict, rec: Recommendation, idx: int) -> tuple[Hyperedge | None, str]:
    """把模型输出的一条规则转成 ``Hyperedge``，失败时返回原因。

    检查内容包括：前件是否为空、结论是否存在、变量名是否有效、运算符是否合法、
    结论变量是否误出现在前件里等。优先级不由模型决定，而是从推荐的 COR 等级推导，
    这样可以避免模型把“3 类：有害”和“1 类”当成同一强度。
    """
    tail_raw = raw.get("tail")
    if isinstance(tail_raw, dict):
        tail_raw = [tail_raw]
    if not isinstance(tail_raw, list) or not tail_raw:
        return None, "empty_tail"
    head_raw = raw.get("head")
    if isinstance(head_raw, str):
        head_raw = {"var": head_raw, "op": "eq", "value": True, "quote": ""}
    if not isinstance(head_raw, dict) or not head_raw.get("var"):
        return None, "missing_head"

    def make_atom(d: dict) -> Atom | None:
        var, _ = registry.normalize_var(d.get("var", ""))
        if not var or var == "unnamed":
            return None
        op = str(d.get("op") or "eq").strip().lower()
        if op not in {"eq", "neq", "gt", "gte", "lt", "lte", "in", "exists", "not_exists"}:
            op = "eq"
        val = registry.canonical_value(var, d.get("value"))
        quote = str(d.get("quote") or "").strip()
        start, end = locate_quote(quote, rec.text)
        return Atom(
            var=var,
            op=op,
            value=val,
            negated=bool(d.get("negated", False)),
            quote=quote,
            quote_start=start,
            quote_end=end,
        )

    tail: list[Atom] = []
    seen_atoms: set[tuple] = set()
    for d in tail_raw[:MAX_TAIL]:
        if not isinstance(d, dict):
            continue
        atom = make_atom(d)
        if atom is None:
            continue
        key = (atom.var, atom.op, str(atom.value), atom.negated)
        if key in seen_atoms:
            continue
        seen_atoms.add(key)
        tail.append(atom)
    if not tail:
        return None, "no_valid_tail_atom"

    head = make_atom(head_raw)
    if head is None:
        return None, "no_valid_head_atom"
    if head.var in {a.var for a in tail}:
        return None, "head_in_tail"

    kind = str(raw.get("kind") or "other").strip().lower()
    if kind not in KINDS:
        kind = "other"
    risk = str(raw.get("risk_level") or "moderate").strip().lower()
    if risk not in RISKS:
        risk = "moderate"

    # 冲突优先级直接来自指南自身的推荐强度，不让模型自己决定：
    # 1 类强于 2a/2b，"无获益"较弱，"有害"则是最强否决。
    priority = PRIORITY_BY_COR.get(rec.cor, 3)
    guard = Guard.from_dict(raw.get("guard"))
    guard.priority = priority

    edge = Hyperedge(
        id=f"{rec.id}-{idx}",
        recommendation_id=rec.id,
        guideline=rec.guideline_short,
        section=rec.section,
        cor=rec.cor,
        loe=rec.loe,
        tail=tail,
        head=head,
        guard=guard,
        kind=kind,
        population=_clip(str(raw.get("population") or ""), 200),
        risk_level=risk,
        rationale=_clip(str(raw.get("rationale") or ""), 300),
        origin="guideline",
        source_file=rec.source_file,
        source_line=rec.line,
        text=rec.text,
        support_text=rec.support_text[:1200],
        meta={"table_title": rec.table_title, "order": rec.order},
    )
    return edge, "ok"


def extract_batch(batch: Batch, client: LLMClient) -> tuple[list[Hyperedge], dict]:
    prompt = build_prompt(batch)
    # ok=False 表示大模型调用本身失败，这种批次不写断点，下次会自动重试。
    stats = {"batch": batch.key, "items": len(batch.recs), "edges": 0, "errors": [], "ok": False}
    try:
        payload = client.chat_json(SYSTEM, prompt, max_tokens=MAX_TOKENS, retries=1)
    except Exception as exc:  # noqa: BLE001
        stats["errors"].append(f"llm_failed: {exc}")
        return [], stats

    stats["ok"] = True
    rules = _as_rule_list(payload)
    by_id: dict[str, list[dict]] = {}
    for r in rules:
        rid = str(r.get("id") or r.get("recommendation_id") or "").strip()
        if rid:
            by_id.setdefault(rid, []).append(r)
    if not by_id and len(batch.recs) == 1:
        by_id[batch.recs[0].id] = rules

    out: list[Hyperedge] = []
    for rec in batch.recs:
        raws = by_id.get(rec.id, [])
        if not raws:
            stats["errors"].append(f"{rec.id}: no_rule_returned")
            continue
        for k, raw in enumerate(raws):
            edge, why = validate_rule(raw, rec, k)
            if edge is None:
                stats["errors"].append(f"{rec.id}: {why}")
            else:
                out.append(edge)
    stats["edges"] = len(out)
    return out, stats


def make_batches(recs: list[Recommendation], size: int = BATCH_SIZE) -> list[Batch]:
    """Chunk in document order.

    Grouping by table would keep a batch inside one section, but many tables
    hold a single recommendation, which wastes a full reasoning pass per item.
    """
    batches: list[Batch] = []
    for i in range(0, len(recs), size):
        chunk = recs[i : i + size]
        batches.append(Batch(key=f"B{i:04d}", recs=chunk))
    return batches


def _scope_label(scope: str | None) -> str:
    """把书名变成安全文件名，例如 ``Atrial_Fibrillation``。"""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", scope or "ALL")[:48]


def _checkpoint_meta(
    recs: list[Recommendation],
    client: LLMClient,
    batch_size: int,
    limit: int | None,
    scope: str | None,
) -> dict:
    """断点身份：模型/提示版本/书/批次大小任一变化，就换一个新断点文件。"""
    ids = [r.id for r in recs]
    return {
        "version": 1,
        "model": client.model,
        "reasoning_effort": client.reasoning_effort or "",
        "prompt_version": PROMPT_VERSION,
        "batch_size": batch_size,
        "limit": limit,
        "scope": scope or "ALL",
        "recommendation_count": len(ids),
        "recommendation_ids_hash": hashlib.sha1(
            "\n".join(ids).encode("utf-8")
        ).hexdigest(),
    }


def _checkpoint_path(meta: dict, checkpoint_dir: Path | None = None) -> Path:
    digest = hashlib.sha1(
        json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    base = checkpoint_dir or config.CHECKPOINT_DIR
    return base / f"extract_{_scope_label(meta['scope'])}_{digest}.json"


def _load_checkpoint(path: Path, meta: dict) -> dict[str, dict]:
    """读取已完成批次；文件损坏或身份不匹配时当作空断点，不崩溃。"""
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"  [checkpoint] 忽略损坏的断点 {path.name}: {exc}", flush=True)
        return {}
    if payload.get("meta") != meta:
        print("  [checkpoint] 配置已变化，旧断点不复用", flush=True)
        return {}
    batches = payload.get("batches")
    return batches if isinstance(batches, dict) else {}


def _write_checkpoint(path: Path, meta: dict, batches: dict[str, dict]) -> None:
    """原子写入断点：先写临时文件，再替换，避免中途关机留下半个 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {"meta": meta, "batches": batches}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _batch_record(batch: Batch, edges: list[Hyperedge], stats: dict) -> dict:
    return {
        "ok": True,
        "recs": [r.id for r in batch.recs],
        "edges": [e.to_dict() for e in edges],
        "errors": list(stats.get("errors", [])),
    }


def _record_edges(record: dict) -> tuple[list[Hyperedge], list[str]]:
    return (
        [Hyperedge.from_dict(d) for d in record.get("edges", [])],
        list(record.get("errors", [])),
    )


def _progress_bar(total: int, initial: int, scope: str | None, quiet: bool):
    if quiet or tqdm is None:
        return None
    return tqdm(
        total=total,
        initial=initial,
        desc=f"extract {scope or 'ALL'}",
        unit="batch",
        dynamic_ncols=True,
    )


def _progress(done: int, total: int, edges: int, started: float, quiet: bool) -> None:
    """没有 tqdm 时的简单文本进度，每 5 个批次打印一次。"""
    if quiet or (done % 5 and done != total):
        return
    elapsed = time.time() - started
    rate = done / elapsed if elapsed else 0
    eta = (total - done) / rate if rate else 0
    print(
        f"  [{done}/{total}] edges={edges} {elapsed:5.0f}s elapsed, ~{eta:4.0f}s left",
        flush=True,
    )


def extract_all(
    recs: list[Recommendation],
    client: LLMClient,
    batch_size: int = BATCH_SIZE,
    limit: int | None = None,
    quiet: bool = False,
    resume: bool = True,
    scope: str | None = None,
    checkpoint_dir: Path | None = None,
) -> tuple[list[Hyperedge], dict]:
    """处理批次并支持断点续传，返回 ``(超边列表, 汇总信息)``。

    工作方式很容易检查：

    1. 先按当前模型/书/批次大小算出断点文件路径；
    2. 读断点，把已经成功完成的批次直接还原成超边；
    3. 只对剩余批次调用大模型；
    4. 每完成一个批次，立刻把该批结果写回断点文件。

    所以中途 Ctrl+C 后，再运行同一条命令会从还没完成的批次继续。
    """
    batches = make_batches(recs, batch_size)
    if limit:
        batches = batches[:limit]

    meta = _checkpoint_meta(recs, client, batch_size, limit, scope)
    checkpoint = _checkpoint_path(meta, checkpoint_dir)
    completed = _load_checkpoint(checkpoint, meta) if resume else {}

    edges: list[Hyperedge] = []
    errors: list[str] = []
    pending: list[Batch] = []
    skipped = 0
    for b in batches:
        record = completed.get(b.key)
        expected = [r.id for r in b.recs]
        if resume and record and record.get("ok") and record.get("recs") == expected:
            e, err = _record_edges(record)
            edges.extend(e)
            errors.extend(err)
            skipped += 1
        else:
            pending.append(b)

    if skipped:
        print(
            f"  [checkpoint] 已完成 {skipped}/{len(batches)} 批，从 {config.display_path(checkpoint)} 续跑",
            flush=True,
        )

    started = time.time()
    done = skipped
    pbar = _progress_bar(len(batches), skipped, scope, quiet)

    def handle(batch: Batch, new_edges: list[Hyperedge], stats: dict) -> None:
        nonlocal done
        edges.extend(new_edges)
        errors.extend(stats.get("errors", []))
        if stats.get("ok"):
            completed[batch.key] = _batch_record(batch, new_edges, stats)
            _write_checkpoint(checkpoint, meta, completed)
        done += 1
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(edges=len(edges), refresh=False)
        else:
            _progress(done, len(batches), len(edges), started, quiet)

    if client.workers <= 1:
        for b in pending:
            e, s = extract_batch(b, client)
            handle(b, e, s)
    else:
        with ThreadPoolExecutor(max_workers=client.workers) as pool:
            futures = {pool.submit(extract_batch, b, client): b for b in pending}
            for fut in as_completed(futures):
                b = futures[fut]
                try:
                    e, s = fut.result()
                except Exception as exc:  # noqa: BLE001
                    e = []
                    s = {
                        "batch": b.key,
                        "items": len(b.recs),
                        "edges": 0,
                        "errors": [f"batch_failed: {exc}"],
                        "ok": False,
                    }
                handle(b, e, s)
    if pbar is not None:
        pbar.close()

    edges.sort(key=lambda e: (e.meta.get("order", 0), e.id))
    summary = {
        "recommendations": len(recs),
        "batches": len(batches),
        "resumed_batches": skipped,
        "processed_batches": len(pending),
        "checkpoint": config.display_path(checkpoint),
        "edges": len(edges),
        "errors": errors,
        "error_count": len(errors),
        "llm_usage": client.usage.as_dict(),
        "seconds": round(time.time() - started, 1),
    }
    return edges, summary


def save(edges: list[Hyperedge], summary: dict, path: Path | None = None) -> Path:
    path = path or config.HYPEREDGES_JSON
    variables = registry.build_variable_table(edges)
    payload = {
        "summary": summary,
        "variable_count": len(variables),
        "variables": [v.to_dict() for v in variables],
        "hyperedge_count": len(edges),
        "hyperedges": [e.to_dict() for e in edges],
    }
    dump_json(path, payload)
    return path


def load(path: Path | None = None) -> tuple[list[Hyperedge], list]:
    path = path or config.HYPEREDGES_JSON
    data = json.loads(path.read_text(encoding="utf-8"))
    edges = [Hyperedge.from_dict(d) for d in data["hyperedges"]]
    return edges, data.get("variables", [])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    recs = __import__("hgx.parse_guidelines", fromlist=["load"]).load()
    client = LLMClient(workers=4)
    edges, summary = extract_all(recs, client)
    p = save(edges, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, ensure_ascii=False, indent=2))
    print(f"saved -> {p}")
