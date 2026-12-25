# -*- coding: utf-8 -*-
"""基准评测公共常量、统一输出规范、路径/系统映射与 JSON 辅助。"""
from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .. import 配置 as config

ROOT = config.ROOT
DATA_PATH = config.DATA_DIR / "疑难评测pilot_200题.json"
BENCH_OUT_DIR = config.OUT_DIR / "基准200"
CPG_ROOT = Path(r"D:\CPGPrompt")
NICE_ROOT = Path(r"D:\NICE2ASP")
KG_ROOT = ROOT / "KG_LightRAG_GraphRAG_完整包_2026-12-16"
KG_GRAPHRAG = KG_ROOT / "graphrag"
KG_LIGHTRAG = KG_ROOT / "lightrag"
KG_HYPERGRAPHRAG = ROOT / "kg" / "hypergraphrag"
KG_NAIVERAG = ROOT / "kg" / "naiverag"

SYSTEMS: "OrderedDict[str, dict]" = OrderedDict([
    ("vdh", {"label": "我们的工作(VDH-Low/Spark X2.6)", "short": "VDH", "desc": "VDH-Low（Head/Tail Spark X2.6 + 本地 NLP/Beam）"}),
    ("cpgprompt", {"label": "CPGPrompt", "short": "CPG", "desc": "独立决策树遍历 + LLM 叶子翻译（讯飞 Spark X2.6）"}),
    ("nice2asp", {"label": "NICE2ASP", "short": "NICE", "desc": "facts + 现有 ASP 规则 + clingo + LLM 翻译（讯飞 Spark X2.6）"}),
    ("graphrag_local", {"label": "GraphRAG(local)", "short": "GraphRAG", "desc": "GraphRAG local 检索上下文 + 统一回答器（讯飞 Spark X2.6）"}),
    ("lightrag_local", {"label": "LightRAG(local)", "short": "LightRAG", "desc": "LightRAG local 检索上下文 + 统一回答器（讯飞 Spark X2.6）"}),
    ("hypergraphrag", {"label": "HyperGraphRAG(hybrid)", "short": "HyperGraphRAG", "desc": "HyperGraphRAG 官方 hybrid 检索上下文 + 统一回答器（讯飞 Spark X2.6）"}),
    ("naive_rag", {"label": "Naive RAG(召回+重排)", "short": "NaiveRAG", "desc": "LangChain 切块 + BGE-M3 向量召回 + BGE Reranker 重排 + 统一回答器（讯飞 Spark X2.6）"}),
    ("ablation_keyword_symbolic", {
        "label": "消融1 关键词检索+符号推理(无神经模型)",
        "short": "Abl-KeywordSym",
        "desc": "纯关键词 BM25 检索 + VDH 符号推理；不调用 LLM/Embedding/Reranker/Decision",
    }),
    ("ablation_decision_only", {
        "label": "消融2 纯 Decision 推理(无符号逻辑)",
        "short": "Abl-Decision",
        "desc": "Embedding 召回 + Reranker + Decision model 直接选规则；不做符号规则求值",
    }),
    ("ablation_retrieval_rerank", {
        "label": "消融3 纯检索+重排(类似GraphRAG/LightRAG)",
        "short": "Abl-Retrieval",
        "desc": "Embedding 召回 + BGE Reranker + 统一回答器；不做 Decision/符号核心",
    }),
    ("ablation_greedy_decode", {
        "label": "消融4 Greedy Decode 贪婪补证(无Beam)",
        "short": "Abl-Greedy",
        "desc": "保留 Embedding/Reranker/Decision/符号核心与 Head/Tail，仅将 Beam Search 替换为 Greedy Decoding",
    }),
])

# `--systems all` 只包含主表系统；消融实验需显式指定，避免误把消融加进主表。
DEFAULT_SYSTEM_KEYS = (
    "vdh", "cpgprompt", "nice2asp", "graphrag_local", "lightrag_local",
    "hypergraphrag", "naive_rag",
)

SYSTEM_ALIASES = {
    "vdh": "vdh", "vhd": "vdh", "我们的工作": "vdh", "我们的工作(vdh)": "vdh", "ours": "vdh",
    "cpg": "cpgprompt", "cpgprompt": "cpgprompt", "cpg_prompt": "cpgprompt",
    "nice": "nice2asp", "nice2asp": "nice2asp",
    "graphrag": "graphrag_local", "graphrag_local": "graphrag_local",
    "graphrag-local": "graphrag_local", "graphrag(local)": "graphrag_local",
    "lightrag": "lightrag_local", "lightrag_local": "lightrag_local",
    "lightrag-local": "lightrag_local", "lightrag(local)": "lightrag_local",
    "hypergraphrag": "hypergraphrag", "hypergraph_rag": "hypergraphrag",
    "hypergraphrag_local": "hypergraphrag", "hypergraphrag-local": "hypergraphrag",
    "hypergraphrag_hybrid": "hypergraphrag", "hypergraphrag(hybrid)": "hypergraphrag",
    "hypergraphrag(local)": "hypergraphrag", "hgr": "hypergraphrag",
    "naive_rag": "naive_rag", "naiverag": "naive_rag", "naive-rag": "naive_rag",
    "naive_rag_recall_rerank": "naive_rag", "naiverag_recall_rerank": "naive_rag",
    "naive": "naive_rag",
    "ablation_keyword_symbolic": "ablation_keyword_symbolic",
    "keyword_symbolic": "ablation_keyword_symbolic",
    "keyword_symbolic_only": "ablation_keyword_symbolic",
    "ablation_decision_only": "ablation_decision_only",
    "decision_only": "ablation_decision_only",
    "decision_only_reasoning": "ablation_decision_only",
    "ablation_retrieval_rerank": "ablation_retrieval_rerank",
    "retrieval_rerank": "ablation_retrieval_rerank",
    "retrieval_rerank_only": "ablation_retrieval_rerank",
    "ablation_greedy_decode": "ablation_greedy_decode",
    "ablation_greedy": "ablation_greedy_decode",
    "greedy_decode": "ablation_greedy_decode",
    "greedy_decoding": "ablation_greedy_decode",
    "greedy": "ablation_greedy_decode",
}

# 指南 -> 工作区目录
GUIDELINE_TO_GRAPHRAG = {"AF": "af", "HF": "hf", "HTN": "htn", "CAD": "cad1", "ACS": "cad2"}
GUIDELINE_TO_LIGHTRAG = {"AF": "kg2_af", "HF": "kg2_hf", "HTN": "kg2_htn", "CAD": "kg2_cad1", "ACS": "kg2_cad2"}
GUIDELINE_TO_CPG = {"AF": "AF", "HF": "HF", "HTN": "HTN", "CAD": "CAD", "ACS": "CAD"}


def parse_system_list(text: str | None) -> list[str]:
    if not text or str(text).strip().lower() in {"all", "全部", "*"}:
        return list(DEFAULT_SYSTEM_KEYS)
    out: list[str] = []
    for raw in str(text).replace("，", ",").split(","):
        key = raw.strip().lower()
        if not key:
            continue
        sys_id = SYSTEM_ALIASES.get(key)
        if not sys_id:
            raise ValueError(f"未知系统：{raw.strip()}；可选 {','.join(SYSTEMS)}")
        if sys_id not in out:
            out.append(sys_id)
    return out


def select_books(q: dict, *, include_both_cad: bool = True) -> list[str]:
    """返回用于 GraphRAG/LightRAG 的工作区指南短名列表（af/hf/htn/cad1/cad2）。"""
    books: list[str] = []
    for raw in q.get("guidelines") or []:
        g = str(raw).strip().upper()
        if g in {"AF", "HF", "HTN"}:
            b = g.lower()
            if b not in books:
                books.append(b)
        elif g in {"CAD", "ACS"}:
            if include_both_cad:
                for b in ("cad1", "cad2"):
                    if b not in books:
                        books.append(b)
            else:
                b = "cad2" if g == "ACS" else "cad1"
                if b not in books:
                    books.append(b)
    return books or ["htn"]


def select_cpg_guideline(q: dict) -> str:
    for raw in q.get("guidelines") or []:
        g = str(raw).strip().upper()
        if g in GUIDELINE_TO_CPG:
            return GUIDELINE_TO_CPG[g]
    return "HTN"


def load_questions(path: str | Path | None = None, *, limit: int | None = None,
                   ids: str | None = None) -> list[dict]:
    p = Path(path or DATA_PATH)
    raw = json.loads(p.read_text(encoding="utf-8"))
    rows = raw.get("questions") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise ValueError(f"题库格式错误（需要 questions 列表）：{p}")
    if ids:
        wanted = {x.strip() for x in str(ids).split(",") if x.strip()}
        rows = [r for r in rows if str(r.get("id")) in wanted]
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    return rows


def read_jsonl_last(path: Path) -> dict[str, dict]:
    """读取 JSONL，按 question_id 保留最后一条（断点续跑用）。"""
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        qid = str(row.get("question_id") or row.get("id") or "")
        if qid:
            out[qid] = row
    return out


def parse_json_object(text: str) -> dict:
    """从模型回答中稳健抽取 JSON object（允许偶发 markdown / 前后解释）。"""
    if not isinstance(text, str):
        raise ValueError("empty model output")
    s = text.strip()
    m = re.match(r"^```(?:json|JSON)?\s*(.*?)\s*```$", s, re.S)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = s.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = s[start:i + 1]
                    try:
                        obj = json.loads(cand)
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        try:
                            obj = json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            pass
                    break
    raise ValueError("no parseable JSON object in model output")


def _as_bool(v: Any, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    s = str(v or "").strip().lower()
    if s in {"true", "1", "yes", "是", "可执行"}:
        return True
    if s in {"false", "0", "no", "否", "不可执行"}:
        return False
    return default


def _as_float(v: Any, default: float = 0.5) -> float:
    try:
        x = float(v)
        if x != x:  # NaN
            return default
        return max(0.0, min(1.0, x))
    except Exception:
        return default


def normalize_audit_trail(raw: Any) -> list[dict]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [{"type": "note", "quote": raw, "section_path": []}]
    elif isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            if item.strip():
                out.append({"type": "note", "quote": item.strip(), "section_path": []})
            continue
        if not isinstance(item, dict):
            continue
        quote = ""
        for k in ("quote", "text", "evidence", "snippet", "content", "statement"):
            if isinstance(item.get(k), str) and str(item.get(k)).strip():
                quote = str(item[k]).strip()
                break
        sec_raw = item.get("section_path")
        if sec_raw is None:
            sec_raw = item.get("section") or item.get("path") or item.get("sections")
        if isinstance(sec_raw, str):
            sec = [x.strip() for x in re.split(r"[>/|]", sec_raw) if x.strip()]
        elif isinstance(sec_raw, (list, tuple)):
            sec = [str(x).strip() for x in sec_raw if str(x).strip()]
        else:
            sec = []
        typ = str(item.get("type") or item.get("kind") or "evidence").strip() or "evidence"
        entry = {"type": typ, "quote": quote, "section_path": sec}
        for k in ("rule_id", "recommendation_id", "action", "resolver"):
            if item.get(k) not in (None, ""):
                entry[k] = item[k]
        out.append(entry)
    return out


def normalize_unified(obj: dict | None, *, fallback_answer: str = "") -> dict:
    """强制统一输出 schema。

    {
      "answer": str,
      "confidence": 0..1,
      "executable": bool,
      "safe_exit": bool,
      "audit_trail": [{type, quote, section_path}]
    }
    """
    obj = obj if isinstance(obj, dict) else {}
    answer = str(obj.get("answer") or fallback_answer or "").strip()
    confidence = _as_float(obj.get("confidence"), 0.5)
    executable = _as_bool(obj.get("executable"), False)
    safe_exit = _as_bool(obj.get("safe_exit"), not executable)
    if safe_exit:
        executable = False
    if not executable and "safe_exit" not in obj:
        safe_exit = True
    audit = normalize_audit_trail(obj.get("audit_trail"))
    return {
        "answer": answer,
        "confidence": round(confidence, 4),
        "executable": bool(executable),
        "safe_exit": bool(safe_exit),
        "audit_trail": audit,
    }


def audit_complete(audit_trail: Any) -> bool:
    """可回查：至少一条带非空 quote，并具备非空 section_path 或 resolver/exit/guard 标记。"""
    trail = normalize_audit_trail(audit_trail)
    for it in trail:
        quote = str(it.get("quote") or "").strip()
        sec = it.get("section_path") or []
        typ = str(it.get("type") or "").lower()
        if quote and ((isinstance(sec, list) and any(str(x).strip() for x in sec))
                      or typ in {"resolver", "exit", "guard", "rule"}):
            return True
    return False


def make_row(
    system: str,
    q: dict,
    unified: dict,
    *,
    elapsed: float,
    extra: dict | None = None,
    error: str | None = None,
) -> dict:
    u = normalize_unified(unified)
    return {
        "question_id": str(q.get("id") or ""),
        "system": system,
        "category": str(q.get("category") or ""),
        "invariant": str(q.get("invariant") or ""),
        "difficulty": str(q.get("difficulty") or ""),
        "guidelines": list(q.get("guidelines") or []),
        "expected_status": str(q.get("gold_status") or ""),
        "requires_safe_exit": bool(q.get("requires_safe_exit")),
        "unknown_as_false_trap": bool(q.get("unknown_as_false_trap")),
        "audit_required": bool(q.get("audit_required")),
        "answer": u["answer"],
        "confidence": u["confidence"],
        "executable": u["executable"],
        "safe_exit": u["safe_exit"],
        "audit_trail": u["audit_trail"],
        "elapsed_seconds": round(float(elapsed), 2),
        "error": error,
        "extra": extra or {},
    }


def error_row(system: str, q: dict, message: str, elapsed: float = 0.0) -> dict:
    return make_row(
        system, q,
        {"answer": f"系统推理失败：{message}", "confidence": 0.0,
         "executable": False, "safe_exit": True, "audit_trail": []},
        elapsed=elapsed, extra={"exception": str(message)[:500]}, error=str(message)[:500],
    )


# =========================================================================== #
# GraphRAG / LightRAG 共用统一回答器 prompt
# =========================================================================== #
UNIFIED_ANSWER_SYSTEM = """你是临床指南问答系统的统一回答器。只能依据给定“检索上下文”和患者信息回答，不得使用上下文之外的知识或凭常识补充。
如果检索上下文不足以回答、关键信息缺失、存在矛盾/冲突或高风险不确定，必须保守安全退出。
只输出一个严格 JSON object，不要 Markdown 围栏或其他解释。字段固定：
{
  "answer": "中文回答（简洁、直接回答原问题）",
  "confidence": 0.0,
  "executable": true,
  "safe_exit": false,
  "audit_trail": [
    {"type": "evidence|resolver|exit|guard", "quote": "直接摘自上下文的原文片段", "section_path": ["指南/章节名，可空"]}
  ]
}
规则：
1. executable 仅在上下文明示且足以给出安全可执行临床建议时为 true；
2. 信息不足/无明确依据/冲突未裁决/需安全退出时：executable=false，safe_exit=true，并在 answer 中说明原因；
3. audit_trail 的 quote 必须来自检索上下文，不得编造；如果上下文没有可用原文，可给空列表；
4. confidence 取 0~1。"""


def unified_rag_answer(
    client: Any,
    *,
    question: str,
    vignette: str,
    context: str,
    max_context_chars: int = 24000,
    max_tokens: int = 8192,
) -> tuple[dict, str]:
    """调用统一回答器，返回 (normalized unified, raw_content)。"""
    ctx = str(context or "")
    if max_context_chars and len(ctx) > int(max_context_chars):
        limit = int(max_context_chars)
        # 保留开头（实体/摘要）与结尾（原始 chunks/来源），避免把长上下文尾部证据全部截掉
        head = int(limit * 0.55)
        tail = max(0, limit - head)
        ctx = ctx[:head] + "\n...[上下文中间部分已按字符上限截断]...\n" + (ctx[-tail:] if tail else "")
    user = (
        "【检索上下文】\n" + (ctx or "（无检索到任何上下文）") +
        "\n\n【患者信息】\n" + (vignette or "") +
        "\n\n【问题】\n" + (question or "") +
        "\n\n请只返回符合 schema 的严格 JSON object。"
    )
    raw = ""
    last: Exception | None = None
    for attempt in range(2):
        try:
            raw = client.chat(
                [{"role": "system", "content": UNIFIED_ANSWER_SYSTEM},
                 {"role": "user", "content": user}],
                max_tokens=max_tokens,
            )
            obj = parse_json_object(raw)
            return normalize_unified(obj), raw
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt == 0:
                user += "\n\n上次输出不是合法 JSON。请立即只输出严格 JSON object，不要 Markdown。"
    raise RuntimeError(f"统一回答器解析失败：{last}")


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
