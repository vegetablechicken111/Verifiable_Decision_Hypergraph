# -*- coding: utf-8 -*-
"""LangChain create_agent 实现：每个超边一个工具调用 Agent。

用法：
    python -m hgx.智能体.Agent --in out/智能体结果_全量_树_merged.json --out out/智能体结果_react.json --limit 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from .中间表示 import Atom
from .工具执行 import _edge_brief, dump_edges, invariant_flags, load_edges


SYSTEM = """你是临床指南超图编译 Agent。输入是一条超边（tail 条件 / head 动作 / risk），
输出不是文本，而是通过工具调用让四个不变量闭合。

【四指标任务定性】
- I1 证据闭包（理解式 / NLU+NLI）：每个 tail、head atom 的 quote 必须能逐字回到原文；
  判定由本地 decision/NLI 完成，LLM 只负责发起核对，不能自判“支持”。
- I2 上下文许可（理解式 / 分类）：跨小节的 atom 必须有 license 证据；同节内则无需许可证。
- I3 冲突消解（理解式 + 符号推理 / NLI）：tail 重叠且 head 冲突的边，必须给出带证据的
  resolver（priority / population_split / temporality / dose_adjust），否则显式 no_resolver。
- I4 安全出口（生成式 + 理解式）：LLM 可提出“该停药/减量/转诊”的候选，但出口证据必须来自
  原文并由检索 + decision 验证；不能生成原文没有的证据句。
  风险阈值：只有 RISK=low 免检；RISK=moderate 与 RISK=high 都必须尝试找安全出口，
  不能以“moderate 不需要出口”为由跳过。

【工具选择策略】
1. 先看 FLAGS：
   - I1=false → retrieve_evidence 和 set_atom_status
   - I2=false → check_scope 和 add_license
   - I3=false → list_conflicts 和 set_resolver
   - I4=false 且 RISK 为 high 或 moderate → find_exit_candidates + add_exit；
     只有 RISK=low 才不需要出口；moderate 不得以“无需出口”跳过检索。
2. 每次只调用一个工具；同一个工具已经调用过且结果没变化，不要重复调用。
3. find_exit_candidates 默认 scope=section；无候选时再调用 scope=guideline，仍无再 all 做全书检索。
4. 工具返回后重新读取 flags；四 flag 全 true，或连续两次工具没有改变任何 flag，调用 finish。
5. 绝不能自己编造 quote；没有证据时接受 not_mentioned / no_resolver / no_exit，不要硬凑。

【few-shot 示例】
例 1（I1 未过）：
  FLAGS {'I1': False, 'I2': True, 'I3': True, 'I4': True}
  → 调用 retrieve_evidence 和 set_atom_status
  → 工具返回 unsupported=2
  → 再次读取 flags 仍 I1=false，但已无可修补 → finish
例 2（I4 中/高风险）：
  FLAGS {'I1': True, 'I2': True, 'I3': True, 'I4': False}, RISK=moderate 或 high
  → 调用 find_exit_candidates(scope="section")
  → 阅读 candidates 后调用 add_exit(action, trigger, quote)
  → 无候选再调用 find_exit_candidates(scope="guideline")，仍无再 scope="all"
  → 找到并写回 → finish；moderate 不能直接跳过
例 3（I3 冲突）：
  FLAGS 中 I3=false
  → 调用 list_conflicts 和 set_resolver
  → 工具返回 candidates=2, added=2
  → finish（裁决与证据由工具写入）

【禁止】
- 禁止输出自然语言解释；每次只发一个工具调用。
- 禁止在证据不足时把 status 改成 supported。
- 禁止跳过 I1/I2/I3/I4 中未闭合且尚未尝试过的项。"""


def _model():
    from .. import 配置

    env = 配置.load_env()
    provider = (env.get("model_provider") or "siliconflow").lower()
    if provider == "remote":
        kw = dict(base_url=env["remote_api_base"], api_key=env["remote_api_key"],
                  model=env["remote_model_name"], temperature=0, timeout=120,
                  max_retries=1)
        #思考强度
        effort = (env.get("remote_reasoning_effort") or "low").lower()
        try:
            return ChatOpenAI(**kw, reasoning_effort=effort)
        except TypeError:
            return ChatOpenAI(**kw, extra_body={"reasoning_effort": effort})
    return ChatOpenAI(
        base_url="https://api.siliconflow.cn/v1",
        api_key=env.get("siliconflow_api_key"),
        model=env.get("siliconflow_judge_llm") or "XingChenAGI/Xing4.1-Preview",
        temperature=0, timeout=300,
        extra_body={"enable_thinking": False, "thinking_budget": 1000},
    )


def _tools(edge, edges):
    from .工具 import (_all_recs, check_quote, check_scope, decide, find_exit,
                     probe_engine, rerank_passages, scan_conflicts, search_evidence)

    store: dict[str, list[dict]] = {"conflicts": [], "exits": [], "conflict_candidates": []}

    def _atom(idx: int):
        return edge.tail[idx] if 0 <= idx < len(edge.tail) else edge.head

    def _quote_ok(quote: str) -> bool:
        q = (quote or "").strip()
        if not q:
            return False
        if check_quote(q, edge.source_text)["found"]:
            return True
        return any(q in (r.get("text") or "") for r in _all_recs())

    @tool
    def retrieve_evidence(atom_index: int = -1, scope: str = "section") -> str:
        """I1 证据检索（只读，不改状态）。返回 Top-K 证据段 + Decision 的粗判参考。

        使用场景：I1=false，或需要为某个 tail/head atom 找原文依据时。
        参数：
          atom_index：edge.tail 的下标（-1 表示 head）；
          scope="local" 只查同节，"section" 查同章，"guideline" 查全书。
        Decision 只是 9B 粗判；你要阅读返回的 passages 后，再调用 set_atom_status 写最终判定。
        """
        atom = _atom(atom_index)
        query = f"{atom.var} {atom.op} {atom.value} {atom.quote}"[:500]
        hits = search_evidence(query, scope=scope, path=edge.section_path(), k=20)
        passages = hits.get("passages") or []
        coarse = {"label": "unclear", "confidence": 0.0}
        if passages:
            context = "\n".join(f"- {p[:400]}" for p in passages[:12])
            coarse = decide("Does the passages support this atom?",
                            {"supported": "verbatim support", "contradicted": "opposite",
                             "not_mentioned": "not in text"},
                            context, instructions="只看给定原文。")
        store.setdefault("evidence", []).append(
            {"atom_index": atom_index, "passages": passages[:12], "coarse": coarse})
        return json.dumps({"atom": f"[{atom_index}] {atom.var}", "passages": passages[:12],
                           "coarse": coarse}, ensure_ascii=False)

    @tool
    def set_atom_status(atom_index: int, status: str, quote: str) -> str:
        """I1 写回（带引文闸门）：把指定 atom 标为 supported / not_mentioned。

        仅当 status="supported" 时必须 quote 逐字出现在原文；quote 不存在会被拒绝。
        LLM 最终判断来自 retrieve_evidence 的 passages + 自己的理解，Decision 仅参考。
        """
        atom = _atom(atom_index)
        if status not in {"supported", "not_mentioned", "contradicted"}:
            return json.dumps({"ok": False, "error": "invalid status"})
        if status == "supported":
            if not _quote_ok(quote):
                return json.dumps({"ok": False, "error": "quote not found in source"})
            atom.quote = quote.strip()
        atom.status = status
        return json.dumps({"ok": True, "atom": f"[{atom_index}] {atom.var}",
                           "status": status}, ensure_ascii=False)

    @tool
    def check_scope() -> str:
        """I2 上下文许可检查（只读）。返回 {"cross": bool, "atoms": [...]}。"""
        return json.dumps(check_scope(edge), ensure_ascii=False)

    @tool
    def add_license(quote: str) -> str:
        """I2 写回：确认跨节被原文允许时，添加带 quote 的 license atom。"""
        if not check_scope(edge).get("cross"):
            return json.dumps({"ok": False, "error": "no cross-section read"})
        if not _quote_ok(quote):
            return json.dumps({"ok": False, "error": "license quote not in source"})
        edge.tail.append(Atom(var="license", role="license", op="eq", value=True,
                              quote=quote.strip(), section_path=edge.section_path(),
                              status="supported"))
        return json.dumps({"ok": True})

    @tool
    def list_conflicts() -> str:
        """I3 冲突候选（只读）：返回 tail 重叠边、两条原文、Decision 粗判参考。"""
        res = scan_conflicts(edge, edges)
        edge.conflict_checked = True
        out = []
        for cand in res.get("candidates") or []:
            other = next((e for e in edges if e.edge_id == cand["edge_id"]), None)
            if other is None:
                continue
            probe = probe_engine(edge, other)
            coarse = {"label": "no_resolver", "confidence": 0.0}
            if probe.get("both_fire"):
                coarse = decide(
                    "How should the conflict be resolved?",
                    {"priority_a": "A more specific", "priority_b": "B more specific",
                     "population_split": "different populations",
                     "temporality": "time resolves", "no_resolver": "cannot resolve"},
                    f"A: {edge.source_text[:800]}\nB: {other.source_text[:800]}",
                    instructions="只依据两段原文。")
            item = {"edge_id": other.edge_id, "both_fire": probe.get("both_fire"),
                    "a_text": edge.source_text[:800], "b_text": other.source_text[:800],
                    "coarse": coarse}
            store["conflict_candidates"].append(item)
            out.append(item)
        return json.dumps({"candidates": out}, ensure_ascii=False)

    @tool
    def set_resolver(other_edge_id: str, resolver: str, quote: str) -> str:
        """I3 写回：为指定冲突边设置 resolver；quote 必须逐字出现在任一原文中。"""
        allowed = {"priority_a", "priority_b", "population_split", "temporality",
                   "dose_adjust", "no_resolver"}
        if resolver not in allowed:
            return json.dumps({"ok": False, "error": "invalid resolver"})
        if not _quote_ok(quote):
            return json.dumps({"ok": False, "error": "resolver evidence not in source"})
        edge.conflicts.append({"edge_id": other_edge_id, "resolver": resolver,
                               "resolver_evidence": quote.strip()})
        return json.dumps({"ok": True, "resolver": resolver})

    @tool
    def find_exit_candidates(scope: str = "section") -> str:
        """I4 出口候选（只读）：返回 Top-K 候选句 + Decision 粗判参考，不写状态。

        使用场景：RISK=moderate 或 RISK=high 且 I4=false 时必须调用；只有 RISK=low 可跳过。
        参数 scope：section=同章，guideline=同指南，all=全书；section 无候选时升级。
        返回 candidates（sentence/score/coarse）；选中候选后再调用 add_exit 写回。
        """
        query = (f"{edge.head.var} hold reduce stop refer admit reassess "
                 f"{edge.head.quote[:200]}")
        hits = search_evidence(query, scope=scope, path=edge.section_path(), k=20)
        passages = hits.get("passages") or []
        ranked = rerank_passages(query, passages, top_n=8).get("ranked") or []
        out = []
        for r in ranked[:8]:
            try:
                sent = passages[int(r["index"])]
            except Exception:  # noqa: BLE001
                continue
            coarse = decide(
                "Does this sentence state an executable exit (hold/reduce/stop/refer/admit/reassess)?",
                {"explicit_exit": "executable exit", "monitoring_only": "monitor only",
                 "unclear": "not exit"}, sent,
                instructions="只按字面判断。")
            out.append({"sentence": sent, "score": r.get("score"), "coarse": coarse})
        store["exits"] = out
        return json.dumps({"candidates": out[:8]}, ensure_ascii=False)

    @tool
    def add_exit(action: str, trigger: str, quote: str) -> str:
        """I4 写回：添加可执行出口；action 必须是受控动作，quote 必须逐字存在原文。

        使用场景：find_exit_candidates 返回候选后，由 LLM 判断并写入。
        适用风险：moderate 与 high 都必须尝试写出口；只有 low 可以没有出口。
        action 仅限 hold/reduce/stop/refer/admit/reassess。
        """
        allowed = {"hold", "reduce", "stop", "refer", "admit", "reassess"}
        if action not in allowed:
            return json.dumps({"ok": False, "error": "action not executable"})
        if not _quote_ok(quote):
            return json.dumps({"ok": False, "error": "exit evidence not found"})
        src = next((r for r in _all_recs() if quote.strip() in (r.get("text") or "")), {})
        edge.exit_actions.append(Atom(
            var=action, role="action", value={"trigger": trigger, "source_rec": src.get("id") or "",
                                              "source_text": src.get("text") or ""},
            quote=quote.strip(),
            section_path=[src.get("guideline") or "", src.get("section") or ""],
            status="supported"))
        return json.dumps({"ok": True, "action": action})

    @tool
    def finish() -> str:
        """四 flag 全过，或剩余未闭合项都已尝试过且无新证据时调用，结束当前边。"""
        return "finished"

    return [retrieve_evidence, set_atom_status, check_scope, add_license,
            list_conflicts, set_resolver, find_exit_candidates, add_exit, finish]


def run_agent(edges, *, limit: int | None = None, max_steps: int = 8, workers: int = 4):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    model = _model()
    trace = []
    todo = edges[:limit] if limit and limit > 0 else edges
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(todo), desc="Agent", unit="条", ncols=88)
    except Exception:  # noqa: BLE001
        bar = None

    def one(edge):
        tools = _tools(edge, edges)
        agent = create_agent(model, tools, system_prompt=SYSTEM)
        item = {"edge": edge.edge_id, "tool_calls": []}
        try:
            res = agent.invoke(
                {"messages": [{"role": "user", "content": _edge_brief(edge) + "\n请开始处理。"}]},
                config={"recursion_limit": max(4, max_steps * 2 + 2)},
            )
            for m in res.get("messages") or []:
                for tc in (getattr(m, "tool_calls", None) or []):
                    item["tool_calls"].append({"name": tc.get("name"), "args": tc.get("args")})
        except Exception as exc:  # noqa: BLE001
            item["error"] = str(exc)[:200]
        flags = invariant_flags(edge)
        edge.status = "verified" if all(flags.values()) else "unverified"
        return item

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(one, e) for e in todo]
        for fut in as_completed(futs):
            trace.append(fut.result())
            if bar is not None:
                bar.update(1)
    if bar is not None:
        bar.close()
    order = {e.edge_id: i for i, e in enumerate(todo)}
    trace.sort(key=lambda t: order.get(t.get("edge"), 0))
    return todo, trace


def _preflight() -> bool:
    """调用模型前先做 10 秒可达性检查，避免 progress 0/N 干等。"""
    from .. import 配置

    env = 配置.load_env()
    provider = (env.get("model_provider") or "siliconflow").lower()
    if provider != "remote":
        return True
    import requests

    base = (env.get("remote_api_base") or "").rstrip("/")
    try:
        r = requests.get(base + "/models",
                         headers={"Authorization": "Bearer " + (env.get("remote_api_key") or "")},
                         timeout=10)
        if r.status_code >= 400:
            print(f"远程端点不可达: HTTP {r.status_code} ({base})。"
                  f"请重启远程 Unsloth / cloudflare 隧道并更新 .env 的 remote_api_base，"
                  f"或把 model_provider 改为 siliconflow。")
            return False
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"远程端点连接失败: {exc} ({base})。"
              f"请检查远程主机/隧道，或把 model_provider 改为 siliconflow。")
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hgx.智能体.Agent")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = 全量")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    if not _preflight():
        return 2
    edges = load_edges(args.src)
    # 自动识别章节树局部/全局边，自动并入推荐级 base 边，不再需要手动合并命令
    if edges and any(str(e.source_id or "").startswith(("L-", "G-")) for e in edges):
        from .合并基边 import merge_with_base

        edges = merge_with_base(edges)
    done, trace = run_agent(edges, limit=args.limit or None, max_steps=args.max_steps,
                            workers=args.workers)
    payload = dump_edges(done)
    payload["trace"] = trace
    Path(args.dst).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"Agent 完成 {len(done)} 条 -> {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
