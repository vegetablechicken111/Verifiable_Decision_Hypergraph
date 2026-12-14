# -*- coding: utf-8 -*-
"""第七阶段：把构建结果、不变量检查和示例推理汇总成 Markdown 报告。

报告写入 ``out/report.md``，内容包括：规模与覆盖率、图结构、四条不变量、
冲突分析、演示患者上的推理结果、撤回实验、Neo4j 手工导入命令和已知边界。

命令行用法：

    python main.py export   # 生成导入文件、HTML 的同时生成报告
    python main.py all      # 完整跑完流水线后生成报告

本报告里的 Neo4j 部分只是**告诉用户怎么手工导入**，不会真的连接数据库。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import config, engine
from .schema import Hyperedge

DEMO_PATIENT = {
    "age": 78,
    "sex": "male",
    "af_present": True,
    "hf_present": True,
    "lvef": 35,
    "hypertension": True,
    "sbp": 152,
    "dbp": 88,
    "diabetes": True,
    "ckd": True,
    "egfr": 28,
    "cha2ds2_vasc": 4,
    "has_bled": 3,
    "bleeding_risk": "high",
    "acs_present": False,
    "ccd_present": True,
    "pci_status": "prior",
    "potassium": 4.2,
    "creatinine": 1.8,
    "heart_rate": 96,
}


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def run_demo(edges: list[Hyperedge], patient: dict | None = None) -> engine.RunResult:
    return engine.solve(edges, patient or DEMO_PATIENT, max_iter=60)


def build_report(graph_data: dict, invariants: dict, out: Path | None = None) -> Path:
    edges = [Hyperedge.from_dict(d) for d in graph_data["hyperedges"]]
    meta = graph_data["meta"]
    i1 = invariants["I1_evidence_closure"]
    i2 = invariants["I2_context_legality"]
    i3 = invariants["I3_conflict_resolvability"]
    i4 = invariants["I4_safe_exit"]
    cf = invariants["counterfactual_necessity"]
    cov = invariants["coverage"]
    scc = invariants["scc"]
    demo = run_demo(edges)

    lines: list[str] = []
    add = lines.append

    add("# 可验证决策超图（VDH）构建报告\n")
    add(
        f"图 id `{meta['graph_id']}`  ·  {meta['total']} 条超边  ·  "
        f"{meta['variables']} 个变量  ·  {meta['dependency_arcs']} 条规则依赖  ·  "
        f"巨 SCC {scc['giant_size']} 条（{_pct(scc['giant_share'])}）\n"
    )

    # ------------------------------ 1. 图的规模与推荐覆盖率 ------------------------------
    add("## 1. 规模与覆盖\n")
    add(
        _table(
            [
                ["指南推荐条目", cov["recommendations"]],
                ["被至少一条超边覆盖", f"{cov['covered']}（{_pct(cov['coverage_rate'])}）"],
                ["真正抽取覆盖", f"{cov.get('extracted_covered', 0)}（{_pct(cov.get('extraction_coverage_rate', 0))}）"],
                ["fallback 兜底", f"{cov.get('fallback_covered', 0)}（{_pct(cov.get('fallback_rate', 0))}）"],
                ["抽取超边", meta["extracted"]],
                ["fallback 超边", meta.get("fallback", 0)],
                ["接口层超边（人工，带出处）", meta["interface"]],
                ["自动补全安全出口", meta.get("safe_exits_generated", 0)],
                ["去重后总数", meta["total"]],
                ["变量", meta["variables"]],
                ["前件原子总数", invariants["size"]["tail_atoms"]],
                ["平均前件长度", invariants["size"]["mean_tail"]],
            ],
            ["指标", "数值"],
        )
    )
    add("")
    add(_table(
        [[g, v.get("extracted", v["covered"]), v.get("fallback", 0), v["total"], _pct(v["rate"])]
         for g, v in cov["by_guideline"].items()],
        ["指南", "抽取覆盖", "fallback", "条目", "总覆盖率"],
    ))
    add("")

    # ------------------------------ 2. 图结构与强连通分量 ------------------------------
    add("## 2. 结构\n")
    add("### 2.1 前件长度分布\n")
    hist = meta["tail_length_histogram"]
    add(_table([[k, v] for k, v in hist.items()], ["前件数 k", "超边数"]))
    add("")
    add("### 2.2 被读取最多的变量（超图的“共享状态”）\n")
    tail_count = Counter()
    for e in edges:
        for a in e.tail:
            tail_count[a.var] += 1
    add(_table([[v, c] for v, c in tail_count.most_common(15)], ["变量", "被读取次数"]))
    add("")
    add("### 2.3 强连通分量\n")
    add(
        _table(
            [
                ["节点（规则）", scc["nodes"]],
                ["依赖弧", scc["arcs"]],
                ["SCC 总数", scc["components"]],
                ["非平凡 SCC（>1）", scc["non_trivial"]],
                ["落在环里的规则", scc["in_cycle"]],
                ["最大 SCC", scc["giant_size"]],
                ["最大 SCC 占比", _pct(scc["giant_share"])],
                ["最大 SCC 内无否定", scc["negation_free_in_giant"]],
                ["最大的几个 SCC", scc["largest_components"]],
            ],
            ["指标", "数值"],
        )
    )
    add("")
    if not scc["negation_free_in_giant"]:
        add("> **注意**：最大 SCC 内含有否定前件，因此不能无条件声称最小不动点良定义。"
            "递归部分的语义需要按分块 / 分层处理，或在论文中如实说明这一边界。\n")
    vscc = invariants.get("variable_scc", {})
    if vscc:
        add("### 2.3b 变量层语义递归\n")
        add(
            _table(
                [
                    ["变量节点", vscc.get("variables")],
                    ["语义弧（读 u → 写 v）", vscc.get("arcs")],
                    ["非平凡 SCC", vscc.get("non_trivial")],
                    ["落在环里的变量", vscc.get("in_cycle")],
                    ["最大 SCC", vscc.get("giant_size")],
                    ["最大 SCC 占比", _pct(vscc.get("giant_share", 0))],
                ],
                ["指标", "数值"],
            )
        )
        add("")
    add("### 2.4 指南间的变量流（跨指南耦合）\n")
    flow = meta.get("guideline_flow", {})
    add(_table([[k, ", ".join(v[:8])] for k, v in flow.items()], ["方向", "共享变量（前 8 个）"]))
    add("")

    # ------------------------------ 2.5 知识融合与全局校验 ------------------------------
    ctx = meta.get("contextualize") or {}
    fus = meta.get("fusion") or {}
    val = meta.get("validation") or {}
    if ctx or fus or val:
        add("### 2.5 知识融合与全局一致性校验\n")
        add(
            "这一节对应“局部抽取 → 全局上下文补全 → 跨块融合 → 全局校验”的后三步。"
            "链接描述的是“规则到规则”的关系，和超边的“变量到变量”分开统计。\n"
        )
        rows = []
        if ctx:
            rows += [
                ["章节（全局上下文分组）", ctx.get("sections", 0)],
                ["进入章节的规则", ctx.get("rules", 0)],
                ["最大章节规则数", ctx.get("largest_section", 0)],
            ]
        if fus:
            rows += [
                ["规则间链接（去重后）", fus.get("total_links", 0)],
                ["  确定性链接（图结构推导，不调模型）", fus.get("deterministic_links", 0)],
                ["  模型链接（章节级抽取，带引文）", fus.get("llm_links", 0)],
                ["实体对齐：可疑变量对", (fus.get("entity_alignment") or {}).get("suspicious_count", 0)],
            ]
        if val:
            rows += [
                ["校验：合法链接 / 总数", f"{val.get('links_valid', 0)} / {val.get('links_checked', 0)}"],
                ["校验：丢弃链接", val.get("links_rejected", 0)],
                ["校验：链接图环数", val.get("cycle_count", 0)],
                ["校验：含否定的环（最小不动点风险）", val.get("negation_cycle_count", 0)],
                ["校验：互相矛盾的关系对", val.get("contradictory_count", 0)],
                ["总体是否通过", "通过" if val.get("pass") else "未通过"],
            ]
        add(_table(rows, ["指标", "数值"]))
        add("")
        if fus.get("by_rel"):
            add(_table([[k, v] for k, v in fus["by_rel"].items()], ["关系类型", "条数"]))
            add("")
        add(
            "> 说明：确定性链接来自“A 的结论变量出现在 B 的前件里”这一图结构，"
            "零模型成本；模型链接必须同时通过三道闸门（两端规则存在、关系类型合法、"
            "引文能在原文定位），过不了就丢弃并计入“丢弃链接”。\n"
        )

    # ------------------------------ 3. 四条不变量与反事实审计 ------------------------------
    add("## 3. 四条不变量（确定性检查，无 LLM 参与）\n")
    add(
        _table(
            [
                ["I1 证据闭包", f"{i1['rules_closed']}/{i1['rules']}", _pct(i1["closure_rate"]),
                 f"槽位锚定 {_pct(i1['slot_rate'])}；偏移校验 {i1['offsets_verified']}/{i1['offsets_checked']}"],
                ["I2 上下文合法性", f"{i2.get('audited_reads', i2['cross_domain_reads']) - i2['violations']}/"
                 f"{i2.get('audited_reads', i2['cross_domain_reads'])}",
                 _pct(i2["legality_rate"]),
                 f"总跨域读取 {i2.get('total_cross_domain_reads', i2['cross_domain_reads'])}，"
                 f"患者事实豁免 {i2.get('patient_fact_exempt', 0)}，"
                 f"接口桥接 {i2.get('interface_bridged', 0)}"],
                ["I3 冲突可消解", f"{i3['resolved']}/{i3['candidate_pairs']}", _pct(i3["resolvability_rate"]),
                 f"head 索引把 {i3['naive_pairs']:,} 对剪到 {i3['candidate_pairs']} 对（{i3['pruning_factor']}×）"],
                ["I4 安全退出", f"{i4['covered']}/{i4['high_risk_rules']}", _pct(i4["coverage_rate"]),
                 f"原始抽取覆盖 {i4.get('extracted_covered', 0)}/{i4['high_risk_rules']}"
                 f"（{_pct(i4.get('extracted_coverage_rate', 0))}）；"
                 f"自动补 {i4.get('generated_exits', 0)} 条出口"],
                ["反事实必要性", f"{cf['necessary']}/{cf['atoms_checked']}", _pct(cf["necessity_rate"]),
                 "遮掉一个前件变量后重算，结论是否仍成立"],
            ],
            ["不变量", "通过", "比例", "口径"],
        )
    )
    add("")
    add(f"接口层超边 {i1['interface_rules']} 条，带出处 {i1['interface_cited']} 条"
        f"（{_pct(i1['interface_citation_rate'])}）。\n")

    # 语义层（可选）：字符命中 ≠ 语义支持
    i1b = invariants.get("I1b_semantic_support")
    if i1b:
        add("### 3.1 语义支持（I1b，冻结 NLI 模型）\n")
        st = i1b.get("atom_status", {})
        bs = i1b.get("atom_basis", {})
        add(_table(
            [["I1b 语义支持", f"{i1b['rules_closed']}/{i1b['rules']}", _pct(i1b["closure_rate"]),
              "规则内每个原子都需通过（pass / pass_paraphrase）"],
             ["原子状态", f"pass {st.get('pass',0)} / review {st.get('review',0)} / reject {st.get('reject',0)}",
              "", f"共 {i1b.get('atoms_scored',0)} 个原子"],
             ["判断依据", f"semantic {bs.get('semantic',0)} / lexical {bs.get('lexical',0)}",
              "", "lexical 只判引文是否在原文里，不计入语义支持"]],
            ["指标", "数值", "比例", "口径"]))
        add(f"> 对比：字符级证据闭包 **{_pct(i1['closure_rate'])}**，语义支持 **{_pct(i1b['closure_rate'])}**。\n"
            f"> 模型 {i1b.get('nli_model')}，阈值 {i1b.get('thresholds')}。\n")
        if i1b.get("rejected_rules"):
            add("**语义 reject 规则样例**\n")
            for v in i1b["rejected_rules"][:6]:
                add(f"- {v['rule']}: {', '.join(v['rejected'])}")
            add("")
    i5 = invariants.get("I5_semantic_necessity")
    if i5:
        add("### 3.3 语义必要性（I5：遮原文片段）\n")
        add(_table(
            [["I5 必要原子", f"{i5['necessary']}/{i5['atoms_checked']}", _pct(i5["necessity_rate"]),
              f"遮掉原文 span 后蕴含下降 ≥ {i5['delta_threshold']}"]],
            ["指标", "数值", "比例", "口径"]))
        add(f"> 与 I1b 的区别：I1b 问\"原文是否支持这个原子\"，I5 问\"删掉这段原文依据后还成立吗\"。\n")
        add("")
    i3b = invariants.get("I3b_conflict_decision")
    if i3b:
        add("### 3.2 冲突口径对比（I3b：决策对象）\n")
        add(_table(
            [["I3b 真冲突", f"{i3b['conflicts']}", f"{i3b['conflict_rate']:.4%}",
              f"候选对 {i3b['pairs']}，要求人群交集 ≥ {i3b['min_population_overlap']}"],
             ["判定分布", ", ".join(f"{k} {v}" for k, v in list(i3b["by_reason"].items())[:4]), "",
              "same_polarity 占绝大多数说明结构检测是召回导向"]],
            ["指标", "数值", "比例", "口径"]))
        add("")
    if i2.get("sample_warning"):
        add("> **I2 样本警告**：真正进入合法性审计的跨域派生读取不足 10 条，"
            "100% 不能当作强证据，只能说明当前图中未发现违规。\n")

    if i1["violations"]:
        add("**I1 未闭合样例**\n")
        for v in i1["violations"][:8]:
            add(f"- `{v['rule']}`: " + "; ".join(f"{b['var']}({b['reason']})" for b in v["bad"]))
        add("")

    if i2["examples"]:
        add("**I2 违规样例**\n")
        for v in i2["examples"][:8]:
            add(f"- `{v['rule']}`（{v['guideline']}）读取 `{v['var']}`（属 {v['var_domain']}），无桥接许可")
        add("")

    # ------------------------------ 4. 规则冲突统计 ------------------------------
    add("## 4. 冲突\n")
    add(f"候选冲突对 {i3['candidate_pairs']}，可消解 {i3['resolved']}，冲突变量 {i3['groups']} 个。\n")
    rows = []
    for var, slot in list(i3["by_variable"].items())[:10]:
        rows.append([var, slot["conflicts"], slot["resolved"]])
    add(_table(rows, ["结论变量", "冲突对", "可消解"]))
    add("")

    # ------------------------------ 5. 示例患者上的推理与撤回 ------------------------------
    add("## 5. 执行示例\n")
    add("输入患者状态：\n")
    add("```json")
    add(json.dumps(DEMO_PATIENT, ensure_ascii=False, indent=2))
    add("```\n")
    derived = sorted(demo.derivations.values(), key=lambda d: (-d.depth, d.var))
    add(f"触发 {len(demo.fired)} 条超边，推出 {len(derived)} 个结论，"
        f"冲突 {len(demo.conflicts)} 个，因缺值被阻塞 {len(demo.blocked)} 条。\n")
    rows = []
    for d in derived[:25]:
        rows.append([d.var, str(d.value), d.rule, d.guideline, d.depth, len(d.support)])
    add(_table(rows, ["结论", "取值", "规则", "指南", "深度", "支撑规则数"]))
    add("")

    if demo.conflicts:
        add("**冲突**\n")
        for c in demo.conflicts[:8]:
            add(f"- `{c['var']}`: {c['old']} → {c['new']}，{c['resolved_by']}")
        add("")

    if demo.blocked:
        add("**因缺值被阻塞（why-not 的一部分）**\n")
        for b in demo.blocked[:8]:
            vars_ = ", ".join(d["var"] for d in b["detail"][:3])
            add(f"- `{b['rule']}` → `{b['head_var']}` 需要未知变量：{vars_}")
        add("")

    add("**撤回实验（去掉 `af_present`）**\n")
    ret = engine.retract(edges, DEMO_PATIENT, "af_present", max_iter=60)
    add(
        f"- 撤回前推出 {ret['before']} 个结论，撤回后 {ret['after']} 个\n"
        f"- 受影响规则 {len(ret['affected_rules'])} 条，局部性={ret['local']}\n"
        f"- 直接使用该事实的规则 {len(ret['rules_using_fact'])} 条\n"
    )
    for c in ret["changed"][:8]:
        add(f"  - `{c['var']}` {c['change']}（原 {c.get('was')}）")
    add("")

    # ------------------------------ 6. Neo4j 导入命令 ------------------------------
    add("## 6. Neo4j 导入\n")
    add("项目支持两种导入方式。推荐直接用驱动自动上传：\n")
    add("```powershell")
    add("$env:NEO4J_PASSWORD='<password>'")
    add("python main.py upload --dry-run")
    add("python main.py upload")
    add("# 或者：python main.py export --upload")
    add("```\n")
    add("如果坚持手工导入，则：\n")
    add("```powershell")
    add("Copy-Item out\\neo4j\\*.csv  \"$env:NEO4J_HOME\\import\\\"")
    add("cypher-shell -u neo4j -p <password> -f out\\neo4j\\import.cypher")
    add("```\n")
    add("浏览器里先看整体：\n")
    add("```cypher")
    add("MATCH p=(h:Hyperedge)-[:TAIL|HEAD]->(v:Variable) RETURN p LIMIT 300;")
    add("```\n")

    # ------------------------------ 7. 已知边界与局限 ------------------------------
    add("## 7. 边界（必须诚实标注）\n")
    add("1. **接口层是人工的。** 跨指南的桥接超边来自指南正文的交叉引用，"
        f"共 {meta['interface']} 条，`origin=interface`、带 `citation`，与抽取规则分开统计。"
        "它们不是从文本里抽出来的。\n")
    add("2. **抽取有噪声。** 本地模型按推荐条目逐条编译，变量命名经注册表归一，"
        "但语义错误仍需人工复核；I1 只保证“引文真的在原文里”，不保证“引文支持该规则”。\n")
    add("3. **“可验证”是分层的。** 结构不变量（闭包、安全退出、SCC）是确定性检查；"
        "语义支持仍是审计（audited），不是证明（verified）。\n")
    add("4. **fallback 和自动安全出口不是抽取知识。** fallback 只表示“模型未返回、转人工复核”，"
        "自动安全出口是结构性兜底。报告同时给出原始抽取覆盖率，不能把它们算成模型得分。\n")
    add("5. **I1 的 100% 包含保守引文修复。** 修复只把引文替换成原文真实子串，"
        "不判断语义支持；仍有少量规则需要人工复核。\n")
    add("6. **I2 样本很小。** 当前真正进入跨域派生读取审计的只有个位数条目，"
        "100% 只能说明未发现违规，不能作为强统计证据。\n")
    add("7. **没有临床验证。** 本报告只说明表示与推理管线可用，不构成任何临床有效性声明。\n")

    path = out or config.REPORT_MD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
