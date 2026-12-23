# -*- coding: utf-8 -*-
"""核心逻辑的最小回归测试。

运行方式：

    python -m unittest discover -s tests
    python -m pytest

这些测试都在内存里进行：变量归一、三值逻辑推理、Tarjan 算法、引文偏移定位、
Markdown 解析等。即使测试名字里有“超图提取”，它测的也只是抽取后的引文定位，
**不会调用大模型，不会写文件，更不会连接或写入 Neo4j**。

因此，早上只跑这个单元测试不会在 Neo4j 里留下任何节点或关系。
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgx import (  # noqa: E402
    配置 as config, 文本单元, 上下文, 深度抽取, 推理引擎 as engine, 表格抽取 as extract, 兜底,
    依赖图 as graph, 大模型 as llm, Neo4j导入 as neo4j_upload, 指南解析, 患者 as patient, 引文对齐, 变量表 as registry,
    校验 as validate, 不变量 as verify,
)
from hgx import 超图库导入 as hgdb_mod  # noqa: E402
from hgx import 本地模型 as nlp_models  # noqa: E402
from hgx.模式定义 import Atom, Guard, Hyperedge, RuleLink  # noqa: E402


def edge(rid, tail, head, text="", risk="moderate", kind="treatment", priority=1):
    return Hyperedge(
        id=rid, recommendation_id=rid, guideline="AF", section="test", cor="1", loe="A",
        tail=tail, head=head, guard=Guard(priority=priority), kind=kind, risk_level=risk,
        text=text,
    )


class TestRegistry(unittest.TestCase):
    def test_aliases(self):
        cases = {
            "af": "af_present", "atrial_fibrillation": "af_present",
            "heart_failure": "hf_present", "LVEF": "lvef",
            "anticoagulation_with_doac": "oac_recommended",
            "Prior Stroke": "stroke_history",
        }
        for raw, expected in cases.items():
            got, matched = registry.normalize_var(raw)
            self.assertEqual(got, expected, (raw, got))
            self.assertTrue(matched, raw)

    def test_values(self):
        self.assertIs(registry.normalize_value("true"), True)
        self.assertIs(registry.normalize_value("no"), False)
        self.assertEqual(registry.normalize_value("40"), 40)


class TestEngine(unittest.TestCase):
    def test_unknown_does_not_fire(self):
        e = edge("E1", [Atom("af_present", "eq", True), Atom("egfr", "lte", 30)],
                 Atom("reduced_dose", "eq", True))
        r = engine.solve([e], {"af_present": True})
        self.assertNotIn("reduced_dose", r.state)
        self.assertTrue(any(b["reason"] == "unknown_condition" for b in r.blocked))

    def test_negation(self):
        e = edge("E1", [Atom("bleeding_history", "eq", True, negated=True)],
                 Atom("oac_recommended", "eq", True))
        self.assertTrue(engine.solve([e], {"bleeding_history": False}).derivations)
        self.assertFalse(engine.solve([e], {"bleeding_history": True}).derivations)

    def test_priority_conflict(self):
        a = edge("A", [Atom("af_present", "eq", True)], Atom("oac", "eq", True), priority=1)
        b = edge("B", [Atom("af_present", "eq", True)], Atom("oac", "eq", False), priority=5)
        r = engine.solve([a, b], {"af_present": True})
        self.assertEqual(r.state["oac"], False)
        self.assertTrue(any(c["resolved_by"].startswith("priority") for c in r.conflicts))

    def test_provenance_and_retraction(self):
        e1 = edge("E1", [Atom("af_present", "eq", True)], Atom("stroke_risk", "eq", "high"))
        e2 = edge("E2", [Atom("stroke_risk", "eq", "high")], Atom("oac", "eq", True))
        r = engine.solve([e1, e2], {"af_present": True})
        d = r.explain("oac")
        self.assertTrue(d["derived"])
        self.assertIn("E1", d["support"])
        ret = engine.retract([e1, e2], {"af_present": True}, "af_present")
        self.assertEqual(ret["after"], 0)
        self.assertIn("E1", ret["rules_using_fact"])


class TestGraph(unittest.TestCase):
    def test_tarjan_finds_cycle(self):
        nodes = ["a", "b", "c", "d"]
        adj = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        comps = graph.tarjan_scc(nodes, adj)
        self.assertTrue(any(set(c) == {"a", "b", "c"} for c in comps))
        self.assertTrue(any(c == ["d"] for c in comps))

    def test_dependency_is_variable_mediated(self):
        a = edge("A", [Atom("x", "eq", True)], Atom("y", "eq", True))
        b = edge("B", [Atom("y", "eq", True)], Atom("z", "eq", True))
        adj, via = graph.build_dependency([a, b])
        self.assertEqual(adj["A"], ["B"])
        self.assertEqual(via[("A", "B")], {"y"})


class TestVerify(unittest.TestCase):
    def test_evidence_offset(self):
        """验证抽取后的引文定位：引文要能在原文偏移处原样找回来。"""
        # 这是手工构造的文本和超边，不涉及任何真实推荐条目或大模型调用。
        text = "In patients with AF, anticoagulation is recommended."
        q = "patients with AF"
        start, end = __import__("hgx.表格抽取", fromlist=["locate_quote"]).locate_quote(q, text)
        # 第一重断言：定位出的下标区间确实对应引文。
        self.assertEqual(text[start:end], q)
        e = edge("E1", [Atom("af_present", "eq", True, quote=q,
                             quote_start=start, quote_end=end)],
                 Atom("oac", "eq", True, quote="anticoagulation is recommended"), text=text)
        # 第二重断言：I1 证据闭包检查通过，且偏移校验比例为 100%。
        r = verify.check_evidence([e])
        self.assertEqual(r["closure_rate"], 1.0)
        self.assertEqual(r["offset_rate"], 1.0)


class TestParse(unittest.TestCase):
    def test_all_guidelines_parsed(self):
        recs = 指南解析.parse_all()
        self.assertGreater(len(recs), 600)
        self.assertEqual(len({r.guideline for r in recs}), 4)


class TestValueNormalization(unittest.TestCase):
    def test_uncertain_is_not_a_conflict(self):
        self.assertFalse(registry.values_conflict("oac_recommended", True, "uncertain"))
        self.assertFalse(registry.values_conflict("oac_recommended", "uncertain", True))

    def test_bp_target_components(self):
        self.assertFalse(registry.values_conflict("bp_target", "<130/80", "<130 mm Hg"))
        self.assertTrue(registry.values_conflict("bp_target", "<130 mm Hg", "<140 mm Hg"))

    def test_normalize_edge_values_keeps_raw(self):
        e = edge("E1", [Atom("x", "eq", "uncertain")], Atom("y", "eq", "uncertain"))
        stats = registry.normalize_edge_values([e])
        self.assertEqual(stats["atoms_changed"], 2)
        self.assertIsNone(e.head.value)
        self.assertEqual(e.head.meta["raw_value"], "uncertain")


class TestQuoteRepair(unittest.TestCase):
    def test_repairs_rewritten_quote(self):
        text = "In patients with AF and ICH, anticoagulation may be delayed."
        e = edge(
            "E1",
            [Atom("ich_present", "eq", True, quote="with ICH")],
            Atom("oac_recommended", "eq", True, quote="anticoagulation may be delayed"),
            text=text,
        )
        stats = 引文对齐.repair_edge_quotes([e])
        self.assertEqual(stats["repaired"], 1)
        self.assertEqual(e.tail[0].quote, "with AF and ICH")
        self.assertEqual(text[e.tail[0].quote_start:e.tail[0].quote_end], e.tail[0].quote)


class TestFallback(unittest.TestCase):
    def test_fills_missing_recommendation(self):
        rec = 指南解析.Recommendation(
            id="X-R001", guideline="X", guideline_short="X", guideline_title="X",
            document="doc", source_file="doc.md", line=1, table_index=0,
            section="s", table_title="t", cor="2a", loe="B",
            text="In adults with hypertension, treatment is recommended.",
            text_raw="", support_text="",
        )
        added, unresolved = 兜底.complete_missing([rec], [])
        self.assertEqual(len(added), 1)
        self.assertEqual(unresolved, [])
        self.assertEqual(added[0].origin, "兜底")
        self.assertGreaterEqual(added[0].head.quote_start, 0)


class TestSafeExit(unittest.TestCase):
    @unittest.skip("module removed")
    def test_generates_exit_for_high_risk_rule(self):
        e = edge(
            "E1",
            [Atom("af_present", "eq", True, quote="AF")],
            Atom("oac_recommended", "eq", True, quote="anticoagulation"),
            text="In patients with AF, anticoagulation is recommended.",
            risk="high", kind="treatment",
        )
        _exits, generated = safety.complete_safe_exits([e])
        self.assertEqual(len(generated), 1)
        self.assertEqual(generated[0].head.var, "referral")
        result = verify.check_safe_exit([e, *generated])
        self.assertEqual(result["coverage_rate"], 1.0)
        self.assertEqual(result["extracted_coverage_rate"], 0.0)


class TestNeo4jUpload(unittest.TestCase):
    def test_duplicate_tail_rows_keep_distinct_rid(self):
        """同一对节点的两个阈值关系不能被 Neo4j 的 MERGE 合并。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rel_tail.csv"
            with path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow([":START_ID", ":END_ID", "op", "value", "negated", "quote", ":TYPE"])
                writer.writerow(["E1", "egfr", "gte", "15", "false", "eGFR 15", "TAIL"])
                writer.writerow(["E1", "egfr", "lte", "30", "false", "eGFR 30", "TAIL"])
            rows = neo4j_upload.read_rels(path, "TAIL")
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r["rid"] for r in rows}), 2)


class _FakeLLM:
    """只返回固定规则，不联网；用于测试抽取断点，不测试模型质量。"""

    def __init__(self):
        self.model = "fake-model"
        self.reasoning_effort = None
        self.workers = 1
        self.calls = 0
        self.usage = llm.Usage()

    def chat_json(self, system, user, **kwargs):
        self.calls += 1
        # 提示词里现在会在编号后面带一段上下文，例如
        # ``ITEM AF-R001 [section: s | COR 1 | LOE A]: 正文``，
        # 所以方括号那段要允许出现。
        ids = re.findall(r"ITEM ([A-Za-z0-9_-]+)(?:\s*\[[^\]]*\])?:", user)
        rules = [
            {
                "id": rid,
                "kind": "treatment",
                "tail": [{"var": "af_present", "op": "eq", "value": True, "quote": "AF"}],
                "head": {"var": "oac_recommended", "op": "eq", "value": True,
                         "quote": "treatment is recommended"},
                "risk_level": "moderate",
            }
            for rid in ids
        ]
        return {"rules": rules}


class TestExtractionCheckpoint(unittest.TestCase):
    def test_resume_skips_completed_batches(self):
        recs = [
            指南解析.Recommendation(
                id=f"AF-R{i:03d}", guideline="Atrial_Fibrillation", guideline_short="AF",
                guideline_title="AF", document="doc", source_file="doc.md", line=i,
                table_index=0, section="s", table_title="t", cor="1", loe="A",
                text="In patients with AF, treatment is recommended.",
                text_raw="", support_text="",
            )
            for i in range(1, 7)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            first = _FakeLLM()
            edges1, summary1 = extract.extract_all(
                recs, first, batch_size=5, quiet=True, checkpoint_dir=Path(tmp)
            )
            self.assertEqual(first.calls, 2)
            self.assertEqual(len(edges1), 6)
            self.assertEqual(summary1["resumed_batches"], 0)

            second = _FakeLLM()
            edges2, summary2 = extract.extract_all(
                recs, second, batch_size=5, quiet=True, checkpoint_dir=Path(tmp)
            )
            self.assertEqual(second.calls, 0)
            self.assertEqual(len(edges2), 6)
            self.assertEqual(summary2["resumed_batches"], 2)


class TestPatientAdapter(unittest.TestCase):
    def test_normalize_and_missing(self):
        state, unknown = patient.normalize_patient({"AF": True, "eGFR": "28"})
        self.assertEqual(unknown, [])
        self.assertIs(state["af_present"], True)
        self.assertEqual(state["egfr"], 28)

        e = edge(
            "E1",
            [Atom("af_present", "eq", True), Atom("egfr", "lte", 30)],
            Atom("oac_recommended", "eq", True),
        )
        missing = patient.missing_requirements([e], {"af_present": True})
        self.assertEqual([m["var"] for m in missing], ["egfr"])


class TestStripRefs(unittest.TestCase):
    """参考文献编号清洗：既要清掉编号，也不能误伤真实数值。"""

    def test_trailing_reference(self):
        got = 指南解析._strip_refs(
            "In adults with AF, monitoring is recommended.9-12"
        )
        self.assertFalse(got.endswith("9-12"))
        self.assertTrue(got.endswith("recommended."))

    def test_leading_number(self):
        got = 指南解析._strip_refs("3. In adults with AF, treat.")
        self.assertTrue(got.startswith("In adults"))

    def test_keeps_real_decimal(self):
        # INR 2.0 to 3.0 是真实治疗目标，不能被当成文献编号删掉。
        got = 指南解析._strip_refs("a goal INR of 2.0 to 3.0")
        self.assertIn("2.0", got)
        self.assertIn("3.0", got)

    def test_glued_range_after_letter(self):
        got = 指南解析._strip_refs("a transthoracic echocardiogram1-4 is useful")
        self.assertIn("echocardiogram", got)
        self.assertNotIn("1-4", got)


class TestContextualize(unittest.TestCase):
    """章节上下文补全：同章节规则要能互相看见。"""

    def test_groups_by_section_and_links_neighbours(self):
        e1 = edge("A1", [Atom("af_present")], Atom("x1"))
        e2 = edge("A2", [Atom("af_present")], Atom("x2"))
        e3 = edge("A3", [Atom("af_present")], Atom("x3"))
        for i, e in enumerate((e1, e2, e3)):
            e.section = "same"
            e.meta["order"] = i
        stats = 上下文.上下文([e1, e2, e3])
        self.assertEqual(stats["sections"], 1)
        self.assertEqual(e1.meta["next_rule"], "A2")
        self.assertEqual(e2.meta["prev_rule"], "A1")
        self.assertEqual(e2.meta["next_rule"], "A3")
        self.assertEqual(e3.meta["section_size"], 3)

    def test_different_sections_separated(self):
        a = edge("A1", [Atom("af_present")], Atom("x1"))
        a.section = "s1"
        b = edge("B1", [Atom("af_present")], Atom("x2"))
        b.section = "s2"
        stats = 上下文.上下文([a, b])
        self.assertEqual(stats["sections"], 2)
        self.assertEqual(a.meta["next_rule"], "")


class TestFusion(unittest.TestCase):
    """跨块融合：确定性链接必须能找到“谁是谁的前提”。"""

    @unittest.skip("module removed")
    def test_aligned_link_from_head_to_tail(self):
        producer = edge("P1", [Atom("af_present", "eq", True)],
                        Atom("oac_recommended", "eq", True))
        consumer = edge("C1", [Atom("oac_recommended", "eq", True)],
                        Atom("monitoring", "eq", True))
        links = fusion.aligned_links([producer, consumer])
        pairs = {(l.src, l.dst, l.rel) for l in links}
        self.assertIn(("P1", "C1", "enables"), pairs)
        # 反向不应该存在：C1 的结论没被 P1 当前件。
        self.assertNotIn(("C1", "P1", "enables"), pairs)

    @unittest.skip("module removed")
    def test_entity_alignment_reports_near_duplicates(self):
        e1 = edge("A1", [Atom("oac_recommended", "eq", True)], Atom("x1"))
        e2 = edge("A2", [Atom("oac_recommendation", "eq", True)], Atom("x2"))
        report = fusion.align_entities([e1, e2])
        pairs = {(p["a"], p["b"]) for p in report["suspicious_pairs"]}
        self.assertTrue(
            ("oac_recommendation", "oac_recommended") in pairs
            or ("oac_recommended", "oac_recommendation") in pairs
        )

    @unittest.skip("module removed")
    def test_fuse_dedupes_links(self):
        producer = edge("P1", [Atom("af_present", "eq", True)],
                        Atom("oac_recommended", "eq", True))
        consumer = edge("C1", [Atom("oac_recommended", "eq", True)],
                        Atom("monitoring", "eq", True))
        result = fusion.fuse([producer, consumer])
        keys = [(l.src, l.dst, l.rel) for l in result["links"]]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertGreaterEqual(result["stats"]["total_links"], 1)


class TestValidate(unittest.TestCase):
    """全局一致性校验：非法链接必须被拦下。"""

    def test_rejects_unknown_and_missing_quote(self):
        e1 = edge("A1", [Atom("af_present")], Atom("oac_recommended"),
                  text="In AF, anticoagulation is recommended.")
        e2 = edge("A2", [Atom("oac_recommended")], Atom("monitoring"),
                  text="Monitoring is recommended.")
        links = [
            RuleLink(src="A1", dst="A2", rel="enables", origin="aligned"),
            RuleLink(src="A1", dst="NOPE", rel="enables", origin="aligned"),
            RuleLink(src="A1", dst="A2", rel="enables", origin="llm", quote=""),
        ]
        report = validate.validate([e1, e2], links)
        self.assertEqual(report["links_valid"], 1)
        self.assertEqual(report["links_rejected"], 2)
        self.assertFalse(report["pass"])

    def test_detects_contradictory_pair(self):
        e1 = edge("A1", [Atom("af_present")], Atom("oac_recommended"))
        e2 = edge("A2", [Atom("af_present")], Atom("monitoring"))
        links = [
            RuleLink(src="A1", dst="A2", rel="enables", origin="aligned"),
            RuleLink(src="A1", dst="A2", rel="conflicts", origin="aligned"),
        ]
        report = validate.validate([e1, e2], links)
        self.assertEqual(report["contradictory_count"], 1)
        self.assertFalse(report["pass"])


class _FlakyLLM:
    """前几次返回坏 JSON，之后才正常；用来验证降级拆分重试。"""

    def __init__(self, fail_first: int = 1):
        self.model = "flaky"
        self.reasoning_effort = None
        self.workers = 1
        self.calls = 0
        self.fail_first = fail_first
        self.usage = llm.Usage()

    def chat_json(self, system, user, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise RuntimeError("no valid JSON after retries: no parseable JSON in response")
        ids = re.findall(r"ITEM ([A-Za-z0-9_-]+)(?:\s*\[[^\]]*\])?:", user)
        return {"rules": [
            {
                "id": rid,
                "kind": "treatment",
                "tail": [{"var": "af_present", "op": "eq", "value": True, "quote": "AF"}],
                "head": {"var": "oac_recommended", "op": "eq", "value": True,
                         "quote": "treatment is recommended"},
                "risk_level": "moderate",
            }
            for rid in ids
        ]}


class TestExtractRetry(unittest.TestCase):
    """抽取重试：坏 JSON 应该被拆小重试，而不是整批丢掉。"""

    def _recs(self, n):
        return [
            指南解析.Recommendation(
                id=f"AF-R{i:03d}", guideline="Atrial_Fibrillation", guideline_short="AF",
                guideline_title="AF", document="doc", source_file="doc.md", line=i,
                table_index=0, section="s", table_title="t", cor="1", loe="A",
                text="In patients with AF, treatment is recommended.",
                text_raw="", support_text="",
            )
            for i in range(1, n + 1)
        ]

    def test_bad_json_falls_back_to_smaller_batches(self):
        recs = self._recs(4)
        client = _FlakyLLM(fail_first=1)
        edges, stats = extract.extract_batch(
            extract.Batch(key="B0", recs=recs), client
        )
        # 第一次整批失败，拆成两条各两条后成功，最终仍然拿到 4 条规则。
        self.assertEqual(len(edges), 4)
        self.assertEqual(stats["pending"], [])
        self.assertGreater(client.calls, 1)

    def test_retry_errors_requeues_batches_with_pending(self):
        recs = self._recs(2)
        with tempfile.TemporaryDirectory() as tmp:
            first = _FlakyLLM(fail_first=99)  # 全部失败
            edges1, summary1 = extract.extract_all(
                recs, first, batch_size=2, quiet=True,
                checkpoint_dir=Path(tmp),
            )
            self.assertEqual(len(edges1), 0)

            # 第二次不重试错误：断点里没有 ok 记录，所以还是会重跑；
            # 这里验证 --retry-errors 不会因为“已 ok”而跳过仍有 pending 的批次。
            second = _FlakyLLM(fail_first=0)
            edges2, summary2 = extract.extract_all(
                recs, second, batch_size=2, quiet=True,
                checkpoint_dir=Path(tmp), retry_errors=True,
            )
            self.assertEqual(len(edges2), 2)
            self.assertEqual(summary2["retried_batches"], 0)


def _has_hyperdb() -> bool:
    try:
        import hyperdb  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_has_hyperdb(), "需要安装 hypergraph-db")
class TestHypergraphDB(unittest.TestCase):
    """Hypergraph-DB 导入：变量模式 / 规则模式 / 同签名合并。"""

    def _graph(self) -> dict:
        return {
            "variables": [
                {"name": "af_present", "label": "AF", "vtype": "boolean", "domain": "AF"},
                {"name": "oac_recommended", "label": "OAC", "vtype": "boolean", "domain": "shared"},
                {"name": "monitoring", "label": "monitoring", "vtype": "boolean", "domain": "shared"},
            ],
            "hyperedges": [
                {"id": "R1", "origin": "guideline", "guideline": "AF", "section": "s",
                 "tail": [{"var": "af_present"}],
                 "head": {"var": "oac_recommended", "quote": "q1"},
                 "kind": "treatment", "risk_level": "high", "cor": "1", "loe": "A",
                 "guard": {"priority": 5, "temporality": "none"}, "recommendation_id": "AF-R001"},
                # R2 与 R1 前件和结论都相同，应合并成同一条超边
                {"id": "R2", "origin": "local", "guideline": "AF", "section": "s",
                 "tail": [{"var": "af_present"}],
                 "head": {"var": "oac_recommended", "quote": "q2"},
                 "kind": "treatment", "risk_level": "high", "cor": "", "loe": "",
                 "guard": {"priority": 3, "temporality": "none"}, "recommendation_id": ""},
                {"id": "R3", "origin": "local", "guideline": "AF", "section": "s",
                 "tail": [{"var": "oac_recommended"}],
                 "head": {"var": "monitoring", "quote": "q3"},
                 "kind": "monitoring", "risk_level": "moderate", "cor": "", "loe": "",
                 "guard": {"priority": 3, "temporality": "none"}, "recommendation_id": ""},
            ],
        }

    def test_variable_mode_merges_same_signature(self):
        db, stats = hgdb_mod.build_variable_mode(self._graph())
        self.assertEqual(db.num_v, 3)          # 三个变量
        self.assertEqual(db.num_e, 2)          # R1/R2 合并，R3 独立
        self.assertEqual(stats["rules_merged"], 1)
        # 合并后的超边应保留两个规则 ID
        merged = db.e(("af_present", "oac_recommended"))
        self.assertIn("R1", merged["rule_ids"])
        self.assertIn("R2", merged["rule_ids"])

    def test_variable_mode_excludes_兜底_by_default(self):
        graph = self._graph()
        graph["hyperedges"].append({
            "id": "F1", "origin": "兜底", "tail": [], "head": {"var": "unresolved", "quote": ""},
            "kind": "other", "risk_level": "low", "cor": "", "loe": "", "guard": {},
        })
        db, stats = hgdb_mod.build_variable_mode(graph)
        self.assertNotIn("兜底", stats["by_origin"])

    def test_rule_mode_min_degree_drops_long_tail(self):
        db, stats = hgdb_mod.build_rule_mode(self._graph(), min_degree=2)
        # af_present(2)、oac_recommended(3) 保留，monitoring(1) 被砍
        self.assertEqual(stats["variables_added"], 2)
        self.assertEqual(db.num_e, 2)
        self.assertEqual(db.num_v, 3)  # 三条规则都仍与保留变量相连

    def test_rule_mode_edges_are_variable_clusters(self):
        db, _ = hgdb_mod.build_rule_mode(self._graph(), min_degree=1)
        # af_present 连接 R1、R2
        data = db.e(("R1", "R2"))
        self.assertEqual(data["variable"], "af_present")
        self.assertEqual(data["rule_count"], 2)

    def test_max_edges_samples_across_books(self):
        """限量导出必须跨书采样，否则单本书会把可视化画布撑空。"""
        edges = [
            {"id": f"AF-R{i:03d}-0", "recommendation_id": f"AF-R{i:03d}",
             "origin": "guideline", "tail": [{"var": "af_present"}],
             "head": {"var": "oac_recommended"}}
            for i in range(1, 201)
        ]
        for book, var in (("HF", "hf_present"), ("HTN", "hypertension"),
                          ("CAD", "ccd_present")):
            edges += [
                {"id": f"{book}-R{i:03d}-0", "recommendation_id": f"{book}-R{i:03d}",
                 "origin": "guideline", "tail": [{"var": var}],
                 "head": {"var": "monitoring"}}
                for i in range(1, 101)
            ]
        sampled = hgdb_mod._sample_evenly(edges, 40)
        books = {hgdb_mod._book_of(e) for e in sampled}
        self.assertEqual(len(sampled), 40)
        self.assertEqual(books, {"AF", "HF", "HTN", "CAD"})

    def test_vertices_must_not_use_type_key(self):
        """顶点 data 里不能有 ``type`` 字段。

        G6 5.x 用 ``node.type`` 决定渲染哪种元素，一旦拿到 ``boolean``
        这种未注册的元素名，浏览器会刷
        “The element boolean of node is not registered.”，画布直接空白。
        正确的类型字段名是前端库约定的 ``entity_type``。
        """
        db, _ = hgdb_mod.build_variable_mode(self._graph())
        self.assertGreater(db.num_v, 0)
        for v in db.all_v:
            data = db.v(v) or {}
            self.assertNotIn("type", data)
            self.assertIn("entity_type", data)

    def test_cached_template_has_no_cdn(self):
        """本地化模板不能再引用 CDN，否则离线/内网环境画布会空白。"""
        tpl = config.HGDB_ASSET_DIR / "viewer.html"
        if not tpl.exists():
            self.skipTest("尚未缓存前端资源，先运行 python main.py hgdb --draw")
        text = tpl.read_text(encoding="utf-8")
        self.assertNotIn("unpkg.com", text)
        self.assertGreaterEqual(text.count("/assets/"), 5)

    def test_hub_risk_detects_majority_variable(self):
        edges = [
            {"tail": [{"var": "af_present"}], "head": {"var": "oac_recommended"}}
            for _ in range(8)
        ]
        hubs = hgdb_mod._hub_risk(edges)
        names = {h[0] for h in hubs}
        self.assertIn("af_present", names)
        self.assertIn("oac_recommended", names)


class TestCorpusSplit(unittest.TestCase):
    """两路切分：三级标题留在父级，长文本滑窗要全覆盖。"""

    def test_split_by_heading_keeps_level3_inside(self):
        md = (
            "# 1. Top\nintro\n"
            "## 1.1 Sub\nbody one\n"
            "### 1.1.1 deep\nstill inside sub\n"
            "## 1.2 Sub2\nbody two\n"
        )
        secs = 文本单元._split_by_heading(md)
        titles = [s[0] for s in secs]
        self.assertIn("1. Top", titles)
        self.assertIn("1.1 Sub", titles)
        self.assertIn("1.2 Sub2", titles)
        self.assertNotIn("1.1.1 deep", titles)

    def test_table_to_text(self):
        html = "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>"
        self.assertEqual(文本单元._table_to_text(html), "A | B\nC | D")

    def test_window_covers_whole_text(self):
        text = "abcdefghij" * 100  # 1000 字符
        parts = 文本单元._window(text, 300, 50)
        self.assertGreater(len(parts), 1)
        self.assertEqual(parts[0][1], 0)
        self.assertEqual(parts[-1][2], len(text))
        # 相邻窗口必须有重叠，避免句子被切断后两边都不完整
        self.assertLess(parts[1][1], parts[0][2])

    def test_local_units_skip_reference_blocks(self):
        data = {
            "pdf_info": [
                {
                    "page_idx": 0,
                    "para_blocks": [
                        {"type": "title", "index": 1,
                         "lines": [{"spans": [{"content": "1. Background"}]}]},
                        {"type": "text", "index": 2,
                         "lines": [{"spans": [{"content": "Patients with AF need care. " * 4}]}]},
                        {"type": "ref_text", "index": 3,
                         "lines": [{"spans": [{"content": "1. Smith J. Lancet. 2020."}]}]},
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "doc.json"
            p.write_text(json.dumps(data), encoding="utf-8")
            units = 文本单元.build_local_units(p, "AF", "AF")
        self.assertTrue(units)
        joined = " ".join(u.text for u in units)
        self.assertNotIn("Smith J", joined)
        self.assertIn("Background", joined)


class _FakeAuditLLM:
    """局部返回固定规则；审计阶段按参数返回删错、去重、补漏。"""

    def __init__(self, wrong=None, duplicates=None, missing=0):
        self.model = "fake-audit"
        self.reasoning_effort = None
        self.workers = 4
        self.calls = 0
        self.audits = 0
        self.usage = llm.Usage()
        self.wrong = wrong or []
        self.duplicates = duplicates or []
        self.missing = missing

    def chat_json(self, system, user, **kwargs):
        self.calls += 1
        if "GLOBAL AUDIT WINDOW" in user:
            self.audits += 1
            missing = [
                {
                    "kind": "treatment",
                    "tail": [{"var": "af_present", "op": "eq", "value": True, "quote": "AF"}],
                    "head": {"var": "monitoring", "op": "eq", "value": True,
                             "quote": "treatment is recommended"},
                    "risk_level": "moderate",
                }
                for _ in range(self.missing)
            ]
            return {
                "missing": missing,
                "wrong": list(self.wrong),
                "duplicates": list(self.duplicates),
                "verdict": "pass",
            }
        m = re.search(r"(L-\d+)", user)
        uid = m.group(1) if m else "X"
        return {"rules": [
            {
                "id": uid,
                "kind": "treatment",
                "tail": [{"var": "af_present", "op": "eq", "value": True, "quote": "AF"}],
                "head": {"var": "oac_recommended", "op": "eq", "value": True,
                         "quote": "treatment is recommended"},
                "risk_level": "moderate",
            }
        ]}


class TestDeepAudit(unittest.TestCase):
    """局部抽取 + 全局校验：抽完一组立刻审计，删错/去重/补漏。"""

    def _units(self, n=8):
        return [
            文本单元.Unit(
                uid=f"L-{i:05d}", kind="local", guideline="AF", guideline_short="AF",
                section=f"s{i}",
                text="In patients with AF, treatment is recommended.",
                page=i,
            )
            for i in range(1, n + 1)
        ]

    def _run(self, client, units, **kw):
        old = config.CHECKPOINT_DIR
        with tempfile.TemporaryDirectory() as tmp:
            config.CHECKPOINT_DIR = Path(tmp)
            try:
                return 深度抽取.extract_with_audit(units, client, resume=False, **kw)
            finally:
                config.CHECKPOINT_DIR = old

    def test_one_group_extract_then_audit(self):
        units = self._units(8)
        client = _FakeAuditLLM()
        edges, stats = self._run(client, units)
        self.assertEqual(stats["groups"], 1)
        self.assertEqual(len(edges), 8)
        # 8 次局部抽取 + 1 次全局审计
        self.assertEqual(client.calls, 9)
        self.assertEqual(client.audits, 1)
        self.assertEqual({e.origin for e in edges}, {"local"})

    def test_audit_adds_missing_rules(self):
        units = self._units(4)
        client = _FakeAuditLLM(missing=2)
        edges, stats = self._run(client, units)
        self.assertEqual(len(edges), 6)
        self.assertEqual(stats["audit"]["missing_added"], 2)
        self.assertIn("global_audit", {e.origin for e in edges})

    def test_audit_drops_wrong_and_duplicates(self):
        units = self._units(4)
        client = _FakeAuditLLM(
            wrong=[{"id": "L-00002-0", "reason": "contradicts text"}],
            duplicates=[["L-00001-0", "L-00003-0"]],
        )
        edges, stats = self._run(client, units)
        ids = {e.id for e in edges}
        self.assertNotIn("L-00002-0", ids)  # 被判定错误
        self.assertNotIn("L-00003-0", ids)  # 重复组里的后一个被删
        self.assertIn("L-00001-0", ids)
        self.assertEqual(stats["audit"]["wrong_dropped"], 1)
        self.assertEqual(stats["audit"]["duplicates_dropped"], 1)

    def test_groups_do_not_cross_books(self):
        units = self._units(8)
        for u in units[:3]:
            u.guideline_short = "AF"
        for u in units[3:]:
            u.guideline_short = "HF"
        groups = 文本单元.build_groups(units, 8)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0].guideline_short, "AF")
        self.assertEqual(groups[1].guideline_short, "HF")

    def test_resume_skips_done_groups(self):
        units = self._units(4)
        old = config.CHECKPOINT_DIR
        with tempfile.TemporaryDirectory() as tmp:
            config.CHECKPOINT_DIR = Path(tmp)
            try:
                first = _FakeAuditLLM()
                深度抽取.extract_with_audit(units, first, resume=False)
                second = _FakeAuditLLM()
                edges, stats = 深度抽取.extract_with_audit(units, second, resume=True)
            finally:
                config.CHECKPOINT_DIR = old
        self.assertEqual(second.calls, 0)
        self.assertEqual(stats["resumed"], 1)
        self.assertEqual(len(edges), 4)

    def test_text_progress_without_tqdm(self):
        """没装 tqdm 时也要在跑的过程中打印进度，而不是等全部结束。"""
        units = self._units(8)
        old_cfg = config.CHECKPOINT_DIR
        old_tqdm = 深度抽取.tqdm
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            config.CHECKPOINT_DIR = Path(tmp)
            深度抽取.tqdm = None  # 强制走文本进度分支
            try:
                with redirect_stdout(buf):
                    深度抽取.extract_with_audit(
                        units, _FakeAuditLLM(), resume=False
                    )
            finally:
                config.CHECKPOINT_DIR = old_cfg
                深度抽取.tqdm = old_tqdm
        out = buf.getvalue()
        self.assertIn("没检测到 tqdm", out)
        self.assertIn("1/1 组", out)


class TestDecisionProvider(unittest.TestCase):
    """决策模型 provider：默认 Ollama d3:9b，同时保留 TypeSafe/远程兼容与原有输出。"""

    def test_from_env_defaults_to_ollama(self):
        env = {
            "local_ollama_base": "http://localhost:11434",
            "ollama_decision_model": "d3:9b",
        }
        with patch.object(nlp_models.config, "load_env", return_value=env):
            s = nlp_models.NlpSettings.from_env()
        self.assertEqual(s.decision_provider, "ollama")
        self.assertEqual(s.decision_base, "http://localhost:11434")
        self.assertEqual(s.decision_model, "d3:9b")

    def test_from_env_keeps_typesafe_and_remote(self):
        env = {
            "decision_provider": "unsloth",
            "local_decision_base": "http://127.0.0.1:8888",
            "local_api_key": "local-key",
        }
        with patch.object(nlp_models.config, "load_env", return_value=env):
            s = nlp_models.NlpSettings.from_env()
        self.assertEqual(
            (s.decision_provider, s.decision_base, s.decision_key),
            ("unsloth", "http://127.0.0.1:8888", "local-key"),
        )

        env = {
            "decision_provider": "remote",
            "remote_decision_base": "http://127.0.0.1:18888",
            "remote_decision_key": "remote-key",
        }
        with patch.object(nlp_models.config, "load_env", return_value=env):
            s = nlp_models.NlpSettings.from_env()
        self.assertEqual(
            (s.decision_provider, s.decision_base, s.decision_key),
            ("remote", "http://127.0.0.1:18888", "remote-key"),
        )

    def test_ollama_choose_score_noul_mapping(self):
        settings = nlp_models.NlpSettings(
            decision_provider="ollama",
            decision_base="http://localhost:11434",
            decision_model="d3:9b",
            retries=1,
        )
        client = nlp_models.DecisionClient(settings, nlp_models.NullCache())

        def fake_systemone(state, question):
            if question["type"] == "choice":
                return {"model": "d3:9b", "answers": {"judgement": {
                    "type": "choice", "choice": "technical", "confidence": 0.8,
                    "probabilities": {"billing": 0.1, "technical": 0.8, "other": 0.1},
                }}}
            if question["type"] == "score":
                return {"model": "d3:9b", "answers": {"judgement": {
                    "type": "score", "score": 2.5, "confidence": 0.7,
                    "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8},
                }}}
            return {"model": "d3:9b", "answers": {"judgement": {
                "type": "noul", "noul": 0.9,
            }}}

        with patch.object(client, "_ollama_systemone", side_effect=fake_systemone):
            chose = client.choose(
                "state", "question?",
                {"billing": "a", "technical": "b", "other": "c"},
            )
            scored = client.score("state", ["bad", "ok", "good"], instructions="Rate")
            noul = client.noul("state", "this holds")
        self.assertEqual(chose["label"], "technical")
        self.assertAlmostEqual(chose["confidence"], 0.8)
        self.assertEqual(chose["probabilities"]["technical"], 0.8)
        self.assertEqual(chose["model"], "d3:9b")
        self.assertAlmostEqual(scored["score"], 2.5)
        self.assertEqual(scored["confidence"], 0.7)
        self.assertAlmostEqual(noul, 0.9)
        self.assertEqual(client.calls, 3)

    def test_ollama_http_payload_shape(self):
        settings = nlp_models.NlpSettings(
            decision_provider="ollama",
            decision_base="http://localhost:11434",
            decision_model="d3:9b",
            retries=1,
            timeout=5,
        )
        client = nlp_models.DecisionClient(settings, nlp_models.NullCache())
        captured = {}

        class FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {"model": "d3:9b", "answers": {"judgement": {
                    "type": "choice", "choice": "a", "confidence": 0.5,
                    "probabilities": {"a": 0.5},
                }}}

        class FakeSession:
            def __init__(self):
                self.trust_env = True

            def post(self, url, json=None, timeout=None):
                captured.update(url=url, json=json, timeout=timeout,
                                trust_env=self.trust_env)
                return FakeResp()

            def close(self):
                captured["closed"] = True

        with patch.object(nlp_models.requests, "Session", FakeSession):
            result = client.choose("state", "question?", {"a": "A", "b": "B"})
        self.assertEqual(result["label"], "a")
        self.assertEqual(captured["url"], "http://localhost:11434/v1/systemone")
        self.assertEqual(captured["json"]["model"], "d3:9b")
        self.assertEqual(captured["json"]["questions"]["judgement"]["type"], "choice")
        self.assertTrue(captured["closed"])
        self.assertFalse(captured["trust_env"])


if __name__ == "__main__":
    unittest.main()
