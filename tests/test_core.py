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
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgx import (  # noqa: E402
    engine, extract, fallback, graph, llm, neo4j_upload, parse_guidelines,
    patient, quote_repair, registry, safety, verify,
)
from hgx.schema import Atom, Guard, Hyperedge  # noqa: E402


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
        start, end = __import__("hgx.extract", fromlist=["locate_quote"]).locate_quote(q, text)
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
        recs = parse_guidelines.parse_all()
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
        stats = quote_repair.repair_edge_quotes([e])
        self.assertEqual(stats["repaired"], 1)
        self.assertEqual(e.tail[0].quote, "with AF and ICH")
        self.assertEqual(text[e.tail[0].quote_start:e.tail[0].quote_end], e.tail[0].quote)


class TestFallback(unittest.TestCase):
    def test_fills_missing_recommendation(self):
        rec = parse_guidelines.Recommendation(
            id="X-R001", guideline="X", guideline_short="X", guideline_title="X",
            document="doc", source_file="doc.md", line=1, table_index=0,
            section="s", table_title="t", cor="2a", loe="B",
            text="In adults with hypertension, treatment is recommended.",
            text_raw="", support_text="",
        )
        added, unresolved = fallback.complete_missing([rec], [])
        self.assertEqual(len(added), 1)
        self.assertEqual(unresolved, [])
        self.assertEqual(added[0].origin, "fallback")
        self.assertGreaterEqual(added[0].head.quote_start, 0)


class TestSafeExit(unittest.TestCase):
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
        ids = re.findall(r"ITEM ([A-Za-z0-9_-]+):", user)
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
            parse_guidelines.Recommendation(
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


if __name__ == "__main__":
    unittest.main()
