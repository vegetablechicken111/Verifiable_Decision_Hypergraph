# -*- coding: utf-8 -*-
"""语义层的单元测试：不加载模型，用 FakeNli 验证链路与判定逻辑。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgx import calibrate, semantic  # noqa: E402


def make_rule(rid="T-001", tail=None, head=None, text=None):
    text = text or (
        "In adults with hypertension and CKD with albuminuria of at least 30 mg/g, "
        "RAASi (either with ACEi or ARB but not both) is recommended."
    )
    return {
        "id": rid,
        "guideline": "HTN",
        "tail": tail
        if tail is not None
        else [
            {"var": "hypertension", "op": "eq", "value": True, "quote": "hypertension",
             "quote_start": text.find("hypertension"), "quote_end": text.find("hypertension") + 12},
            {"var": "ckd", "op": "eq", "value": True, "quote": "CKD",
             "quote_start": text.find("CKD"), "quote_end": text.find("CKD") + 3},
            {"var": "albuminuria", "op": "gte", "value": 30, "quote": "albuminuria",
             "quote_start": text.find("albuminuria"), "quote_end": text.find("albuminuria") + 11},
        ],
        "head": head
        if head is not None
        else {"var": "raasi_recommended", "op": "eq", "value": True, "quote": "RAASi"},
        "support_text": text,
        "text": text,
        "origin": "guideline",
    }


class TestVerbalize(unittest.TestCase):
    def test_atom_and_rule(self):
        r = make_rule()
        s = semantic.verbalize_rule(r)
        self.assertIn("hypertension", s)
        self.assertIn("raasi recommended", s)
        self.assertTrue(s.startswith("If "))

    def test_negation_surfaces(self):
        a = {"var": "combination", "op": "eq", "value": True, "negated": True}
        self.assertIn("not", semantic.verbalize_atom(a))


class TestLinker(unittest.TestCase):
    def test_alias(self):
        lk = semantic.SimpleLinker()
        self.assertEqual(lk.link("ACEI"), "ace_inhibitor")
        self.assertEqual(lk.link("angiotensin-converting enzyme inhibitor"), "ace_inhibitor")
        self.assertEqual(lk.link("eGFR"), "egfr")

    def test_hypernym(self):
        lk = semantic.SimpleLinker()
        self.assertTrue(lk.related("raasi", "ace_inhibitor"))
        self.assertFalse(lk.related("ace_inhibitor", "arb"))


class TestNumeric(unittest.TestCase):
    def test_disjoint(self):
        a = {"var": "egfr", "op": "gte", "value": 30}
        b = {"var": "egfr", "op": "lt", "value": 30}
        self.assertEqual(semantic.numeric_relation(a, b), "disjoint")

    def test_overlap(self):
        a = {"var": "egfr", "op": "gte", "value": 30}
        b = {"var": "egfr", "op": "gte", "value": 45}
        self.assertEqual(semantic.numeric_relation(a, b), "overlap")

    def test_unknown_var(self):
        a = {"var": "egfr", "op": "gte", "value": 30}
        b = {"var": "sBP", "op": "gte", "value": 130}
        self.assertEqual(semantic.numeric_relation(a, b), "unknown")


class TestCoref(unittest.TestCase):
    def test_prev_sentence_antecedent(self):
        text = ("Adults with hypertension and CKD should be assessed. "
                "These patients should be monitored for hyperkalemia.")
        found = semantic.resolve_coref_heuristic(text)
        self.assertEqual(len(found), 1)
        self.assertIn("hypertension", found[0]["antecedent"])


class TestAnchorAndNecessity(unittest.TestCase):
    def setUp(self):
        self.cfg = semantic.SemanticConfig()
        self.nli = semantic.FakeNli(self.cfg)
        self.linker = semantic.SimpleLinker()

    def test_anchor_marks_offset(self):
        r = make_rule()
        scores = semantic.score_anchor(r, self.nli, self.linker, self.cfg)
        self.assertEqual(len(scores), 4)  # 3 tail + 1 head
        # 前件原子带偏移；结论原子在示例里没有 quote_start，应为 False
        self.assertTrue(all(a["offset_hit"] for a in scores[:3]))
        self.assertFalse(scores[3]["offset_hit"])
        # 注册表接入后 hypertension 会被归一为自身，应返回非空概念名
        self.assertEqual(scores[0]["concept"], "hypertension")

    def test_necessity_records_delta(self):
        r = make_rule()
        nec = semantic.score_necessity(r, self.nli, self.cfg)
        self.assertIn("albuminuria", nec)
        self.assertIn("delta", nec["albuminuria"])


class TestConflict(unittest.TestCase):
    def test_numeric_disjoint_flagged(self):
        cfg = semantic.SemanticConfig()
        nli = semantic.FakeNli(cfg)
        a = make_rule("A", tail=[{"var": "egfr", "op": "gte", "value": 30}],
                      text="In patients with CKD and eGFR >= 30, dose reduction is not needed.")
        b = make_rule("B", tail=[{"var": "egfr", "op": "lt", "value": 30}],
                      text="In patients with CKD and eGFR < 30, the dose should be reduced.")
        res = semantic.score_conflict(a, b, nli, cfg)
        self.assertEqual(res["numeric"], "disjoint")
        self.assertEqual(res["reason"], "mutually_exclusive_numeric")
        self.assertFalse(res["conflict"])  # 数值互斥 = 不可能同时触发，不是冲突



    def test_same_source_not_conflict(self):
        """同一段原文抽成两条相反规则 = 抽取重复，不是指南冲突。"""
        cfg = semantic.SemanticConfig()
        a = make_rule("A", tail=[{"var": "hypertension", "op": "eq", "value": True}])
        b = make_rule("B", tail=[{"var": "hypertension", "op": "eq", "value": True}])
        b["head"] = {"var": a["head"]["var"], "op": "eq", "value": not a["head"]["value"]}
        res = semantic.score_conflict(a, b, None, cfg)
        self.assertEqual(res["reason"], "same_source")
        self.assertFalse(res["conflict"])

    def test_population_requires_compatible_values(self):
        """共享变量名但取值相反（LBBB True vs False）不算同一人群。"""
        cfg = semantic.SemanticConfig()
        a = make_rule("A", tail=[{"var": "lbbb", "op": "eq", "value": True}],
                      text="In patients with LBBB, CRT is recommended.")
        b = make_rule("B", tail=[{"var": "lbbb", "op": "eq", "value": False}],
                      text="In patients without LBBB, CRT is not recommended.")
        b["head"] = {"var": a["head"]["var"], "op": "eq", "value": not a["head"]["value"]}
        res = semantic.score_conflict(a, b, None, cfg)
        self.assertFalse(res["conflict"])
        self.assertEqual(res["shared"], [])


class TestBuildScores(unittest.TestCase):
    def test_writes_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = {"meta": {"graph_id": "test123"}, "hyperedges": [make_rule()]}
            gp = Path(tmp) / "hypergraph.json"
            gp.write_text(json.dumps(graph), encoding="utf-8")
            out = Path(tmp) / "scores.json"
            payload = semantic.build_scores(gp, out, backend="fake")
            self.assertTrue(out.exists())
            self.assertEqual(payload["graph_id"], "test123")
            self.assertEqual(len(payload["rules"]), 1)
            self.assertIn("anchor", payload["rules"]["T-001"])


class TestCalibration(unittest.TestCase):
    def test_ece_bounds(self):
        import numpy as np
        p = np.array([0.1, 0.9, 0.9, 0.1])
        y = np.array([0, 1, 1, 0])
        # 分箱后 0.1/0.9 各自偏离 0.1，ECE 约为 0.1
        self.assertLess(calibrate.ece(p, y), 0.11)
        self.assertAlmostEqual(calibrate.ece(p, y), 0.1, places=2)

    def test_threshold_trades_fp_against_fn(self):
        import numpy as np
        # 0.6 这一条是误报：fp 代价越高，阈值应越高
        probs = np.array([0.9, 0.7, 0.6, 0.2])
        labels = np.array([1, 0, 1, 0])
        cheap = calibrate.choose_threshold(probs, labels, fp_cost=0.5)
        pricey = calibrate.choose_threshold(probs, labels, fp_cost=3.0)
        self.assertGreater(pricey["threshold"], cheap["threshold"])


if __name__ == "__main__":
    unittest.main()
