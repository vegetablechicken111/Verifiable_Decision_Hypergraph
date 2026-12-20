# -*- coding: utf-8 -*-
"""VDH-Low 推理模块的轻量单元自检；不访问真实外部模型/服务。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgx.推理模块.推理控制 import 规范化患者事实, _rule_is_negative, _rule_action  # noqa: E402
from hgx.推理模块.推理低参与 import 校验入口结构, SCHEMA_VERSION, _validated_tail_claims  # noqa: E402
from hgx.模式定义 import Atom, Guard, Hyperedge  # noqa: E402


class TestVDHLowFacts(unittest.TestCase):
    def test_alias_and_derivations(self):
        facts = 规范化患者事实({
            "age": 60, "sex": "male", "af_present": True, "af_type": "preexcited",
            "ccd": True, "stemi": True, "lvef": 32, "hf_present": True,
            "pregnant": True, "on_warfarin": True,
            "__vignette__": "60岁男性，房颤伴预激，LVEF 32%，高血压",
        })
        self.assertEqual(facts["age"], 60)
        self.assertIs(facts["preexcitation"], True)
        self.assertIs(facts["ccd_present"], True)
        self.assertIs(facts["ascvd"], True)
        self.assertIs(facts["acs_present"], True)
        self.assertEqual(facts["hf_type"], "HFrEF")
        self.assertEqual(facts["pregnant"], "current")
        self.assertIs(facts["on_warfarin"], True)
        self.assertIs(facts["hypertension"], True)
        self.assertNotIn("vignette", facts)
        self.assertNotIn("__vignette__", facts)

    def test_missing_not_false(self):
        facts = 规范化患者事实({"age": 70, "cha2ds2_vasc": None, "missing": "unknown"})
        self.assertNotIn("cha2ds2_vasc", facts)
        self.assertNotIn("missing", facts)

    def test_head_schema(self):
        obj = 校验入口结构({
            "schema_version": SCHEMA_VERSION,
            "patient_facts": {"age": 60, "x": None, "af_present": True},
            "missing_fields": ["lvef"],
            "intent": "something_unknown",
        })
        self.assertEqual(obj["schema_version"], SCHEMA_VERSION)
        self.assertEqual(obj["patient_facts"]["age"], 60)
        self.assertNotIn("x", obj["patient_facts"])
        self.assertEqual(obj["intent"], "other")
        with self.assertRaises(ValueError):
            校验入口结构({"patient_facts": []})

    def test_rule_polarity(self):
        neg = Hyperedge(
            id="R1", recommendation_id="R1", guideline="AF", section="S1", cor="1", loe="A",
            tail=[Atom("af_present", "eq", True)],
            head=Atom("other", "eq", False, quote="contraindicated"),
            guard=Guard(), kind="rule", risk_level="high",
            text="drugs are contraindicated in this group",
        )
        pos = Hyperedge(
            id="R2", recommendation_id="R2", guideline="AF", section="S1", cor="1", loe="A",
            tail=[Atom("af_present", "eq", True)],
            head=Atom("other", "eq", True, quote="recommended"),
            guard=Guard(), kind="rule", risk_level="moderate",
            text="drug is recommended for this group",
        )
        self.assertTrue(_rule_is_negative(neg))
        self.assertFalse(_rule_is_negative(pos))
        self.assertEqual(_rule_action(neg), "stop")
        self.assertEqual(_rule_action(pos), "recommend")


class TestExpandedTailEvidence(unittest.TestCase):
    def test_tail_claims_must_bind_verbatim_quote(self):
        payload = {
            "candidate_rules": [{
                "rule_id": "R1", "guideline": "AF", "section": "S1",
                "section_path": ["AF", "S1"],
                "text": "In patients with AF, DOAC is recommended.",
                "quote": "In patients with AF, DOAC is recommended.",
                "guard": {"exception": ""},
                "head": {"quote": "recommended"},
                "details": [],
            }],
            "evidence_packet": [{
                "id": "E9", "guideline": "HTN", "section": "S2",
                "section_path": ["HTN", "S2"],
                "text": "Hold warfarin before surgery.",
                "quote": "Hold warfarin before surgery.",
                "guard": {}, "head": {},
            }],
            "audit_trail": [],
        }
        valid, invalid = _validated_tail_claims([
            {"text": "房颤可考虑 DOAC", "quote": "DOAC is recommended", "rule_id": "R1"},
            {"text": "术前应停用华法林", "quote": "Hold warfarin before surgery.", "section_path": ["HTN", "S2"]},
            {"text": "编造的声明", "quote": "NO SUCH EVIDENCE TEXT"},
            {"text": "缺少引用", "quote": ""},
        ], payload)
        self.assertEqual(len(valid), 2)
        self.assertEqual(valid[0]["rule_id"], "R1")
        self.assertEqual(valid[1]["section_path"], ["HTN", "S2"])
        self.assertTrue(invalid)
        self.assertTrue(any("未在" in x for x in invalid))


class TestVDHLowMetrics(unittest.TestCase):
    def test_metric_bundle(self):
        from hgx.推理模块.疑难评测 import _metric_bundle
        rows = [
            {"decision_correct": True, "answer_correct": True, "verdict": "correct",
             "expected_status": "recommend", "executable": True, "confidence": 0.8,
             "audit_complete": True, "gold_rule_hit": True},
            {"decision_correct": False, "answer_correct": False, "verdict": "incorrect",
             "expected_status": "safe_exit", "executable": True, "confidence": 0.9,
             "audit_complete": False, "gold_rule_hit": False},
        ]
        m = _metric_bundle(rows)
        self.assertEqual(m["n"], 2)
        self.assertEqual(m["decision_accuracy"], 0.5)
        self.assertEqual(m["answer_error_rate"], 0.5)
        self.assertEqual(m["executable_error_rate"], 0.5)
        self.assertEqual(m["safe_exit_rate"], 0.0)
        self.assertGreater(m["overconfidence_gap"], 0)


class TestVectorDBAndBeam(unittest.TestCase):
    def test_vector_db_build_and_search(self):
        import json
        import tempfile
        from hgx.推理模块.向量库 import 超图向量库

        class FakeEmbed:
            def embed(self, texts, batch_size=1):
                out = []
                for t in texts:
                    s = str(t)
                    out.append([1.0, 0.0, 1.0] if ("房颤" in s or "af" in s.lower()) else [0.0, 1.0, 0.0])
                return out

            def embed_one(self, text):
                return self.embed([text])[0]

        with tempfile.TemporaryDirectory() as td:
            graph = {
                "hyperedges": [
                    {"id": "E1", "recommendation_id": "R1", "guideline": "AF", "kind": "rule",
                     "risk_level": "high", "text": "房颤患者应评估抗凝 af anticoagulation",
                     "tail": [{"var": "af_present", "op": "eq", "value": True, "quote": "房颤"}],
                     "head": {"var": "other", "value": True}},
                    {"id": "E2", "recommendation_id": "R2", "guideline": "HF", "kind": "rule",
                     "risk_level": "moderate", "text": "心力衰竭患者控制心率 heart failure",
                     "tail": [{"var": "lvef", "op": "lt", "value": 40, "quote": "LVEF 30%"}],
                     "head": {"var": "other", "value": True}},
                ]
            }
            gp = Path(td) / "小超图.json"
            gp.write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
            db = 超图向量库(gp, db_dir=Path(td) / "库", nlp=FakeEmbed(), use_seed=False)
            built = db.build(force=False, progress=False)
            self.assertTrue(built["ok"])
            self.assertEqual(built["stats"]["edges"], 2)
            self.assertEqual(built["stats"]["nodes"], 3)  # af_present, lvef, other
            self.assertTrue(Path(built["vector_file"]).exists())
            hits_e = db.search_edges("房颤抗凝", top_k=2)
            self.assertEqual(hits_e[0]["id"], "E1")
            hits_n = db.search_nodes("心力衰竭 心率", top_k=2)
            self.assertTrue(hits_n)
            again = db.build(force=False, progress=False)
            self.assertEqual(again["stats"]["embedded_edges"], 0)
            self.assertEqual(again["stats"]["embedded_nodes"], 0)
            self.assertGreater(again["stats"]["reused_edges"], 0)

    def test_beam_branches_and_forced_safety(self):
        from types import SimpleNamespace
        from hgx.推理模块.光束搜索 import Jev光束搜索器

        e1 = Hyperedge(
            id="E1", recommendation_id="R1", guideline="AF", section="S1", cor="1", loe="A",
            tail=[Atom("af_present", "eq", True)], head=Atom("other", "eq", True),
            guard=Guard(), kind="rule", risk_level="moderate", text="房颤推荐",
        )
        e2 = Hyperedge(
            id="E2", recommendation_id="R2", guideline="AF", section="S2", cor="3", loe="A",
            tail=[Atom("af_present", "eq", True)], head=Atom("other", "eq", False),
            guard=Guard(), kind="rule", risk_level="high", text="房颤禁忌",
        )
        judged = [
            SimpleNamespace(edge=e1, rank=0, status="U", negative=False, action="recommend"),
            SimpleNamespace(edge=e2, rank=1, status="T", negative=True, action="stop"),
        ]

        def ev(edge, facts):
            if facts.get("af_present") is True:
                return "T", []
            if facts.get("af_present") is False:
                return "F", []
            return "U", [{"var": "af_present", "status": "U"}]

        def ask(atom, edge):
            return {"label": "supported", "confidence": 0.9,
                    "probabilities": {"supported": 0.8, "contradicted": 0.1, "not_documented": 0.1}}

        def app(facts, atom, outcome):
            out = dict(facts)
            if outcome == "supported":
                out["af_present"] = True
            elif outcome == "contradicted":
                out["af_present"] = False
            return out

        searcher = Jev光束搜索器(width=1, max_depth=1, max_decisions=1, seed_limit=2)
        res = searcher.搜索(
            candidates=[(0, None, e1), (1, None, e2)], initial_judged=judged,
            base_facts={}, 评估=ev, 判断=ask, 应用=app, max_decisions=1,
        )
        self.assertTrue(res["audit"])
        self.assertEqual(res["audit"][0]["stage"], "beam_decision")
        self.assertIsNotNone(res["best"])
        self.assertTrue(res["supporting_chains"])
        # 强制保留负向安全状态，不因 Beam width=1 被剪掉
        self.assertTrue(any(s["focus_rule_id"] == "E2" for s in res["states"]))
        self.assertGreater(res["budget_used"], 0)


if __name__ == "__main__":
    unittest.main()
