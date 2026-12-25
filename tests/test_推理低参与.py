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


class TestBeamSearchV2Mechanisms(unittest.TestCase):
    """Beam Search v2 机制回归测试（纯离线，不访问任何外部服务）。"""

    def _edge(self, eid: str, tail: list[Atom], *, text: str = "推荐规则", negative: bool = False) -> Hyperedge:
        return Hyperedge(
            id=eid, recommendation_id=eid, guideline="G", section="S", cor="1", loe="A",
            tail=tail, head=Atom("rec", "eq", False if negative else True), text=text,
            kind="safety_exit" if negative else "treatment",
        )

    def _make_controller(self, edges: list[Hyperedge], nlp, *, use_beam=True, calls=4, width=3, depth=4):
        import json
        import tempfile
        from hgx.推理模块.推理控制 import VDH低参与控制器
        from hgx.消融实验.公共 import EvidenceItem

        td = tempfile.TemporaryDirectory()
        gpath = Path(td.name) / "graph.json"
        gpath.write_text(json.dumps({"hyperedges": [e.to_dict() for e in edges]}, ensure_ascii=False),
                         encoding="utf-8")
        items = [
            EvidenceItem(
                id=e.id, recommendation_id=e.recommendation_id, guideline="G", section="S",
                kind=e.kind, risk="high" if e.kind == "safety_exit" else "moderate",
                text=e.text, quote=e.text, tail_vars=tuple(a.var for a in e.tail),
                head_var="rec", head_value=e.head.value, negative=(e.kind == "safety_exit"),
            )
            for e in edges
        ]

        class _Store:
            graph_path_ = gpath
            graph_path = str(gpath)
            nlp = None

            def search(self, *args, **kwargs):
                return items

            def by_recommendation(self, rec_id):
                return []

            def evidence_packet(self, *args, **kwargs):
                return []

        controller = VDH低参与控制器(
            _Store(), nlp=nlp, enable_decision=True, max_decision_calls=calls,
            top_k=8, evidence_packet_k=0, use_beam=use_beam, beam_width=width,
            beam_depth=depth, beam_seed_candidates=width,
        )
        self.addCleanup(td.cleanup)
        return controller

    def test_lt_supported_override_keeps_T_and_no_shared_pollution(self):
        from hgx.推理模块.推理控制 import VDH低参与控制器
        ctl = object.__new__(VDH低参与控制器)
        e_lt = self._edge("E_LT", [Atom("lvef", "lt", 40), Atom("age", "gte", 60)])
        e_shared = self._edge("E_SHARED", [Atom("lvef", "gte", 35)])
        facts = {"age": 70}
        overrides = {"E_LT:0": "T"}

        st1, d1 = ctl._eval_edge_overridden(e_lt, facts, overrides)
        self.assertEqual(st1, "T")
        self.assertTrue(d1[0].get("inferred_by_beam"))
        # 病历事实不被伪造写入 lvef=40
        self.assertNotIn("lvef", facts)
        # 共享 lvef 变量的其它规则不被串扰，保持原求值 U
        st2, _ = ctl._eval_edge_overridden(e_shared, facts, overrides)
        self.assertEqual(st2, "U")

    def test_not_documented_branch_never_reasks_same_atom_on_branch(self):
        from types import SimpleNamespace
        from hgx.推理模块.光束搜索 import Jev光束搜索器
        from hgx.推理引擎 import eval_atom

        e1 = self._edge("R1", [Atom(f"v{i}", "eq", True) for i in range(4)])
        j = SimpleNamespace(edge=e1, rank=0, status="U", negative=False, action="recommend")

        def reval(edge, ov):
            details = []
            for idx, a in enumerate(edge.tail):
                key = f"{edge.id}:{idx}"
                details.append({"var": a.var, "status": ov.get(key, "U"), "atom_key": key})
            return "U", details

        def ask(atom, edge):
            return {"label": "not_documented", "confidence": 0.6,
                    "probabilities": {"supported": 0.25, "contradicted": 0.2, "not_documented": 0.55}}

        s = Jev光束搜索器(width=3, max_depth=4, max_decisions=8, seed_limit=2)
        res = s.搜索(
            candidates=[(0, None, e1)], initial_judged=[j], base_facts={},
            评估=lambda e, f: ("U", []), 判断=ask,
            应用=lambda f, a, o: dict(f), max_decisions=8, 重算=reval,
        )
        self.assertLessEqual(res["budget_used"], 8)
        all_states = res["states"] + res["pruned_states"]
        self.assertTrue(all_states)
        for st in all_states:
            keys = [b["atom_key"] for b in st["branch"]]
            self.assertEqual(len(keys), len(set(keys)), "同一条证明路径内重复询问了同一个原子")

    def test_low_prob_T_cannot_beat_high_prob_branch(self):
        from hgx.推理模块.光束搜索 import Jev光束搜索器, 光束状态

        s = Jev光束搜索器(width=3, max_depth=4, max_decisions=4)
        st_low_t = 光束状态(
            state_id=1, focus_rule_id="R", focus_rank=0, focus_status="T", focus_negative=False,
            focus_action="", facts={}, score=0.0, depth=1, edge_probs=[0.08], decision_count=1,
        )
        st_high_u = 光束状态(
            state_id=2, focus_rule_id="R", focus_rank=0, focus_status="U", focus_negative=False,
            focus_action="", facts={}, score=0.0, depth=1, edge_probs=[0.92], decision_count=1,
        )
        self.assertLess(s._score_state(st_low_t), s._score_state(st_high_u) - 0.2)

    def test_budget_reaches_deep_T_chain_not_stuck_at_layer_one(self):
        from types import SimpleNamespace
        from hgx.推理模块.光束搜索 import Jev光束搜索器
        from hgx.推理引擎 import eval_atom

        edges = [self._edge(f"R{r}", [Atom(f"c{r}_{k}", "eq", True) for k in range(3)]) for r in range(3)]
        judged = [SimpleNamespace(edge=e, rank=r, status="U", negative=False, action="recommend")
                  for r, e in enumerate(edges)]
        base = {"c0_0": True}

        def reval(edge, ov):
            details = []
            for idx, a in enumerate(edge.tail):
                key = f"{edge.id}:{idx}"
                st_val = ov.get(key) or eval_atom(a, base)
                details.append({"var": a.var, "status": st_val, "atom_key": key})
            sts = [d["status"] for d in details]
            s = "T" if all(x == "T" for x in sts) else ("F" if any(x == "F" for x in sts) else "U")
            return s, details

        def ask(atom, edge):
            return {"label": "supported", "confidence": 0.92,
                    "probabilities": {"supported": 0.92, "contradicted": 0.04, "not_documented": 0.04}}

        s = Jev光束搜索器(width=3, max_depth=4, max_decisions=4, seed_limit=3)
        res = s.搜索(
            candidates=[(i, None, e) for i, e in enumerate(edges)], initial_judged=judged,
            base_facts=base, 评估=lambda e, f: ("U", []), 判断=ask,
            应用=lambda f, a, o: dict(f), max_decisions=4, 重算=reval,
        )
        self.assertEqual(res["best"]["focus_status"], "T")
        self.assertGreaterEqual(len(res["best"]["branch"]), 2)

    def test_controller_promotes_verified_T_over_rank0_U_and_respects_noul_gate(self):
        e0 = self._edge("R0", [Atom("u_r0_a", "eq", True), Atom("u_r0_b", "eq", True)],
                        text="R0_TEXT 高排名但条件未记录规则")
        e1 = self._edge("R1", [Atom("cond_a", "eq", True), Atom("cond_b", "eq", True)],
                        text="R1_TEXT 可通过补证证实的正向规则")

        class _NLP:
            def __init__(self, noul_p: float) -> None:
                self.noul_p = noul_p
                self.noul_calls = 0
                self.score_calls = 0

            def decide(self, state, question, options):
                if "cond_a" in question or "cond_b" in question:
                    return {"label": "supported", "confidence": 0.93,
                            "probabilities": {"supported": 0.93, "contradicted": 0.04, "not_documented": 0.03}}
                return {"label": "not_documented", "confidence": 0.85,
                        "probabilities": {"supported": 0.08, "contradicted": 0.07, "not_documented": 0.85}}

            def noul(self, state, statement, instructions=""):
                self.noul_calls += 1
                if "R1_TEXT" in statement:
                    return self.noul_p
                return 0.25

            def score(self, state, rubric, instructions=""):
                self.score_calls += 1
                return {"score": 3.6, "confidence": 0.9}

        # 1) Noul 高置信通过：rank 0 保持 U，但 Beam 验证了 R1=T，应提升并触发 recommend
        nlp_ok = _NLP(0.88)
        ctl = self._make_controller([e0, e1], nlp_ok, use_beam=True, calls=4, width=3, depth=4)
        res = ctl.推理({"patient_facts": {}}, vignette="患者病历", question="是否应启动治疗？")
        self.assertEqual(res["decision"], "recommend")
        self.assertTrue(res["executable"])
        self.assertEqual(res["rule_ids"], ["R1"])
        self.assertGreater(nlp_ok.noul_calls, 0)
        self.assertGreater(nlp_ok.score_calls, 0)
        # 病历 facts 不被伪造写入 cond_a/cond_b
        self.assertNotIn("cond_a", res["facts"])
        self.assertNotIn("cond_b", res["facts"])
        # 入选规则 R1 的 trace 状态与 decision 一致（全 T）
        chosen_trace = [c for c in res["trace"]["candidate_rules"] if c["rule_id"] == "R1"][0]
        self.assertEqual(chosen_trace["status"], "T")
        self.assertTrue(any(d.get("inferred_by_beam") for d in chosen_trace["tail_details"]))

        # 2) Noul 认为模棱两可（0.45 < 0.6 阈值）：不乱放行补证假设，保持保守 abstain
        nlp_weak = _NLP(0.45)
        ctl_weak = self._make_controller([e0, e1], nlp_weak, use_beam=True, calls=4, width=3, depth=4)
        res_weak = ctl_weak.推理({"patient_facts": {}}, vignette="患者病历", question="是否应启动治疗？")
        self.assertEqual(res_weak["decision"], "abstain")
        self.assertFalse(res_weak["executable"])

        # 3) Greedy 对照路径完全不变：对 R0 的 not_documented 触发 break，不推进到 R1，结果仍 abstain
        nlp_greedy = _NLP(0.88)
        ctl_g = self._make_controller([e0, e1], nlp_greedy, use_beam=False, calls=4)
        res_g = ctl_g.推理({"patient_facts": {}}, vignette="患者病历", question="是否应启动治疗？")
        self.assertEqual(res_g["decision"], "abstain")
        self.assertEqual(nlp_greedy.noul_calls, 0)
        self.assertIsNone(res_g["beam"])


if __name__ == "__main__":
    unittest.main()
