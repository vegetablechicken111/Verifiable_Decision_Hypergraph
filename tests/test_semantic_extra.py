"""Additional tests: verify integration, status machine, exports and UMLS matching."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgx import semantic, verify  # noqa: E402
from hgx.schema import Atom, Hyperedge  # noqa: E402


def make_edge(rid="T-1", head_var="oac_recommended", head_val=True, tails=None, text=None):
    text = text or "In adults with AF and CKD, anticoagulation is recommended."
    tails = tails or [{"var": "af_present", "value": True}, {"var": "ckd", "value": True}]
    return Hyperedge.from_dict({
        "id": rid,
        "recommendation_id": rid,
        "guideline": "AF",
        "origin": "guideline",
        "text": text,
        "tail": [
            {"var": t["var"], "op": "eq", "value": t["value"], "quote": t["var"],
             "quote_start": 0, "quote_end": len(t["var"])}
            for t in tails
        ],
        "head": {"var": head_var, "op": "eq", "value": head_val, "quote": head_var,
                 "quote_start": 0, "quote_end": len(head_var)},
    })


class TestStatusMachine(unittest.TestCase):
    def setUp(self):
        self.cfg = semantic.SemanticConfig()

    def test_pass_requires_offset_and_entail(self):
        st = semantic.atom_status({"var": "af_present", "offset_hit": True, "entail": 0.9}, self.cfg)
        self.assertEqual(st, "pass")

    def test_low_entail_rejects(self):
        st = semantic.atom_status({"var": "af_present", "offset_hit": True, "entail": 0.02}, self.cfg)
        self.assertEqual(st, "reject")

    def test_paraphrase_needs_concept(self):
        ok = semantic.atom_status({"var": "x_y", "offset_hit": False, "entail": 0.9, "concept": "af_present"}, self.cfg)
        bad = semantic.atom_status({"var": "x_y", "offset_hit": False, "entail": 0.9, "concept": None}, self.cfg)
        self.assertEqual(ok, "pass_paraphrase")
        self.assertNotEqual(bad, "pass_paraphrase")

    def test_generic_var_is_lexical(self):
        st = semantic.atom_status({"var": "gdmt", "offset_hit": True, "entail": 0.0}, self.cfg)
        self.assertEqual(st, "pass")


class TestApplyStatusAndExport(unittest.TestCase):
    def test_counts_and_basis(self):
        payload = {"rules": {"r1": {"anchor": [
            {"var": "af_present", "offset_hit": True, "entail": 0.9},
            {"var": "gdmt", "offset_hit": True, "entail": 0.0},
        ]}}}
        out = semantic.apply_status(payload)
        self.assertEqual(out["status_counts"]["pass"], 2)
        self.assertEqual(out["basis_counts"]["lexical"], 1)

    def test_export_review(self):
        payload = {"rules": {"r1": {"anchor": [
            {"var": "a", "status": "review", "entail": 0.6},
            {"var": "b", "status": "reject", "entail": 0.1},
        ]}}}
        with tempfile.TemporaryDirectory() as tmp:
            stats = semantic.export_review(payload, tmp)
            self.assertEqual(stats, {"review": 1, "rejected": 1})
            self.assertTrue((Path(tmp) / "needs_review.jsonl").exists())


class TestUmls(unittest.TestCase):
    UMLS = {"atrial fibrillation": {"cui": "C0004238", "name": "Atrial Fibrillation", "types": ["T047"]}}

    def test_exact_match(self):
        self.assertEqual(semantic.mention_to_cui("atrial fibrillation", self.UMLS), "C0004238")

    def test_suffix_stripped(self):
        self.assertEqual(semantic.mention_to_cui("atrial_fibrillation_present", self.UMLS), "C0004238")

    def test_no_ngram_window(self):
        # 不允许从长句里抠子串，否则会制造假链接
        self.assertIsNone(semantic.mention_to_cui("patients with atrial fibrillation", self.UMLS))

    def test_empty_map(self):
        self.assertIsNone(semantic.mention_to_cui("atrial fibrillation", {}))


class TestVerifyIntegration(unittest.TestCase):
    def test_check_semantic_counts(self):
        edge = make_edge()
        sem = {"rules": {edge.id: {"anchor": [
            {"var": "af_present", "status": "pass", "basis": "semantic", "cui": "C0004238"},
            {"var": "ckd", "status": "reject", "basis": "semantic"},
        ]}}}
        block = verify.check_semantic([edge], sem)
        self.assertIsNotNone(block)
        self.assertEqual(block["rules"], 1)
        self.assertEqual(block["rules_closed"], 0)  # 有一个 reject
        self.assertEqual(block["atoms_with_cui"], 1)
        self.assertEqual(block["atom_status"]["pass"], 1)

    def test_check_semantic_without_data(self):
        self.assertIsNone(verify.check_semantic([make_edge()], None))

    def test_decision_conflict_detected(self):
        a = make_edge("A", head_var="oac_recommended", head_val=True,
                      tails=[{"var": "af_present", "value": True}, {"var": "ckd", "value": True}],
                      text="In adults with AF and CKD, anticoagulation is recommended.")
        b = make_edge("B", head_var="oac_recommended", head_val=False,
                      tails=[{"var": "af_present", "value": True}, {"var": "ckd", "value": True}],
                      text="In adults with AF and CKD, anticoagulation is not recommended because of bleeding.")
        res = verify.check_conflicts_decision([a, b])
        self.assertEqual(res["pairs"], 1)
        self.assertEqual(res["conflicts"], 1)

    def test_generic_head_not_conflict(self):
        a = make_edge("A", head_var="lifestyle", head_val=True, tails=[{"var": "ccd_present", "value": True}])
        b = make_edge("B", head_var="lifestyle", head_val=False, tails=[{"var": "ccd_present", "value": True}])
        res = verify.check_conflicts_decision([a, b])
        self.assertEqual(res["conflicts"], 0)
        self.assertIn("generic_head", res["by_reason"])


if __name__ == "__main__":
    unittest.main()

class TestDefaultsMatchCalibration(unittest.TestCase):
    def test_default_threshold_matches_calibration(self):
        cal = ROOT / 'out' / 'calibration.json'
        if not cal.exists():
            self.skipTest('out/calibration.json not present')
        data = json.loads(cal.read_text(encoding='utf-8'))
        thr = data['tasks']['entail']['threshold_on_raw_balanced']['threshold']
        self.assertAlmostEqual(semantic.SemanticConfig().tau_entail, thr, places=3)

    def test_nli_model_default_is_minilm(self):
        self.assertIn('MiniLM', semantic.SemanticConfig().nli_model)

class TestCuiCandidates(unittest.TestCase):
    def test_abbreviation_expansion_preferred_over_raw(self):
        umls = {"ccd": {"cui": "WRONG"}, "chronic coronary disease": {"cui": "RIGHT"}}
        abbr = {"ccd": "chronic coronary disease"}
        atom = {"var": "ccd_present", "quote": "patients with CCD"}
        self.assertEqual(semantic._cui_for(atom, umls, abbr), "RIGHT")

    def test_stopword_not_linked(self):
        umls = {"setting": {"cui": "X"}}
        self.assertIsNone(semantic._cui_for({"var": "setting", "quote": ""}, umls, {}))

    def test_suffix_stripped_and_expanded(self):
        umls = {"left ventricular ejection fraction": {"cui": "C0428772"}}
        abbr = {"lvef": "left ventricular ejection fraction"}
        self.assertEqual(semantic._cui_for({"var": "lvef", "quote": ""}, umls, abbr), "C0428772")

class TestShortQuoteStatus(unittest.TestCase):
    def test_short_quote_high_entail_passes(self):
        cfg = semantic.SemanticConfig()
        st = semantic.atom_status({"var": "hf_type", "offset_hit": True, "entail": 0.8,
                                   "quote_words": 1}, cfg)
        self.assertEqual(st, "pass")

    def test_short_quote_low_entail_reviews(self):
        cfg = semantic.SemanticConfig()
        st = semantic.atom_status({"var": "hf_type", "offset_hit": True, "entail": 0.02,
                                   "quote_words": 1}, cfg)
        self.assertEqual(st, "review")
