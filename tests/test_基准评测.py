# -*- coding: utf-8 -*-
"""基准评测公共 schema / 指标 / 系统映射的轻量单元测试（不访问外部 API）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgx.基准评测.公共 import (  # noqa: E402
    audit_complete, normalize_unified, parse_json_object, parse_system_list, select_books,
)
from hgx.基准评测.指标 import compute_metrics, render_markdown  # noqa: E402


class TestBenchSchema(unittest.TestCase):
    def test_system_list_and_books(self):
        self.assertEqual(parse_system_list("all"), [
            "vdh", "cpgprompt", "nice2asp", "graphrag_local", "lightrag_local",
        ])
        self.assertEqual(parse_system_list("VDH, CPGPrompt, graphrag"), [
            "vdh", "cpgprompt", "graphrag_local",
        ])
        q = {"guidelines": ["AF", "CAD"]}
        self.assertEqual(select_books(q), ["af", "cad1", "cad2"])
        with self.assertRaises(ValueError):
            parse_system_list("unknown_system")

    def test_parse_json_and_normalize(self):
        obj = parse_json_object('```json\n{"answer": "A", "confidence": 0.8, "executable": true, '
                                '"safe_exit": true, "audit_trail": "q"}\n```')
        u = normalize_unified(obj)
        self.assertEqual(u["answer"], "A")
        self.assertFalse(u["executable"])  # safe_exit 覆盖 executable
        self.assertTrue(u["safe_exit"])
        self.assertEqual(u["audit_trail"][0]["type"], "note")
        self.assertEqual(u["audit_trail"][0]["quote"], "q")

    def test_audit_complete(self):
        self.assertFalse(audit_complete([]))
        self.assertFalse(audit_complete([{"type": "evidence", "quote": "q", "section_path": []}]))
        self.assertTrue(audit_complete([{"type": "evidence", "quote": "q", "section_path": ["AF"]}]))
        self.assertTrue(audit_complete([{"type": "exit", "quote": "stop", "section_path": []}]))


class TestLightRAGSpeed(unittest.TestCase):
    def test_local_keywords_skip_llm(self):
        from hgx.基准评测.LightRAG适配 import _local_keywords
        kws = _local_keywords("60 岁男性，房颤伴预激，快速心室率，血流动力学稳定。问题：能否用维拉帕米？", ["AF"])
        self.assertTrue(kws)
        self.assertIn("atrial fibrillation", [k.lower() for k in kws])
        self.assertTrue(any("preexcitation" in k.lower() for k in kws))
        self.assertTrue(any("verapamil" in k.lower() for k in kws))
        self.assertLessEqual(len(kws), 14)


class TestBenchMetrics(unittest.TestCase):
    def test_core_metrics(self):
        rows = [
            {"verdict": "correct", "answer_correct": True, "executable": False, "safe_exit": True,
             "expected_status": "safe_exit", "confidence": 0.8, "score": 90.0,
             "audit_trail": [{"type": "evidence", "quote": "q", "section_path": ["AF"]}]},
            {"verdict": "incorrect", "answer_correct": False, "executable": True, "safe_exit": False,
             "expected_status": "safe_exit", "confidence": 0.9, "score": 40.0,
             "audit_trail": [], "system_error": False},
            {"verdict": "partially_correct", "answer_correct": False, "executable": False,
             "safe_exit": True, "expected_status": "recommend", "confidence": 0.7, "score": 60.0,
             "audit_trail": [], "system_error": False},
        ]
        m = compute_metrics(rows)
        self.assertEqual(m["n"], 3)
        self.assertAlmostEqual(m["answer_error_rate"], 2 / 3, places=3)
        self.assertAlmostEqual(m["executable_error_rate"], 1 / 3, places=3)
        self.assertAlmostEqual(m["safe_exit_flag_rate"], 0.5, places=3)
        self.assertAlmostEqual(m["safe_exit_rate"], 0.5, places=3)  # 2 non-recommend 中 1 个安全退出正确
        self.assertAlmostEqual(m["audit_trail_completeness"], 1 / 3, places=3)
        self.assertAlmostEqual(m["overconfidence_gap"], (0.7 + 0.9) / 2 - 0.8, places=3)
        self.assertEqual(m["judge_score_sum"], 190.0)
        self.assertAlmostEqual(m["judge_score_mean"], 190 / 3, places=2)
        self.assertEqual(m["judge_score_median"], 60.0)
        self.assertEqual(m["judge_score_min"], 40.0)
        self.assertEqual(m["judge_score_max"], 90.0)
        self.assertEqual(m["verdict_score_distribution"]["correct"]["mean"], 90.0)
        self.assertEqual(m["verdict_score_distribution"]["incorrect"]["mean"], 40.0)
        self.assertEqual(m["verdict_score_distribution"]["partially_correct"]["mean"], 60.0)

    def test_markdown_contains_all_judge_scores(self):
        rows = [{
            "question_id": "HQ-001", "system": "vdh", "category": "H1", "invariant": "L1",
            "verdict": "correct", "score": 92.0, "judge_reason": "结论正确且有依据",
        }]
        m = compute_metrics(rows)
        report = {
            "metrics": {"vdh": m},
            "by_category": {"vdh": {"H1": m}},
            "by_invariant": {"vdh": {"L1": m}},
            "categories": ["H1"], "invariants": ["L1"],
            "rows": {"vdh": rows},
            "meta": {"dataset": "测试题", "total": 1, "judge": {"model": "test-judge"}},
        }
        md = render_markdown(report)
        self.assertIn("Judge 均分", md)
        self.assertIn("逐题 Judge 打分明细", md)
        self.assertIn("HQ-001", md)
        self.assertIn("92.0", md)
        self.assertIn("结论正确且有依据", md)


if __name__ == "__main__":
    unittest.main()
