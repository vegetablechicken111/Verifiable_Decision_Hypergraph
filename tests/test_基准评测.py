# -*- coding: utf-8 -*-
"""基准评测公共 schema / 指标 / 系统映射的轻量单元测试（不访问外部 API）。"""
from __future__ import annotations

import json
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
            "hypergraphrag", "naive_rag",
        ])
        self.assertEqual(parse_system_list("VDH, CPGPrompt, graphrag"), [
            "vdh", "cpgprompt", "graphrag_local",
        ])
        self.assertEqual(parse_system_list("hypergraphrag_local, hgr"), [
            "hypergraphrag",
        ])
        self.assertEqual(parse_system_list("naiverag, naive_rag"), [
            "naive_rag",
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


class TestHyperGraphRAGBasics(unittest.TestCase):
    def test_judge_loader_reads_graphml(self):
        import tempfile
        import networkx as nx
        from hgx.裁判评测 import load_hypergraphrag

        with tempfile.TemporaryDirectory() as tmp:
            book_dir = Path(tmp) / "hypergraphrag" / "htn"
            book_dir.mkdir(parents=True)
            g = nx.Graph()
            hyper_name = "<hyperedge>Hypertension treatment recommendation high blood pressure"
            g.add_node(hyper_name, role="hyperedge", weight=1.0, source_id="chunk-1")
            g.add_node(
                "HYPERTENSION", role="entity", entity_type="DISEASE",
                description="High blood pressure", source_id="chunk-1",
            )
            g.add_edge(hyper_name, "HYPERTENSION", weight=1.0, source_id="chunk-1")
            nx.write_graphml(g, book_dir / "graph_chunk_entity_relation.graphml")
            recs = [{
                "id": "HTN-R001", "guideline_short": "HTN",
                "text": "Hypertension treatment recommendation high blood pressure",
            }]
            system = load_hypergraphrag(Path(tmp), recs)
        self.assertIn("HTN-R001", system.units)
        unit = system.units["HTN-R001"][0]
        self.assertEqual(unit.origin, "hypergraphrag")
        self.assertIn("HyperGraphRAG", unit.uid)

    def test_build_book_specs_resolve_five_inputs(self):
        from 构建HyperGraphRAG import BOOK_SPECS, find_guideline_md

        seen = set()
        for book, (folder, pattern) in BOOK_SPECS.items():
            p = find_guideline_md(folder, pattern)
            self.assertTrue(p.exists(), book)
            self.assertNotIn(str(p), seen, f"{book} 与其它 book 解析到同一个文件")
            seen.add(str(p))
        self.assertEqual(len(seen), 5)

    def test_naiverag_book_specs_resolve_five_inputs(self):
        from 构建NaiveRAG import BOOK_SPECS, find_guideline_md

        seen = set()
        for book, (folder, pattern) in BOOK_SPECS.items():
            p = find_guideline_md(folder, pattern)
            self.assertTrue(p.exists(), book)
            self.assertNotIn(str(p), seen, f"{book} 与其它 book 解析到同一个文件")
            seen.add(str(p))
        self.assertEqual(len(seen), 5)


class TestLightRAGSpeed(unittest.TestCase):
    def test_bench_judge_dual_endpoints(self):
        from hgx.基准评测.模型 import UnslothJudge

        j = UnslothJudge(provider="dual", use_cache=False)
        st = j.stats()
        self.assertEqual(st["provider"], "dual")
        names = {ep["name"] for ep in st["endpoints"]}
        self.assertTrue({"local", "remote"} <= names)
        self.assertEqual(st["reasoning_effort"], "none")
        self.assertFalse(st["thinking"])
        self.assertTrue(all(ep.get("workers", 0) >= 1 for ep in st["endpoints"]))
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


class TestBenchEvalReuseNoOverwrite(unittest.TestCase):
    def _row(self, qid: str, answer: str, *, verdict: str, score: float) -> dict:
        return {
            "question_id": qid,
            "system": "ablation_old",
            "category": "H1",
            "invariant": "L1",
            "expected_status": "recommend",
            "question": "q",
            "gold_answer": "g",
            "answer": answer,
            "confidence": 0.8,
            "executable": True,
            "safe_exit": False,
            "audit_trail": [{"type": "evidence", "quote": "quote", "section_path": ["G", "S"]}],
            "verdict": verdict,
            "score": score,
            "judge_reason": "ok",
            "answer_correct": verdict == "correct",
            "system_error": False,
            "audit_complete": True,
            "executable_error": verdict != "correct",
            "safe_exit_flag": False,
            "safe_exit_success": False,
            "elapsed_seconds": 0.0,
        }

    def test_partial_reuse_skips_error_row_and_changed_answer(self):
        import tempfile
        from hgx.基准评测.评测入口 import _find_reusable_rows_partial

        questions = [{"id": "HQ-001"}, {"id": "HQ-002"}]
        predictions = {
            "HQ-001": {"answer": "A1", "executable": True, "safe_exit": False},
            "HQ-002": {"answer": "A2", "executable": False, "safe_exit": True},
        }
        report = {
            "rows": {
                "ablation_x": [
                    self._row("HQ-001", "A1", verdict="correct", score=90.0),
                    self._row("HQ-002", "A2", verdict="error", score=0.0),
                ]
            }
        }
        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "out" / "消融实验"
            pred_dir.mkdir(parents=True)
            (pred_dir / "评测报告.json").write_text(json.dumps(report), encoding="utf-8")
            reusable, source, n = _find_reusable_rows_partial(
                "ablation_x", pred_dir, questions, predictions, {}
            )
            self.assertEqual(n, 1)
            self.assertEqual(list(reusable.keys()), ["HQ-001"])
            self.assertEqual(source.parent.name, "消融实验")

            # 答案与预测不一致的题不复用
            changed = {**predictions, "HQ-001": {**predictions["HQ-001"], "answer": "changed"}}
            reusable2, source2, n2 = _find_reusable_rows_partial(
                "ablation_x", pred_dir, questions, changed, {}
            )
            self.assertEqual(n2, 0)
            self.assertEqual(reusable2, {})
            self.assertIsNone(source2)

    def test_main_preserves_other_systems_in_report(self):
        import tempfile
        from unittest.mock import patch
        from hgx.基准评测 import 评测入口

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_dir = root / "out" / "消融实验"
            pred_dir.mkdir(parents=True)
            dataset = root / "pilot.json"
            dataset.write_text(json.dumps({
                "meta": {"name": "test"},
                "questions": [{
                    "id": "HQ-001", "category": "H1", "invariant": "L1",
                    "question": "是否启动降压药？", "gold_answer": "是",
                    "gold_status": "recommend",
                }],
            }, ensure_ascii=False), encoding="utf-8")
            for sys_id, answer in (
                ("ablation_keyword_symbolic", "旧系统答案"),
                ("ablation_greedy_decode", "新系统答案"),
            ):
                (pred_dir / f"推理_{sys_id}.jsonl").write_text(json.dumps({
                    "question_id": "HQ-001", "system": sys_id, "category": "H1",
                    "invariant": "L1", "answer": answer, "confidence": 0.8,
                    "executable": True, "safe_exit": False, "audit_trail": [],
                }, ensure_ascii=False) + "\n", encoding="utf-8")

            old_row = self._row("HQ-001", "旧系统答案", verdict="correct", score=90.0)
            old_row["system"] = "ablation_keyword_symbolic"
            old_report = {
                "meta": {"judge": {"calls": 1, "errors": 0}},
                "metrics": {"ablation_keyword_symbolic": compute_metrics([old_row])},
                "rows": {"ablation_keyword_symbolic": [old_row]},
            }
            out_json = pred_dir / "评测报告.json"
            out_json.write_text(json.dumps(old_report, ensure_ascii=False), encoding="utf-8")

            class _FakeJudge:
                def __init__(self, *a, **kw):
                    self.calls = 0

                def judge(self, question, gold_answer, answer):
                    self.calls += 1
                    return {"verdict": "partially_correct", "score": 60.0, "reason": "ok"}

                def stats(self):
                    return {
                        "calls": self.calls, "errors": 0,
                        "endpoint_calls": {}, "llm_usage": {},
                    }

            with patch.object(评测入口, "UnslothJudge", _FakeJudge):
                rc = 评测入口.main([
                    "--input", str(dataset),
                    "--pred-dir", str(pred_dir),
                    "--systems", "ablation_greedy_decode",
                    "--judge", "llm",
                    "--judge-workers", "1",
                ])
            self.assertEqual(rc, 0)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            # 旧系统评分必须保留，新系统追加，不能只写本轮系统
            self.assertEqual(
                list(report["rows"].keys()),
                ["ablation_keyword_symbolic", "ablation_greedy_decode"],
            )
            self.assertEqual(
                list(report["metrics"].keys()),
                ["ablation_keyword_symbolic", "ablation_greedy_decode"],
            )
            self.assertEqual(report["rows"]["ablation_keyword_symbolic"][0]["verdict"], "correct")
            self.assertEqual(report["rows"]["ablation_greedy_decode"][0]["verdict"], "partially_correct")
            self.assertIn("ablation_keyword_symbolic", report["meta"]["prediction_meta"]["kept_previous_systems"])


class TestBenchEvalInputResolution(unittest.TestCase):
    def test_resolve_input_from_run_meta(self):
        import json
        import tempfile
        from hgx.基准评测.评测入口 import _resolve_input_path

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_dir = root / "out" / "消融实验"
            pred_dir.mkdir(parents=True)
            dataset = root / "data" / "疑难评测pilot_1000题.json"
            dataset.parent.mkdir(parents=True)
            dataset.write_text(json.dumps({"questions": [{"id": "HQ-001"}]}), encoding="utf-8")
            (pred_dir / "运行元信息.json").write_text(
                json.dumps({"input": str(dataset)}), encoding="utf-8"
            )
            path, source = _resolve_input_path(pred_dir, None)
            self.assertEqual(path, dataset.resolve())
            self.assertEqual(source, "运行元信息.json")

    def test_resolve_input_by_prediction_ids_prefers_1000(self):
        import json
        import tempfile
        from hgx.基准评测.评测入口 import _resolve_input_path

        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "out" / "消融实验"
            pred_dir.mkdir(parents=True)
            (pred_dir / "推理_ablation_retrieval_rerank.jsonl").write_text(
                "\n".join(json.dumps({"question_id": qid}) for qid in ("HQ-001", "HQ-500", "HQ-1000"))
                + "\n",
                encoding="utf-8",
            )
            path, source = _resolve_input_path(pred_dir, None)
            self.assertEqual(path.name, "疑难评测pilot_1000题.json")
            self.assertEqual(source, "按预测题号自动匹配")

    def test_reuse_existing_scored_rows_when_predictions_match(self):
        import json
        import tempfile
        from hgx.基准评测.评测入口 import _find_reusable_system_rows

        questions = [{"id": "HQ-001"}, {"id": "HQ-002"}]
        predictions = {
            "HQ-001": {"answer": "A1", "executable": True, "safe_exit": False},
            "HQ-002": {"answer": "A2", "executable": False, "safe_exit": True},
        }
        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "out" / "消融实验"
            pred_dir.mkdir(parents=True)
            formal = Path(td) / "out" / "基准1000"
            formal.mkdir(parents=True)
            report = {
                "rows": {
                    "vdh": [
                        {"question_id": "HQ-001", "answer": "A1", "executable": True,
                         "safe_exit": False, "verdict": "correct", "score": 90.0},
                        {"question_id": "HQ-002", "answer": "A2", "executable": False,
                         "safe_exit": True, "verdict": "partially_correct", "score": 60.0},
                    ]
                }
            }
            (formal / "评测报告.json").write_text(json.dumps(report), encoding="utf-8")
            rows, source = _find_reusable_system_rows("vdh", pred_dir, questions, predictions, {})
            self.assertIsNotNone(rows)
            self.assertEqual(len(rows), 2)
            self.assertEqual(source.parent.name, "基准1000")

            changed = {**predictions, "HQ-001": {**predictions["HQ-001"], "answer": "changed"}}
            rows, source = _find_reusable_system_rows("vdh", pred_dir, questions, changed, {})
            self.assertIsNone(rows)
            self.assertIsNone(source)

            report["rows"]["vdh"][0]["verdict"] = "error"
            (formal / "评测报告.json").write_text(json.dumps(report), encoding="utf-8")
            rows, source = _find_reusable_system_rows("vdh", pred_dir, questions, predictions, {})
            self.assertIsNone(rows)
            self.assertIsNone(source)

    def test_resolve_missing_vdh_prediction_from_sibling_dir(self):
        import json
        import tempfile
        from hgx.基准评测.评测入口 import _resolve_prediction_path

        questions = [{"id": "HQ-001"}, {"id": "HQ-500"}, {"id": "HQ-1000"}]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "out"
            pred_dir = root / "消融实验"
            pred_dir.mkdir(parents=True)
            for name, ids in (
                ("基准200", ("HQ-001",)),
                ("基准1000", ("HQ-001", "HQ-500", "HQ-1000")),
            ):
                d = root / name
                d.mkdir(parents=True)
                (d / "推理_vdh.jsonl").write_text(
                    "\n".join(json.dumps({"question_id": qid}) for qid in ids) + "\n",
                    encoding="utf-8",
                )
            path, source = _resolve_prediction_path("vdh", pred_dir, questions)
            self.assertIsNotNone(path)
            self.assertEqual(source, "fallback")
            self.assertEqual(path.parent.name, "基准1000")


if __name__ == "__main__":
    unittest.main()
