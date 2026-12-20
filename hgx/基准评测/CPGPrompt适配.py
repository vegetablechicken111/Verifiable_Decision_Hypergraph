# -*- coding: utf-8 -*-
"""基准评测适配器：CPGPrompt 独立决策树遍历（讯飞 spark 判节点 Yes/No）。"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from .公共 import CPG_ROOT, error_row, make_row, select_cpg_guideline
from .模型 import XunfeiClient


_CPG_TRANSLATOR_SYSTEM = """你是 CPGPrompt 决策树的出口翻译器。决策树遍历已经完成并冻结结论（executable / safe_exit / confidence）；你的唯一任务是把叶子动作文本与遍历步骤翻译成清晰、自然的中文临床回答，不得改变或重新判断冻结结论。
要求：
1. 只能依据患者病历、决策树叶子文本、遍历步骤和冻结结论；不得引入决策树之外的诊断、药物、剂量或建议，不得把未记录信息当作否定。
2. 若 executable == true：直接回答原问题，说明决策树给出的可执行结论及关键路径依据；不要把全部节点逐条罗列。
3. 若 safe_exit == true：明确说明决策树未到达可执行叶子/存在循环/达到步数上限/需转诊，给出保守安全退出表述，不要编造可执行处方。
4. 叶子文本可能是英文动作短语，请译成规范中文临床术语；可保留关键英文术语在括号内。
5. 只输出严格 JSON object：{"answer": "中文回答"}，不要 Markdown 围栏或其他字段。
"""


class CPGPrompt适配器:
    system = "cpgprompt"

    def __init__(
        self,
        *,
        workers: int = 4,
        client: XunfeiClient | None = None,
        on_result: Callable[[dict], None] | None = None,
        trees_path: str | Path | None = None,
        max_steps: int = 80,
        rephrase: bool = False,
        max_tokens: int = 4096,
        translate: bool = True,
        translate_max_tokens: int = 4096,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.client = client or XunfeiClient()
        self.on_result = on_result
        self.max_steps = max(1, int(max_steps))
        self.rephrase = bool(rephrase)
        self.max_tokens = int(max_tokens)
        self.translate_enabled = bool(translate)
        self.translate_max_tokens = max(256, int(translate_max_tokens))
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._translate_stats = {"calls": 0, "ok": 0, "failed": 0, "seconds": 0.0}
        path = Path(trees_path) if trees_path else (CPG_ROOT / "cardiovascular_decision_trees.json")
        raw = json.loads(path.read_text(encoding="utf-8"))
        trees_obj = raw.get("trees") if isinstance(raw, dict) else None
        if not isinstance(trees_obj, dict):
            raise RuntimeError(f"CPGPrompt 决策树缺少 trees 字段：{path}")
        self.trees = trees_obj
        self.trees_path = str(path)

    def _chat(self, system: str, user: str, max_tokens: int | None = None) -> str:
        return self.client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens or self.max_tokens,
        )

    def _rephrase(self, question: str) -> str:
        if not self.rephrase:
            return question
        try:
            q = self._chat(
                "You are an assistant specialized in improving and rephrasing questions to make them grammatically correct and easy to understand.",
                f"Please rephrase the following question: '{question}'",
                max_tokens=self.max_tokens,
            )
            return q.strip() or question
        except Exception:
            return question

    def _ask_yes_no(self, patient_text: str, condition_question: str) -> str:
        prompt = (
            "根据患者病历判断以下条件是否成立。只回答 Yes 或 No，不要解释。\n\n"
            f"患者信息：\n{patient_text}\n\n"
            f"判断条件：{condition_question}"
        )
        text = self._chat(
            "你是临床决策树节点判断器。只依据患者信息严格回答 Yes 或 No。",
            prompt,
            max_tokens=self.max_tokens,
        )
        s = str(text).strip().lower()
        if re.search(r"\bno\b|否|不是|没有", s) and not re.search(r"\byes\b|是", s):
            return "no"
        if re.search(r"\byes\b|是|true", s):
            return "yes"
        if "no" in s:
            return "no"
        if s.startswith("y"):
            return "yes"
        if s.startswith("n"):
            return "no"
        return "no"

    def _traverse(self, tree_json: dict, patient_text: str) -> tuple[str, list[str], list[dict]]:
        nodes = tree_json.get("nodes") or []
        if not nodes:
            return "End of Decision Tree", ["empty decision tree"], []
        by_name = {str(n.get("name")): n for n in nodes}
        current = nodes[0]
        steps: list[str] = []
        audit: list[dict] = []
        seen: set[str] = set()
        for _ in range(self.max_steps):
            name = str(current.get("name") or "")
            if name in seen:
                steps.append(f"Cycle detected at node: {name}")
                audit.append({"type": "guard", "quote": f"Cycle detected at node: {name}", "section_path": []})
                return "End of Decision Tree", steps, audit
            seen.add(name)
            steps.append(f"Checking: {name}")
            audit.append({"type": "tree_step", "quote": f"Checking: {name}", "section_path": []})
            criteria = current.get("criteria") or []
            min_criteria = int(current.get("min_criteria") or 1)
            if criteria:
                yes_count = 0
                next_name: str | None = None
                for cond in criteria:
                    q = self._rephrase(f"Does the patient have {cond}?")
                    resp = self._ask_yes_no(patient_text, q)
                    steps.append(f"{q} -> {resp}")
                    audit.append({"type": "tree_step", "quote": f"{q} -> {resp}", "section_path": []})
                    if resp == "yes":
                        yes_count += 1
                    if yes_count >= min_criteria:
                        next_name = str(current.get("yes_action") or "End of Decision Tree")
                        break
                if next_name is None:
                    next_name = str(current.get("no_node") or "End of Decision Tree")
            else:
                q = self._rephrase(f"Does the patient have {current.get('name')}?")
                resp = self._ask_yes_no(patient_text, q)
                steps.append(f"{q} -> {resp}")
                audit.append({"type": "tree_step", "quote": f"{q} -> {resp}", "section_path": []})
                next_name = str((current.get("yes_action") if resp == "yes" else current.get("no_node"))
                                or "End of Decision Tree")
            if next_name in {"", "End of Decision Tree"} or next_name.startswith("Refer to"):
                steps.append(f"Diagnosis complete: {next_name}")
                audit.append({"type": "exit", "quote": f"Diagnosis complete: {next_name}", "section_path": []})
                return next_name, steps, audit
            nxt = by_name.get(next_name)
            if nxt is None:
                # 叶子动作文本（非 Node 名）即诊断；若明显是缺失节点则视作未到叶子
                if re.match(r"^(Node|node|Next node)\b", next_name):
                    steps.append(f"Next node not found: {next_name}")
                    return "End of Decision Tree", steps, audit
                steps.append(f"Leaf action: {next_name}")
                audit.append({"type": "leaf", "quote": next_name, "section_path": []})
                return next_name, steps, audit
            current = nxt
        steps.append("max traversal steps reached")
        return "End of Decision Tree", steps, audit

    def _translate_answer(
        self,
        *,
        question: str,
        vignette: str,
        guideline: str,
        diagnosis: str,
        steps: list[str],
        executable: bool,
        safe_exit: bool,
        confidence: float,
        base_answer: str,
    ) -> tuple[str, str]:
        """只把决策树叶子文本/遍历步骤翻成自然中文；不改 executable/safe_exit/confidence。"""
        if not self.translate_enabled or not steps:
            return base_answer, ""
        meta = {
            "question": str(question or ""),
            "patient_vignette": str(vignette or "")[:2200],
            "guideline": str(guideline or ""),
            "tree_leaf": str(diagnosis or ""),
            "traversal_steps": steps[:40],
            "frozen": {
                "executable": bool(executable),
                "safe_exit": bool(safe_exit),
                "confidence": float(confidence),
            },
            "deterministic_answer": str(base_answer or "")[:1200],
        }
        user = (
            "请把下面的 CPGPrompt 决策树结论翻译成自然中文回答，只输出严格 JSON {\"answer\":\"...\"}：\n"
            + json.dumps(meta, ensure_ascii=False, indent=1)
        )
        t0 = time.time()
        with self._stats_lock:
            self._translate_stats["calls"] += 1
        try:
            obj = self.client.chat_json(
                _CPG_TRANSLATOR_SYSTEM,
                user,
                max_tokens=self.translate_max_tokens,
                retries=2,
            )
            ans = str(obj.get("answer") or "").strip()
            if not ans:
                raise ValueError("翻译器返回空 answer")
            with self._stats_lock:
                self._translate_stats["ok"] += 1
                self._translate_stats["seconds"] += round(time.time() - t0, 3)
            return ans[:4000], ""
        except Exception as exc:  # noqa: BLE001
            with self._stats_lock:
                self._translate_stats["failed"] += 1
                self._translate_stats["seconds"] += round(time.time() - t0, 3)
            return base_answer, f"cpg_translate_failed: {type(exc).__name__}: {exc}"[:300]

    def stats(self) -> dict:
        with self._stats_lock:
            return {
                "translate_enabled": self.translate_enabled,
                "translate_max_tokens": self.translate_max_tokens,
                "translate": dict(self._translate_stats),
            }

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        try:
            guideline = select_cpg_guideline(q)
            tree = self.trees.get(guideline)
            if not tree:
                return make_row(
                    self.system, q,
                    {"answer": f"CPGPrompt 缺少 {guideline} 决策树", "confidence": 0.0,
                     "executable": False, "safe_exit": True, "audit_trail": []},
                    elapsed=time.time() - t0, extra={"guideline": guideline}, error=f"missing_tree:{guideline}",
                )
            diagnosis, steps, audit = self._traverse(tree, str(q.get("vignette") or ""))
            diagnosis = str(diagnosis or "").strip()
            is_exit = (
                not diagnosis
                or diagnosis == "End of Decision Tree"
                or diagnosis.startswith("Refer to")
                or "Cycle detected" in "\n".join(steps)
                or "max traversal steps" in "\n".join(steps)
            )
            if diagnosis == "End of Decision Tree" or not diagnosis:
                answer = "CPGPrompt 决策树遍历到达 End of Decision Tree，未到达可执行叶子（安全退出）。"
            else:
                answer = diagnosis
            executable = not is_exit
            unified = {
                "answer": answer,
                "confidence": 0.75 if executable else 0.45,
                "executable": executable,
                "safe_exit": is_exit,
                "audit_trail": audit,
            }
            base_answer = answer
            translated_answer, translate_error = self._translate_answer(
                question=str(q.get("question") or ""),
                vignette=str(q.get("vignette") or ""),
                guideline=guideline,
                diagnosis=diagnosis,
                steps=steps,
                executable=bool(executable),
                safe_exit=bool(unified["safe_exit"]),
                confidence=float(unified["confidence"]),
                base_answer=base_answer,
            )
            if translated_answer:
                unified = {**unified, "answer": translated_answer}
            return make_row(
                self.system, q, unified, elapsed=time.time() - t0,
                extra={
                    "guideline": guideline, "diagnosis": diagnosis, "steps": steps[:60],
                    "translated": bool(translated_answer and translated_answer != base_answer),
                    "translate_error": translate_error,
                    "base_answer": base_answer[:1200],
                    "translator": "llm" if self.translate_enabled else "off",
                },
            )
        except Exception as exc:  # noqa: BLE001
            return error_row(self.system, q, f"{type(exc).__name__}: {exc}", elapsed=time.time() - t0)

    def run(self, questions: list[dict]) -> list[dict]:
        if not questions:
            return []
        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(questions))) as pool:
            futs = {pool.submit(self._one, q): q for q in questions}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception as exc:  # noqa: BLE001
                    row = error_row(self.system, futs[fut], f"{type(exc).__name__}: {exc}")
                with self._lock:
                    rows.append(row)
                if self.on_result:
                    self.on_result(row)
        return rows
