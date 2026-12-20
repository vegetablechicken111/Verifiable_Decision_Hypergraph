# -*- coding: utf-8 -*-
"""基准评测适配器：NICE2ASP（讯飞 spark 抽 facts + 现有 ASP 规则 + clingo 求解）。"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from .公共 import NICE_ROOT, error_row, make_row
from .模型 import XunfeiClient

_KEY_PREFIXES = (
    "offer(", "offered(", "prescribe(", "prescribed(", "perform(", "performed(",
    "refer(", "referred(", "contraindicated(", "monitor(", "monitored(",
    "hold(", "reduce(", "stop(", "recommend(", "recommended(", "avoid(",
    "screen(", "counsel(", "stratify(", "consider(",
)

_NICE_TRANSLATOR_SYSTEM = """你是 NICE2ASP 临床决策系统的出口翻译器。clingo 已经完成确定性 ASP 推理并冻结结论（executable / safe_exit / confidence）；你的唯一任务是把 answer set 中的关键原子翻译成清晰、自然的中文临床回答，不得改变或重新判断冻结结论。
要求：
1. 只能依据提供的患者信息、ASP facts、clingo 结果和关键原子；不得引入 answer set 之外的药物、诊断、剂量、监测或建议，不得把未记录信息当作否定。
2. 若 n_answer_sets == 1 且 executable == true：直接回答原问题，优先总结与问题最相关、由患者事实支持的关键原子（推荐/禁用/监测/转诊/检查等），适当合并同类项，不要把全部无关原子逐条罗列；必要时给出关键限制或安全提示。
3. 若 n_answer_sets == 0 或 n_answer_sets > 1 或 executable == false：明确说明 clingo 无解/多解/无法给出单一可执行建议，按冻结的 safe_exit 保守说明，不要给出可执行处方。
4. 常见 ASP 原子语义：offer("x")/prescribe("x")≈推荐或处方 x；offered("x")≈已提供 x；received("x")≈已接受 x；perform("x")≈执行 x；contraindicated("x","y")≈在 y 情形下禁用/避免 x；contraindicated("x")≈禁用/避免 x；avoid("x")≈避免 x；monitor("x")≈监测 x；hold("x")≈暂停 x；reduce("x")≈减量 x；refer("x")≈转诊/转介 x；findings_from_procedure("x")≈操作发现 x。英文术语请译成规范中文临床术语。
5. 只输出严格 JSON object：{"answer": "中文回答"}，不要 Markdown 围栏或其他字段。
"""


def _clean_facts(text: str) -> list[str]:
    facts: list[str] = []
    if not text:
        return facts
    body = re.sub(r"```(?:asp|prolog|text)?", "", str(text))
    body = body.replace("```", "")
    for raw in body.splitlines():
        line = raw.strip().lstrip("-").strip()
        if not line or line.startswith("%") or line.startswith("#"):
            continue
        # 只保留形如 predicate(args). 的 ASP 事实，不接收解释性句子
        if re.match(r"^[a-z_][A-Za-z0-9_]*\s*\(.*\)\s*\.$", line):
            if line not in facts:
                facts.append(line)
    if not facts:
        # 兜底：在整段回答里找行内事实
        for cand in re.findall(r"[a-z_][A-Za-z0-9_]*\([^;\n]*?\)\.", str(text)):
            cand = cand.strip()
            if cand and cand not in facts:
                facts.append(cand)
    return facts


class NICE2ASP适配器:
    system = "nice2asp"

    def __init__(
        self,
        *,
        workers: int = 4,
        client: XunfeiClient | None = None,
        on_result: Callable[[dict], None] | None = None,
        rules_path: str | Path | None = None,
        prompt_path: str | Path | None = None,
        max_models: int = 10,
        fact_max_tokens: int = 16384,
        prompt_mode: str = "compact",
        translate: bool = True,
        translate_max_tokens: int = 4096,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.client = client or XunfeiClient()
        self.on_result = on_result
        self.max_models = max(1, int(max_models))
        self.fact_max_tokens = int(fact_max_tokens)
        self.prompt_mode = "full" if str(prompt_mode) == "full" else "compact"
        self.translate_enabled = bool(translate)
        self.translate_max_tokens = max(256, int(translate_max_tokens))
        self._stats_lock = threading.Lock()
        self._translate_stats = {"calls": 0, "ok": 0, "failed": 0, "seconds": 0.0}
        self.rules_path = Path(rules_path) if rules_path else (
            NICE_ROOT / "output_files" / "CV" / "1" / "rulegen_raw.lp"
        )
        self.prompt_path = Path(prompt_path) if prompt_path else (
            NICE_ROOT / "input_files" / "prompt_files" / "K2P" / "extract_facts.txt"
        )
        if not self.rules_path.exists():
            raise FileNotFoundError(f"找不到 NICE2ASP ASP 规则：{self.rules_path}（请先运行 NICE2ASP extract）")
        if not self.prompt_path.exists():
            raise FileNotFoundError(f"找不到 NICE2ASP 事实抽取提示词：{self.prompt_path}")
        self.rules_text = self.rules_path.read_text(encoding="utf-8")
        self.prompt_template = self.prompt_path.read_text(encoding="utf-8")
        # 为控制讯飞 spark 的上下文/延迟：按题面 guidelines 从完整 CV ASP 规则中筛选对应指南规则；
        # 映射来自 NICE2ASP 自己的 checkpoint.json（规则行 -> unit.book），不改变 ASP 语义。
        self._rules_for_guidelines_cache: dict[tuple[str, ...], str] = {}
        self._vocab_for_cache: dict[tuple[str, ...], tuple[list[str], list[str]]] = {}
        self._build_rule_book_map()
        self._solve_cache: dict[str, dict] = {}
        self._solve_lock = threading.Lock()
        self._clingo_lock = threading.Lock()
        self._row_lock = threading.Lock()

    @staticmethod
    def _norm_rule(s: str) -> str:
        s = str(s or "")
        s = re.sub(r"%.*$", "", s)
        return re.sub(r"\s+", " ", s).strip()

    def _build_rule_book_map(self) -> None:
        import json as _json
        self._rule_records: list[tuple[str, set[str]]] = []
        cp_path = self.rules_path.parent / "checkpoint.json"
        line_books: dict[str, set[str]] = {}
        if cp_path.exists():
            try:
                units = _json.loads(cp_path.read_text(encoding="utf-8")).get("units") or {}
                for u in units.values():
                    book = str(u.get("book") or "").upper()
                    if not book:
                        continue
                    rules_obj = u.get("rules") or {}
                    for key in ("rules", "background"):
                        for r in rules_obj.get(key) or []:
                            line_books.setdefault(self._norm_rule(r), set()).add(book)
            except Exception:
                line_books = {}
        for raw in self.rules_text.splitlines():
            s = raw.strip()
            if not s or s.startswith("%"):
                continue
            clean = re.sub(r"\s*%.*$", "", s).rstrip()  # 去掉来源注释以节省上下文
            if not clean:
                continue
            self._rule_records.append((clean, set(line_books.get(self._norm_rule(s), set()))))

    def _rules_for(self, guidelines: list | None) -> str:
        wanted: set[str] = set()
        for g in guidelines or []:
            gs = str(g).strip().upper()
            if gs in {"AF", "HF", "HTN"}:
                wanted.add(gs)
            elif gs in {"CAD", "ACS"}:
                wanted.add("CAD")
        key = tuple(sorted(wanted))
        if key in self._rules_for_guidelines_cache:
            return self._rules_for_guidelines_cache[key]
        if not wanted:
            selected = [line for line, _ in self._rule_records]
        else:
            selected = [
                line for line, books in self._rule_records
                if (not books) or (books & wanted)
            ]
        text = "\n".join(selected) if selected else self.rules_text
        self._rules_for_guidelines_cache[key] = text
        return text

    def _numeric_predicates(self, rules_text: str) -> list[str]:
        numeric = (
            "lvef", "egfr", "creatinine", "potassium", "inr", "bmi", "bnp",
            "nt_pro_bnp", "ldl", "nyha_class", "heart_rate", "h2fpef_score", "age",
        )
        return [p for p in numeric if re.search(rf"\b{p}\s*\(", rules_text)]

    def _compact_prompt(self, rules_text: str, vignette: str, key: tuple[str, ...]) -> str:
        vocab = self._vocab_for_cache.get(key)
        if vocab is None:
            consts = sorted(set(re.findall(r'"([^"]+)"', rules_text)))
            nums = self._numeric_predicates(rules_text)
            vocab = (consts, nums)
            self._vocab_for_cache[key] = vocab
        consts, nums = vocab
        vocab_text = ", ".join(consts)
        numeric_text = ", ".join(f"{p}(N)" for p in nums) or "（无）"
        return (
            "你是 NICE2ASP 的患者事实抽取器。请只依据患者病历，把病历中明确存在的信息转成 ASP patient facts。\n"
            "可使用的谓词与常量词表（来自 NICE2ASP 当前指南的 ASP 规则前件）：\n"
            f"- have(\"常量\")：允许常量列表：{vocab_text}\n"
            "- received(\"常量\")、perform(\"常量\")、findings_from_procedure(\"常量\") 只能使用上面的常量词表。\n"
            f"- 数值/等级谓词：{numeric_text}\n"
            "严格规则：\n"
            "1. 只输出患者病历明确支持的事实，不要猜测未记录的信息，不要编造常量；\n"
            "2. 每行只写一个 ASP fact，以英文句号结尾，例如：have(\"atrial_fibrillation\").\n"
            "3. 不输出 Markdown、解释、编号或其他文字；没有可抽取事实时可输出空。\n\n"
            f"患者病历：\n{vignette}\n\n"
            "请输出 ASP facts（每行一个，以 . 结尾）："
        )

    def _translate_answer(
        self,
        *,
        question: str,
        vignette: str,
        facts: list[str],
        key_atoms: list[str],
        n_answer_sets: int,
        executable: bool,
        safe_exit: bool,
        confidence: float,
        base_answer: str,
    ) -> tuple[str, str]:
        """只把 clingo answer set 关键原子翻成自然中文；不改 executable/safe_exit。"""
        if not self.translate_enabled or not key_atoms:
            return base_answer, ""
        meta = {
            "question": str(question or ""),
            "clingo": {
                "n_answer_sets": int(n_answer_sets),
                "executable": bool(executable),
                "safe_exit": bool(safe_exit),
                "confidence": float(confidence),
            },
            "patient_facts_asp": facts[:80],
            "key_atoms": key_atoms[:80],
            "patient_vignette": str(vignette or "")[:2200],
            "deterministic_answer": str(base_answer or "")[:1200],
        }
        user = (
            "请把下面的 clingo answer set 关键结论翻译成自然中文回答，只输出严格 JSON {\"answer\":\"...\"}：\n"
            + json.dumps(meta, ensure_ascii=False, indent=1)
        )
        t0 = time.time()
        with self._stats_lock:
            self._translate_stats["calls"] += 1
        try:
            obj = self.client.chat_json(
                _NICE_TRANSLATOR_SYSTEM,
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
            return base_answer, f"nice_translate_failed: {type(exc).__name__}: {exc}"[:300]

    def stats(self) -> dict:
        with self._stats_lock:
            return {
                "translate_enabled": self.translate_enabled,
                "translate_max_tokens": self.translate_max_tokens,
                "translate": dict(self._translate_stats),
            }

    def _extract_facts(self, vignette: str, guidelines: list | None = None) -> list[str]:
        key = tuple(sorted({str(g).strip().upper() for g in (guidelines or []) if str(g).strip()}))
        rules_text = self._rules_for(guidelines)
        if self.prompt_mode == "compact":
            prompt = self._compact_prompt(rules_text, str(vignette or ""), key)
            system_prompt = "You are a clinical guideline assistant converting a patient vignette into NICE2ASP ASP patient facts."
        else:
            # 用 replace 而不是 format，避免 ASP 文本里的花括号误触发格式化
            prompt = self.prompt_template.replace("{rules}", rules_text).replace(
                "{descriptions}", str(vignette or "")
            )
            system_prompt = "You are a clinical guideline assistant."
        last: Exception | None = None
        for attempt in range(2):
            try:
                reply = self.client.chat(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt if attempt == 0 else prompt +
                         "\n\nReturn ONLY ASP fact lines such as have(\"atrial_fibrillation\"). One fact per line."},
                    ],
                    max_tokens=self.fact_max_tokens,
                )
                facts = _clean_facts(reply)
                if facts:
                    return facts
                last = RuntimeError("模型未返回可解析的 ASP facts")
            except Exception as exc:  # noqa: BLE001
                last = exc
        if last is not None:
            # 保留为诊断信息；无 facts 时仍交回安全退出，不伪造事实
            return []
        return []

    def _solve_with_clingo(self, facts: list[str]) -> dict:
        key = hashlib.sha256(
            (hashlib.sha256(self.rules_text.encode("utf-8")).hexdigest() + "\n" +
             "\n".join(sorted(facts))).encode("utf-8")
        ).hexdigest()
        with self._solve_lock:
            hit = self._solve_cache.get(key)
            if hit is not None:
                return hit
            import clingo

            base_lines = self.rules_text.rstrip().splitlines()
            line_to_src = list(base_lines)
            dropped: list[str] = []
            models: list[list[str]] = []
            with self._clingo_lock:
                for _attempt in range(60):
                    combined = "\n".join(
                        line_to_src + ["% ---- patient facts ----"] + list(facts)
                    ) + "\n"
                    msgs: list[str] = []
                    try:
                        ctl = clingo.Control(
                            ["--warn=no-atom-undefined", f"--models={self.max_models}"],
                            logger=lambda _code, msg: msgs.append(msg),
                        )
                        ctl.add("base", [], combined)
                        ctl.ground([("base", [])])
                        models = []
                        with ctl.solve(yield_=True) as handle:
                            for model in handle:
                                atoms = sorted(str(s) for s in model.symbols(shown=True))
                                models.append(atoms)
                        break
                    except Exception as exc:  # noqa: BLE001
                        detail = str(exc) + "\n" + "\n".join(msgs)
                        bad = {int(n) - 1 for n in re.findall(r"<block>:(\d+):", detail)}
                        if not bad:
                            raise
                        kept = []
                        for idx, line in enumerate(line_to_src):
                            if idx in bad:
                                dropped.append(line)
                            else:
                                kept.append(line)
                        if len(kept) == len(line_to_src):
                            raise
                        line_to_src = kept
            out = {
                "satisfiable": bool(models),
                "n_answer_sets": len(models),
                "answer_sets": models,
                "dropped_clauses": dropped[:20],
            }
            if len(self._solve_cache) >= 16:
                self._solve_cache.pop(next(iter(self._solve_cache)))
            self._solve_cache[key] = out
            return out

    @staticmethod
    def _key_atoms(atoms: list[str]) -> list[str]:
        keyed = [a for a in atoms if a.startswith(_KEY_PREFIXES)]
        return sorted(dict.fromkeys(keyed))

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        try:
            vignette = str(q.get("vignette") or "")
            question = str(q.get("question") or "")
            facts = self._extract_facts(vignette, q.get("guidelines") or [])
            if not facts:
                unified = {
                    "answer": "NICE2ASP 未从病历中抽取到可用的 ASP facts，无法进入确定性推理；安全退出。",
                    "confidence": 0.25, "executable": False, "safe_exit": True, "audit_trail": [],
                }
                return make_row(
                    self.system, q, unified, elapsed=time.time() - t0,
                    extra={"facts": [], "warning": "empty_asp_facts", "translated": False},
                )
            solved = self._solve_with_clingo(facts)
            models = solved["answer_sets"]
            key_atoms = self._key_atoms(models[0]) if models else []
            audit = [{"type": "asp_answer_set", "quote": a, "section_path": []} for a in key_atoms[:24]]
            if len(models) == 0:
                answer = "clingo 无解（no answer set）；无法给出可执行建议，安全退出。"
                unified = {"answer": answer, "confidence": 0.35, "executable": False,
                           "safe_exit": True, "audit_trail": []}
                executable = False
            elif len(models) > 1:
                preview = "; ".join(key_atoms[:30]) if key_atoms else "(首解无关键结论原子)"
                answer = f"clingo 返回 {len(models)} 个 answer sets（存在冲突/歧义），安全退出。首解关键结论：{preview}"
                unified = {"answer": answer, "confidence": 0.4, "executable": False,
                           "safe_exit": True, "audit_trail": audit}
                executable = False
            else:
                preview = "; ".join(key_atoms[:40])
                if preview:
                    answer = f"clingo 单解（ASP answer set）关键结论：{preview}"
                    unified = {"answer": answer, "confidence": 0.75, "executable": True,
                               "safe_exit": False, "audit_trail": audit}
                    executable = True
                else:
                    answer = "clingo 单解，但 answer set 中未出现可读的关键建议原子；保守安全退出。"
                    unified = {"answer": answer, "confidence": 0.35, "executable": False,
                               "safe_exit": True, "audit_trail": audit}
                    executable = False

            base_answer = answer
            translate_error = ""
            translated_answer = ""
            if key_atoms:
                translated_answer, translate_error = self._translate_answer(
                    question=question,
                    vignette=vignette,
                    facts=facts,
                    key_atoms=key_atoms,
                    n_answer_sets=len(models),
                    executable=bool(executable),
                    safe_exit=bool(unified["safe_exit"]),
                    confidence=float(unified["confidence"]),
                    base_answer=base_answer,
                )
                if translated_answer:
                    unified = {**unified, "answer": translated_answer}
            answer = str(unified.get("answer") or "")
            return make_row(
                self.system, q, unified, elapsed=time.time() - t0,
                extra={
                    "facts": facts[:80], "n_answer_sets": len(models),
                    "dropped_clauses": solved.get("dropped_clauses", [])[:10],
                    "key_atoms": key_atoms[:60], "executable": executable,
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
                with self._row_lock:
                    rows.append(row)
                if self.on_result:
                    self.on_result(row)
        return rows
