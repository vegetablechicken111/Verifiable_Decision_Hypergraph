# -*- coding: utf-8 -*-
"""按章节树切分（tree 模式）的回归测试。

这些测试全部在内存里跑：不调用大模型、不写产物、不连 Neo4j。
覆盖五件事：

1. 标题编号识别（含年份、缺少编号点的写法）；
2. MinerU JSON 建树：章的层级、块的归属、样板标签不抢章；
3. MinerU Markdown 建树：表格被跳过、块不丢；
4. 按树切块：块序号连续、不丢块、不跨父节点；
5. 审计窗口按章分组：跨章窗口必须是 0；
6. 审计新增的 ``incomplete``（补前件）分支：引文闸门、已有变量不重复加。

运行方式：

    python -m unittest discover -s tests
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgx import chunk, config, corpus, deep_extract, tree  # noqa: E402
from hgx.schema import Atom, Hyperedge  # noqa: E402


def _json_doc(page_blocks: list[list[dict]]) -> dict:
    """拼一份最小的 MinerU JSON：每页一组块。"""
    pages = []
    for idx, blocks in enumerate(page_blocks):
        for b in blocks:
            b.setdefault("index", 0)
        pages.append({"page_idx": idx, "para_blocks": [dict(b) for b in blocks]})
    return {"pdf_info": pages}


def _title(text: str) -> dict:
    return {"type": "title", "lines": [{"spans": [{"content": text}]}]}


def _text(text: str) -> dict:
    return {"type": "text", "lines": [{"spans": [{"content": text}]}]}


class TestNumbering(unittest.TestCase):
    def test_accepts_numbered_headings(self):
        cases = {
            "1. INTRODUCTION": "1",
            "2.1. Epidemiology": "2.1",
            "6.3.1. Antithrombotic Therapy": "6.3.1",
            "4.1 Risk": "4.1",
            "10.11. Hyperthyroidism": "10.11",
        }
        for text, expected in cases.items():
            self.assertEqual(tree._numbered(text), expected, text)

    def test_rejects_year_and_numbers(self):
        for text in ("2023 ACC/AHA/ACCP/HRS Guideline", "24 h", "12 345", "Synopsis"):
            self.assertIsNone(tree._numbered(text), text)

    def test_boilerplate_vs_major(self):
        self.assertTrue(tree._is_boilerplate("Recommendation-Specific Supportive Text"))
        self.assertTrue(tree._is_boilerplate("Synopsis"))
        # Top 10 / Abstract 是真正的整节，不能当样板标签
        self.assertFalse(tree._is_boilerplate("TOP 10 TAKE-HOME MESSAGES"))
        self.assertFalse(tree._is_boilerplate("ABSTRACT"))


class TestTreeFromJson(unittest.TestCase):
    def _build(self):
        doc = _json_doc([
            [
                _title("1. INTRODUCTION"),
                _text("Body of chapter one." * 3),
                _title("1.1. Background"),
                _text("Background text." * 5),
                _title("Synopsis"),                       # 样板标签：不抢章
                _text("Synopsis body." * 5),
            ],
            [
                _title("2. METHODS"),
                _text("Methods body." * 5),
                # 表格块：必须被跳过（推荐表由表格路处理）
                {"type": "table", "index": 9, "blocks": [
                    {"lines": [{"spans": [{"html": "<table><tr><td>x</td></tr></table>"}]}]}
                ]},
                _title("TABLE OF CONTENTS"),             # 噪声节
                _text("1. INTRODUCTION ..... 5"),
            ],
        ])
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                          encoding="utf-8")
        tmp.write(json.dumps(doc))
        tmp.close()
        return Path(tmp.name)

    def test_chapters_and_hierarchy(self):
        path = self._build()
        try:
            t = tree.from_doc(path, "AF", "AF")
        finally:
            path.unlink(missing_ok=True)
        chapters = [c.num for c in t.chapters()]
        self.assertEqual(chapters, ["1", "2", ""])   # 1 / 2 / TABLE OF CONTENTS
        node_1 = t.chapters()[0]
        self.assertEqual([c.num for c in node_1.children], ["1.1"])
        # 样板标签 "Synopsis" 不能把后续正文抢走
        self.assertTrue(any(
            "Synopsis body" in t.block_text.get(i, "")
            for i in node_1.children[0].block_idx
        ))

    def test_table_skipped_and_blocks_attributed(self):
        path = self._build()
        try:
            t = tree.from_doc(path, "AF", "AF")
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(t.meta["skipped_tables"], 1)
        self.assertNotIn("x</td>", json.dumps(t.block_text))
        for i in t.block_text:
            self.assertIsNotNone(t.block_node.get(i))

    def test_text_of_wraps_titles(self):
        path = self._build()
        try:
            t = tree.from_doc(path, "AF", "AF")
        finally:
            path.unlink(missing_ok=True)
        text = t.text_of(sorted(t.block_text)[:2])
        self.assertIn("【", text)   # 标题块用【】包起来，和旧切法形态一致


class TestTreeFromMarkdown(unittest.TestCase):
    def test_markdown_tree_and_tables(self):
        md = (
            "# 2023 Example Guideline\n"
            "\n"
            "## ABSTRACT\n"
            "Abstract body.\n"
            "\n"
            "## 1. INTRODUCTION\n"
            "Intro body one.\n"
            "\n"
            "## 1.1. Background\n"
            "Background body.\n"
            "\n"
            "<table><tr><td>a</td><td>b</td></tr></table>\n"
            "\n"
            "## 2. METHODS\n"
            "Methods body.\n"
        )
        tmp = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False,
                                          encoding="utf-8")
        tmp.write(md)
        tmp.close()
        path = Path(tmp.name)
        try:
            t = tree.from_markdown(path, "AF", "AF")
        finally:
            path.unlink(missing_ok=True)

        nums = [c.num for c in t.chapters()]
        self.assertIn("1", nums)
        self.assertIn("2", nums)
        # 文档大标题（以年份开头）被当成噪声节，但仍然有节点
        self.assertEqual(t.meta["skipped_tables"], 1)
        self.assertTrue(all(t.block_kind[i] != "table" for i in t.block_text))
        # 表格后面的正文不能丢
        self.assertTrue(any("Methods body" in v for v in t.block_text.values()))


class TestChunkLocal(unittest.TestCase):
    def _tree(self) -> tree.DocTree:
        blocks = []
        for ch in (1, 2):
            blocks.append(_title(f"{ch}. CHAPTER {ch}"))
            blocks.append(_text(f"Chapter {ch} intro. " * 20))
            for sec in (1, 2):
                blocks.append(_title(f"{ch}.{sec}. Section {sec}"))
                blocks.append(_text(f"Section {ch}.{sec} body. " * 30))
        doc = _json_doc([blocks[:len(blocks) // 2], blocks[len(blocks) // 2:]])
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                          encoding="utf-8")
        tmp.write(json.dumps(doc))
        tmp.close()
        p = Path(tmp.name)
        try:
            return tree.from_doc(p, "AF", "AF")
        finally:
            p.unlink(missing_ok=True)

    def test_chunks_are_contiguous_and_cover_all_blocks(self):
        t = self._tree()
        chunks = chunk.chunk_local(t, lo=400, hi=2000)
        self.assertTrue(chunks)
        stats = chunk.check_local(t, chunks)
        self.assertEqual(stats["non_contiguous_chunks"], 0)
        self.assertEqual(stats["duplicated_blocks"], 0)
        self.assertEqual(stats["missing_blocks"], 0)

    def test_chunk_does_not_cross_parent(self):
        """一个局部块只能来自同一个节点子树：块的 section_path 必须是同一条链。"""
        t = self._tree()
        chunks = chunk.chunk_local(t, lo=300, hi=1200)
        for c in chunks:
            node = t.block_node[c.block_idx[0]]
            for i in c.block_idx[1:]:
                other = t.block_node[i]
                # 两个块必须共祖：其中一个的路径必须是另一个的前缀
                a, b = node.path, other.path
                self.assertTrue(
                    a[: min(len(a), len(b))] == b[: min(len(a), len(b))],
                    (a, b),
                )

    def test_bigger_floor_makes_fewer_chunks(self):
        t = self._tree()
        small = chunk.chunk_local(t, lo=300, hi=1200)
        large = chunk.chunk_local(t, lo=3000, hi=6000)
        self.assertLess(len(large), len(small))


class TestGroupsByChapter(unittest.TestCase):
    def _unit(self, uid, book, chapter):
        return corpus.Unit(
            uid=uid, kind="local", guideline=book, guideline_short=book,
            section="s", text="In patients with AF, treatment is recommended.",
            page=1, meta={"chapter": chapter},
        )

    def test_small_chapter_is_not_split(self):
        """比 size 小的章必须整章落在**同一个**窗口里，不因为切窗口被拆开。

        注意它允许和下一章共享窗口（这是「攒满才落盘」的代价，换来窗口数不翻倍），
        但不允许 A 的单元被分到两个窗口里。
        """
        units = [self._unit("L-00001", "AF", "A"), self._unit("L-00002", "AF", "A")]
        units += [self._unit(f"L-{i:05d}", "AF", "B") for i in range(3, 9)]
        groups = corpus.build_groups(units, size=3)
        a_groups = [
            g for g in groups
            if any(u.meta["chapter"] == "A" for u in g.local_units)
        ]
        self.assertEqual(len(a_groups), 1)
        a_units = [u.uid for u in a_groups[0].local_units if u.meta["chapter"] == "A"]
        self.assertEqual(a_units, ["L-00001", "L-00002"])

    def test_groups_never_cross_books_and_keep_chapter_order(self):
        units = [self._unit(f"L-{i:05d}", "AF", "A") for i in range(1, 5)]
        units += [self._unit(f"L-{i:05d}", "AF", "B") for i in range(5, 11)]
        units += [self._unit(f"L-{i:05d}", "HF", "C") for i in range(11, 14)]
        groups = corpus.build_groups(units, size=3)
        for g in groups:
            self.assertEqual(
                len({u.guideline_short for u in g.local_units}), 1,
                [u.uid for u in g.local_units],
            )
            # 章不能被交织成 A,B,A：窗口里出现的章必须是相邻的
            order = [u.meta["chapter"] for u in g.local_units]
            first_seen: list[str] = []
            for ch in order:
                if not first_seen or first_seen[-1] != ch:
                    first_seen.append(ch)
            self.assertEqual(len(first_seen), len(set(first_seen)), order)

    def test_falls_back_to_book_when_no_chapter(self):
        units = [corpus.Unit(
            uid=f"L-{i:05d}", kind="local", guideline="AF", guideline_short="AF",
            section="s", text="rule text", page=1,
        ) for i in range(1, 10)]
        groups = corpus.build_groups(units, size=8)
        self.assertEqual(len(groups), 2)   # 旧行为：全书 9 个 → 8 + 1

    def test_char_cap_splits_early(self):
        units = [corpus.Unit(
            uid=f"L-{i:05d}", kind="local", guideline="AF", guideline_short="AF",
            section="s", text="x" * 1000, page=1,
        ) for i in range(1, 6)]
        groups = corpus.build_groups(units, size=8, max_chars=2500)
        # 每块 1000 字符、上限 2500：只能 2+2+1 段，任何一段都不能超上限。
        self.assertEqual(len(groups), 3)
        for g in groups:
            self.assertLessEqual(g.meta["char_count"], 2500)


class TestSourcePairing(unittest.TestCase):
    def test_pairs_json_and_markdown_by_normalised_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            jp = folder / "MinerU_2023Atrial_Fibrillation__20260701123344.json"
            mp = folder / "MinerU_markdown_2023Atrial_Fibrillation_2072297612720832512.md"
            jp.write_text("{}", encoding="utf-8")
            mp.write_text("", encoding="utf-8")
            picked = corpus._pick_source_doc(folder, "auto")
            self.assertEqual([p.name for p, _ in picked], [jp.name])
            picked_md = corpus._pick_source_doc(folder, "markdown")
            self.assertEqual([p.name for p, _ in picked_md], [mp.name])

    def test_unpaired_markdown_is_still_picked(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mp = folder / "MinerU_markdown_2024_Only_Markdown_2072297612720832512.md"
            mp.write_text("", encoding="utf-8")
            picked = corpus._pick_source_doc(folder, "auto")
            self.assertEqual(len(picked), 1)
            self.assertEqual(picked[0][1], "markdown")


class TestPipelineWiring(unittest.TestCase):
    """防止再出现「抽完 tree，build 却读旧文件」的断路。"""

    def test_chunk_mode_switches_build_source(self):
        previous = (config.CHUNK_MODE, config.DEEP_HYPEREDGES_JSON)
        try:
            mode = config.apply_chunk_mode("tree")
            self.assertEqual(mode, "tree")
            self.assertEqual(config.DEEP_HYPEREDGES_JSON, config.DEEP_HYPEREDGES_TREE_JSON)

            mode = config.apply_chunk_mode("legacy")
            self.assertEqual(mode, "legacy")
            self.assertEqual(config.DEEP_HYPEREDGES_JSON.name, "hyperedges_deep.json")
        finally:
            config.CHUNK_MODE, config.DEEP_HYPEREDGES_JSON = previous

    def test_build_cli_exposes_chunk_mode(self):
        import subprocess
        out = subprocess.run(
            [sys.executable, "main.py", "build", "--help"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--chunk-mode", out.stdout)


class TestIncompleteAudit(unittest.TestCase):
    """审计补前件：引文闸门、变量去重、溯源字段。"""

    def _group(self):
        text = (
            "=== BLOCK L-00001 [page 3] ===\n"
            "In patients with AF and eGFR < 30, the dose should be reduced."
        )
        return corpus.UnitGroup(
            gid="G-0001", guideline="AF", guideline_short="AF", section="6.3",
            local_units=[], text=text,
            meta={"chapter": "6", "block_count": 1, "char_count": len(text)},
        )

    def _edge(self, text):
        return Hyperedge(
            id="L-00001-0", recommendation_id="L-00001", guideline="AF",
            section="6.3", cor="1", loe="A",
            tail=[Atom("af_present", "eq", True, quote="patients with AF")],
            head=Atom("reduced_dose", "eq", True, quote="dose should be reduced"),
            text=text,
        )

    def test_adds_atom_when_quote_exists(self):
        group = self._group()
        edge = self._edge(group.text)
        audit = {"incomplete": [{
            "id": "L-00001-0",
            "add": [{"var": "egfr", "op": "lt", "value": 30, "quote": "eGFR < 30"}],
            "block": "L-00001",
        }]}
        kept, stats = deep_extract._merge_audit([edge], audit, group)
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(kept[0].tail), 2)
        self.assertEqual(stats["incomplete_added"], 1)
        new_atom = kept[0].tail[1]
        self.assertEqual(new_atom.var, "egfr")
        self.assertGreaterEqual(new_atom.quote_start, 0)
        self.assertEqual(kept[0].meta["completed_page"], 3)

    def test_does_not_add_atom_from_another_block_of_the_window(self):
        """引文只存在于窗口的另一块里时不能补：偏移会按 e.text 校验。"""
        group = self._group()
        # 这条规则自己的原文很短，不含待补引文；窗口里才有。
        edge = self._edge("In patients with AF, reduce the dose.")
        audit = {"incomplete": [{
            "id": "L-00001-0",
            "add": [{"var": "egfr", "op": "lt", "value": 30, "quote": "eGFR < 30"}],
            "block": "L-00001",
        }]}
        _kept, stats = deep_extract._merge_audit([edge], audit, group)
        self.assertEqual(stats["incomplete_added"], 0)
        self.assertEqual(len(edge.tail), 1)

    def test_rejects_atom_without_quote(self):
        group = self._group()
        edge = self._edge(group.text)
        audit = {"incomplete": [{
            "id": "L-00001-0",
            "add": [{"var": "age", "op": "gte", "value": 75, "quote": "age >= 75"}],
            "block": "L-00001",
        }]}
        _kept, stats = deep_extract._merge_audit([edge], audit, group)
        self.assertEqual(stats["incomplete_added"], 0)
        self.assertEqual(stats["incomplete_rejected"], 1)
        self.assertEqual(len(edge.tail), 1)

    def test_skips_variable_that_already_exists(self):
        group = self._group()
        edge = self._edge(group.text)
        audit = {"incomplete": [{
            "id": "L-00001-0",
            "add": [{"var": "af_present", "op": "eq", "value": True, "quote": "AF"}],
            "block": "L-00001",
        }]}
        _kept, stats = deep_extract._merge_audit([edge], audit, group)
        self.assertEqual(stats["incomplete_skipped_existing"], 1)
        self.assertEqual(len(edge.tail), 1)

    def test_page_lookup_from_window_text(self):
        group = self._group()
        self.assertEqual(deep_extract._page_of_block(group, "L-00001"), 3)
        self.assertEqual(deep_extract._page_of_block(group, "L-99999"), -1)


if __name__ == "__main__":
    unittest.main()
