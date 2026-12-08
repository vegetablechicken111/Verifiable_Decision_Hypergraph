# -*- coding: utf-8 -*-
"""按「章节树」切局部块和全局窗口（纯函数，不调用模型、不写磁盘）。

一句话原则
----------
**树只用来决定「在哪里切」，不决定「切多大」；切多大仍由字数上下界兜底。**

为什么不沿用旧的「攒够 3000 字符就切」
------------------------------------
旧切法没有边界意识：一条推荐的论证从中间被切开，前件散落在两个块里，
超边的合取（tail 一起成立）就再也拼不回来；同时 ``section`` 被最近的小标题覆盖。
按树切以后，边界只落在**节/小节的边界**上，块内的块序号连续，
一条推荐的论证更容易完整落在一个块里。

参数为什么是这几个数
--------------------
英文临床文本约 4 字符 ≈ 1 token，所以：

* 局部块下限 4,800 字符 ≈ 1,200 token：三级小节中位 600–1,000 token，
  单独成块偏小，向上并到父节才够模型读懂一段论证；
* 局部块上限 12,000 字符 ≈ 3,000 token：超过就在子节点边界继续下钻，不硬切；
* 全局窗口上限 48,000 字符 ≈ 12,000 token：只有 4 个「巨章」会触发按节切分。

这些数字是上界/下界，不是目标值：块的真实长度由树的形状决定。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tree import TREE_NOISE_RE, DocTree, Node

# 局部块：一个「节」的子树，向上合并到至少 4,800 字符（≈1,200 token）。
LOCAL_MIN_CHARS = 4800
# 局部块上限：超过它必须在子节点边界切开（≈3,000 token）。
LOCAL_MAX_CHARS = 12000
# 全局窗口上限：一个章超过它就按二级节切（≈12,000 token）。
GLOBAL_MAX_CHARS = 48000
# 一个章剩余不足这个量时并入上一组，避免只有一两个块的尾巴（≈1,200 token）。
GLOBAL_MIN_CHARS = 4800


@dataclass
class Chunk:
    """一个局部块：树上一个节点（可能含若干子节点）覆盖的连续块区间。"""

    chapter: str
    section: str
    path: list[str]
    block_idx: list[int]
    chars: int
    page: int
    num: str = ""
    meta: dict = field(default_factory=dict)


def _collect(node: Node) -> list[int]:
    """收集一个节点子树里的全部块序号（文档顺序）。"""
    out: list[int] = list(node.block_idx)
    for c in node.children:
        out.extend(_collect(c))
    return sorted(out)


def _runs(idx: list[int]) -> list[list[int]]:
    """把块序号切成若干段连续区间。

    正常情况下一段就够；只有「父节点在自己子节点之后又收到正文」时才会断开，
    这时宁可切成两个块，也不要把中间跳过的块算进本块（否则引文会跨块）。
    """
    out: list[list[int]] = []
    cur: list[int] = []
    for i in idx:
        if cur and i != cur[-1] + 1:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def chunk_local(
    tree: DocTree,
    lo: int = LOCAL_MIN_CHARS,
    hi: int = LOCAL_MAX_CHARS,
    *,
    skip_noise: bool = True,
) -> list[Chunk]:
    """按树切局部块：沿同一父节点合并兄弟子树，不跨父节点。"""
    out: list[Chunk] = []
    for chapter in tree.chapters():
        if skip_noise and TREE_NOISE_RE.search(chapter.title or ""):
            continue
        if not chapter.block_idx and not chapter.children:
            continue
        _pack(tree, chapter, chapter, lo, hi, out)
    return out


def _pack(
    tree: DocTree, root: Node, node: Node, lo: int, hi: int, out: list[Chunk],
) -> None:
    """在 ``node`` 内部把直属块和子节点打包成若干块。

    ``root`` 是本块所属的一级节点（决定 chapter 标签），``node`` 是当前下钻到的节点。
    """
    # 直属块先当作「一个虚拟子项」，否则「标题 + 引言段 + 若干子节」里的引言段会丢。
    items: list[tuple[Node, bool]] = []
    if node.block_idx:
        items.append((node, True))
    for c in node.children:
        items.append((c, False))
    if not items:
        return
    # 按首块序号排一次：补父子关系（reparent）以后，子节点的块可能排在父节点自己的
    # 块前面，不排序会让切出来的块顺序和文档顺序不一致（内容不错，但难复现）。
    items.sort(key=lambda it: (it[0].block_idx[0] if it[0].block_idx else 1 << 30))

    buf: list[int] = []
    buf_len = 0
    buf_titles: list[str] = []
    buf_paths: list[list[str]] = []

    def flush() -> None:
        nonlocal buf, buf_len, buf_titles, buf_paths
        if not buf:
            return
        for run in _runs(buf):
            chars = sum(len(tree.block_text.get(i, "")) for i in run)
            # 只合并了一个子节时，用它自己的路径；合并了多个时退回到公共父节点。
            if len(buf_titles) == 1:
                path = buf_paths[0]
                section = buf_titles[0]
                num = ""
            else:
                path = node.path
                section = node.title
                num = node.num
            out.append(
                Chunk(
                    chapter=path[0] if path else root.title,
                    section=section,
                    path=list(path),
                    block_idx=run,
                    chars=chars,
                    page=tree.block_page.get(run[0], -1),
                    num=num,
                    meta={
                        "node": node.title,
                        "merged_children": len(buf_titles),
                    },
                )
            )
        buf, buf_len, buf_titles, buf_paths = [], 0, [], []

    for item, is_self in items:
        size = item.chars if is_self else item.subtree_chars()

        # 1) 单个子树就超过上限：先封口，再下钻，绝不硬切。
        if not is_self and size > hi and item.children:
            flush()
            _pack(tree, root, item, lo, hi, out)
            continue

        # 2) 加上会超上限：先封口。
        if buf_len and buf_len + size > hi:
            flush()

        buf.extend(item.block_idx if is_self else _collect(item))
        buf_len += size
        if not is_self:
            buf_titles.append(item.title)
            buf_paths.append(item.path)

        # 3) 达到下限：封口。
        if buf_len >= lo:
            flush()

    flush()


def chunk_global(
    tree: DocTree,
    hi: int = GLOBAL_MAX_CHARS,
    lo: int = GLOBAL_MIN_CHARS,
) -> list[Chunk]:
    """全局窗口：一章一组；超上限时只在二级节边界切（不跨章）。

    目前主流程的「全局窗口」是 8 个局部块拼出来的（见 ``corpus.build_groups``），
    这个函数主要用于结构审计：它给出「如果按章做全局块，会切出多少个」。
    """
    out: list[Chunk] = []
    for chapter in tree.chapters():
        size = chapter.subtree_chars()
        if size <= hi or not chapter.children:
            _emit(out, tree, chapter, chapter, _collect(chapter))
            continue

        cur: list[int] = []
        cur_len = 0
        tail: list[tuple[Node, list[int]]] = []

        def push(items: list[tuple[Node, list[int]]]) -> None:
            nonlocal cur, cur_len, tail
            if not items:
                return
            idx: list[int] = []
            for _n, blocks in items:
                idx.extend(blocks)
            _emit(out, tree, chapter, chapter, sorted(idx))
            cur, cur_len, tail = [], 0, []

        for child in chapter.children:
            blocks = _collect(child)
            csize = sum(len(tree.block_text.get(i, "")) for i in blocks)
            if cur and cur_len + csize > hi:
                push(tail)
            cur.extend(blocks)
            cur_len += csize
            tail.append((child, blocks))
        if cur:
            if cur_len < lo and out and out[-1].chapter == chapter.title:
                # 尾巴太短：并进上一组，避免出现只有一两个块的窗口。
                last = out[-1]
                merged = sorted(set(last.block_idx) | set(cur))
                last.block_idx = merged
                last.chars = sum(len(tree.block_text.get(i, "")) for i in merged)
            else:
                push(tail)
    return out


def _emit(
    out: list[Chunk], tree: DocTree, chapter: Node, node: Node, idx: list[int],
) -> None:
    if not idx:
        return
    for run in _runs(idx):
        out.append(
            Chunk(
                chapter=chapter.title,
                section=node.title,
                path=node.path,
                block_idx=run,
                chars=sum(len(tree.block_text.get(i, "")) for i in run),
                page=tree.block_page.get(run[0], -1),
                num=node.num,
            )
        )


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def check_local(tree: DocTree, chunks: list[Chunk], *, skip_noise: bool = True) -> dict:
    """检查切分是否守规矩，返回一份可直接打印的统计。

    三项硬检查：

    1. **块序号连续**：一个块内部的块序号必须是 ``first, first+1, ...``；
    2. **不重复**：同一个块序号不能出现在两个局部块里；
    3. **不丢失**：除了被 noise 过滤掉的章和表格块，所有块都必须被某个块覆盖。
    """
    bad_contiguous = 0
    seen: dict[int, int] = {}
    duplicated: list[int] = []
    for c in chunks:
        if c.block_idx and c.block_idx != list(range(c.block_idx[0], c.block_idx[0] + len(c.block_idx))):
            bad_contiguous += 1
        for i in c.block_idx:
            if i in seen:
                duplicated.append(i)
            seen[i] = 1

    covered = set(seen)
    all_blocks = set(tree.block_text)
    noise_blocks: set[int] = set()
    if skip_noise:
        for chapter in tree.chapters():
            if TREE_NOISE_RE.search(chapter.title or ""):
                noise_blocks.update(_collect(chapter))
    missing = sorted(all_blocks - covered - noise_blocks)

    # 超过上限的块：只有一个原因——**单个 MinerU 版面块本身就超长**
    # （整页被合并成一个 text 块）。我们不在一句话中间硬切，所以宁可留着，
    # 也要把这个数字报出来，免得被误读成「切法失控」。
    oversized = [
        {"chapter": c.chapter, "section": c.section, "chars": c.chars}
        for c in chunks if c.chars > LOCAL_MAX_CHARS
    ]

    return {
        "chunks": len(chunks),
        "chars_total": sum(c.chars for c in chunks),
        "chars_p50": _pct([c.chars for c in chunks], 0.5),
        "chars_p90": _pct([c.chars for c in chunks], 0.9),
        "chars_max": max((c.chars for c in chunks), default=0),
        "non_contiguous_chunks": bad_contiguous,
        "duplicated_blocks": len(duplicated),
        "missing_blocks": len(missing),
        "missing_examples": missing[:20],
        "noise_blocks_excluded": len(noise_blocks),
        "chapters": len({c.chapter for c in chunks}),
        "oversized_chunks": len(oversized),
        "oversized_examples": oversized[:5],
    }


def _pct(values: list[int], q: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]
