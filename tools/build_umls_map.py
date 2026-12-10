"""从下载好的 UMLS KB 建一个「本项目用得到的短语 -> CUI」映射。

不走 scispacy 的 TF-IDF ANN 索引（要建 360 万概念的索引，7.8 GB 内存、半小时以上），
而是流式扫一遍 KB，只保留与我们变量名/引文短语匹配的别名——内存小、几分钟完事。

用法（需要 .venv-umls312）：
    .venv-umls312\\Scripts\\python.exe tools/build_umls_map.py
产物：out/umls_links.json
"""
import json
import re
from pathlib import Path

VDH = Path(r"C:\zhuangji\GRM\12月工作\VDH")
KB = Path(r"C:\zhuangji\GRM\12月工作\work\models\scispacy_kb\umls_2022_ab_cat0129.jsonl")
OUT = VDH / "out" / "umls_links.json"


def ngrams(text: str, lo: int = 2, hi: int = 4) -> set:
    """从引文里取 2–4 元词组，作为 UMLS 别名的候选查表键。"""
    toks = norm_ws(text).split()
    out = set()
    for n in range(lo, hi + 1):
        for i in range(len(toks) - n + 1):
            out.add(" ".join(toks[i : i + n]))
    return out


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).replace("_", " ").strip()


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", norm(s))


def main():
    graph = json.loads((VDH / "data" / "hypergraph.json").read_text(encoding="utf-8"))
    phrases = set()
    for e in graph["hyperedges"]:
        for a in (e.get("tail") or []) + [e.get("head") or {}]:
            if not a:
                continue
            if a.get("var"):
                phrases.add(norm_ws(a["var"]))
                # 变量名拆成单词也收进来，便于子串匹配
                # 只收多词短语：单词（fat / acid / management）匹配太泛，只制造假链接
            if a.get("quote"):
                phrases.add(norm_ws(a["quote"]))
                phrases.update(ngrams(a["quote"]))
    phrases = {p for p in phrases if p and len(p.split()) >= 2}
    print(f"target phrases: {len(phrases)}")

    mapping = {}
    kept_aliases = 0
    kept_concepts = 0
    with KB.open(encoding="utf-8") as f:
        for line in f:
            try:
                ent = json.loads(line)
            except json.JSONDecodeError:
                continue
            aliases = ent.get("aliases") or []
            hit = None
            for al in aliases:
                n = norm_ws(al)
                if n in phrases:
                    hit = n
                    break
            if not hit:
                continue
            kept_concepts += 1
            cui = ent.get("concept_id")
            name = ent.get("canonical_name")
            types = ent.get("types") or []
            for al in aliases:
                n = norm_ws(al)
                if n in phrases and n not in mapping:
                    mapping[n] = {"cui": cui, "name": name, "types": types[:3]}
                    kept_aliases += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"matched concepts: {kept_concepts}, aliases kept: {kept_aliases} -> {OUT}")
    for k in list(mapping)[:8]:
        print("  ", k, "->", mapping[k]["cui"], mapping[k]["name"], mapping[k]["types"])


if __name__ == "__main__":
    main()
