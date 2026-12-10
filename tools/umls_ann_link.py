"""用 scispacy 的 TF-IDF ANN 索引做真正的实体链接（重，一次性）。

build_umls_map.py 只能做整串匹配（覆盖 10%）；这里用 scispacy 的候选生成器，
把引文里的医学短语抽出来再链接到 UMLS CUI，覆盖率会高得多。

代价：要建 360 万概念的 TF-IDF ANN 索引（实测 7.8 GB 内存、30 分钟以上），
所以放在独立 venv（Python 3.12）里跑，产物落盘后主环境直接读。

用法：
    .venv-umls312\\Scripts\\python.exe tools/umls_ann_link.py
产物：out/umls_links_full.json  {归一化短语: {cui, name, score}}
"""
import json
import re
from pathlib import Path

VDH = Path(r"C:\zhuangji\GRM\12月工作\VDH")
KB = Path(r"C:\zhuangji\GRM\12月工作\work\models\scispacy_kb\umls_2022_ab_cat0129.jsonl")
TYPES = Path(r"C:\zhuangji\GRM\12月工作\work\models\scispacy_kb\umls_semantic_type_tree.tsv")
OUT = VDH / "out" / "umls_links_full.json"
CACHE = VDH / "out" / "_umls_ann_cache"


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def main():
    import spacy
    from scispacy.linking import EntityLinker
    from scispacy.linking_utils import UmlsKnowledgeBase

    print("loading KB ...")
    kb = UmlsKnowledgeBase(file_path=str(KB), types_file_path=str(TYPES))

    print("building linker (TF-IDF ANN over ~3.6M concepts, this is the slow part) ...")
    nlp = spacy.load("en_core_sci_sm")
    linker = EntityLinker(nlp=nlp, name="scispacy_linker", resolve_abbreviations=True,
                          threshold=0.7, max_entities_per_mention=1, linker_name="umls")
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        linker.to_disk(CACHE)
    except Exception as exc:  # noqa: BLE001
        print("cache skipped:", type(exc).__name__)
    nlp.pipeline.append(("scispacy_linker", linker))

    graph = json.loads((VDH / "data" / "hypergraph.json").read_text(encoding="utf-8"))
    quotes = {}
    for e in graph["hyperedges"]:
        for a in (e.get("tail") or []) + [e.get("head") or {}]:
            q = (a.get("quote") or "").strip() if a else ""
            if len(q) >= 8:
                quotes.setdefault(norm(q), q)
    print(f"unique quotes: {len(quotes)}")

    out = {}
    # 只对短引文做链接（长句里的 NER 结果太杂）
    short = {k: v for k, v in quotes.items() if len(v.split()) <= 12}
    print(f"short quotes to link: {len(short)}")
    for i, (k, text) in enumerate(short.items(), 1):
        doc = nlp(text)
        for ent in doc.ents:
            if ent._.kb_ents:
                cui, score = ent._.kb_ents[0]
                out.setdefault(norm(ent.text), {"cui": cui, "score": round(float(score), 3),
                                                "name": ent.text})
        if i % 100 == 0:
            print(f"  {i}/{len(short)} linked={len(out)}")

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"links: {len(out)} -> {OUT}")


if __name__ == "__main__":
    main()
