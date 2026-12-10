"""离线神经共指标注（可选，需单独环境）。

主环境只装 transformers，不装 fastcoref；共指模型放在独立 venv 里跑，
产物写到 ``out/coref.json``，语义层通过 ``--coref-cache`` 读取。

准备：
    python -m venv .venv-coref
    .venv-coref\\Scripts\\pip install fastcoref "transformers<5" "datasets<3" protobuf sentencepiece
    # 模型文件（config.json / pytorch_model.bin / vocab.json / merges.txt / tokenizer.json）
    # 从 hf-mirror.com/biu-nlp/f-coref 下载到 work/models/f-coref

运行：
    .venv-coref\\Scripts\\python.exe tools/coref_annotate.py
"""
import hashlib
import json
from pathlib import Path

from fastcoref import FCoref

VDH = Path(r"C:\zhuangji\GRM\12月工作\VDH")
MODEL = r"C:\zhuangji\GRM\12月工作\work\models\f-coref"
OUT = VDH / "out" / "coref.json"

PRONOUN_HINTS = ("these patients", "such patients", "those patients", "this population",
                 "these individuals", "such individuals")


def key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main():
    graph = json.loads((VDH / "data" / "hypergraph.json").read_text(encoding="utf-8"))
    texts = {}
    for e in graph["hyperedges"]:
        # 代词几乎只出现在推荐句周围的小节文字里（support_text），而不是推荐句本身
        for field in ("support_text", "text"):
            t = (e.get(field) or "").strip()
            if len(t) >= 80:
                texts.setdefault(key(t), t)
                break
    print(f"unique rule texts: {len(texts)}")

    model = FCoref(model_name_or_path=MODEL, device="cpu")
    keys = list(texts)
    preds = model.predict(texts=[texts[k] for k in keys])

    out = {}
    resolved = 0
    for k, pred in zip(keys, preds):
        rows = []
        for cluster in pred.get_clusters(as_strings=False):
            spans = [(int(s), int(e)) for s, e in cluster]
            pron = [(s, e) for s, e in spans if any(h in pred.text[s:e].lower() for h in PRONOUN_HINTS)]
            ants = [(s, e) for s, e in spans if (s, e) not in pron]
            if not pron or not ants:
                continue
            for ps, pe in pron:
                rows.append({
                    "pronoun": pred.text[ps:pe],
                    "antecedent": pred.text[ants[0][0]:ants[0][1]],
                    "pronoun_span": [ps, pe],
                    "antecedent_span": list(ants[0]),
                })
                resolved += 1
        if rows:
            out[k] = rows

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"texts with coref: {len(out)}, resolved mentions: {resolved} -> {OUT}")


if __name__ == "__main__":
    main()
