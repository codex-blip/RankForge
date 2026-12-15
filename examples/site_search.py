"""Use RankForge inside your own site search: your search finds candidates, RankForge puts the best first.

    pip install onnxruntime transformers huggingface_hub numpy
    python site_search.py

    shopper's query -> fix typos (optional) -> your search finds 20-200 candidates
                    -> RankForge re-orders them -> show them best first

Load the model ONCE when your server starts (not per request). On a laptop CPU one search of ~16 products
takes about 70 ms (median). RankForge re-ranks; it does not search your catalogue.
"""
from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

FIELDS = ("title", "brand", "color", "bullets")  # the order the model was trained with
MAX_LENGTH = 128
LETTERS = "abcdefghijklmnopqrstuvwxyz"

# ---- load once, at server start ----
PATH = snapshot_download("jasirjru/shoprank-reranker-minilm-int8")
TOKENIZER = AutoTokenizer.from_pretrained(PATH)
MODEL = ort.InferenceSession(f"{PATH}/model_int8.onnx", providers=["CPUExecutionProvider"])
with open(f"{PATH}/spell_vocab.json", encoding="utf-8") as f:
    VOCAB: dict[str, int] = json.load(f)  # word -> count in 1.2M Amazon product titles, brands and colours


def product_text(product: dict) -> str:
    """Exactly the text the model was trained on: the fields joined by single spaces, missing ones left out."""
    return " ".join(str(product[f]) for f in FIELDS if product.get(f)).strip()


def fix_typos(query: str) -> str:
    """Same rule as the RankForge API: a word of 4+ letters seen fewer than 5 times in the catalogue is replaced
    by the most frequent catalogue word exactly one edit away (delete, insert, replace, or swap two neighbours),
    but only if that word is at least 10x more frequent. Words with digits or symbols are never changed."""
    def fix(word: str) -> str:
        low = word.lower()
        if len(word) < 4 or not word.isalpha() or not word.isascii() or VOCAB.get(low, 0) >= 5:
            return word
        splits = [(low[:i], low[i:]) for i in range(len(low) + 1)]
        edits = ({a + b[1:] for a, b in splits if b}
                 | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
                 | {a + c + b[1:] for a, b in splits if b for c in LETTERS}
                 | {a + c + b for a, b in splits for c in LETTERS})
        options = [w for w in edits if w != low and VOCAB.get(w, 0) >= 5]
        if not options:
            return word
        best = max(options, key=lambda w: (VOCAB[w], w))
        return best if VOCAB[best] >= 10 * max(1, VOCAB.get(low, 0)) else word

    words = query.split()
    fixed = [fix(w) for w in words]
    return query if fixed == words else " ".join(fixed)


def rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Return the candidates best first, each with a 'score' (higher = better match; compare within one query)."""
    if not candidates:
        return []
    texts = [product_text(p) for p in candidates]
    inputs = TOKENIZER([query] * len(texts), texts, truncation=True, max_length=MAX_LENGTH,
                       padding=True, return_tensors="np")
    scores = MODEL.run(["logits"], {k: v.astype(np.int64) for k, v in inputs.items()})[0].ravel()
    ranked = sorted(zip(scores, range(len(candidates))), key=lambda s: -s[0])
    return [{**candidates[i], "score": round(float(score), 3)} for score, i in ranked]


def search(query: str) -> list[dict]:
    """Your search endpoint. Replace `your_search` with your own keyword / vector / database search."""
    query = fix_typos(query)
    candidates = your_search(query, limit=50)
    return rerank(query, candidates)


def your_search(query: str, limit: int) -> list[dict]:
    """Stand-in for your existing search; returns products in the order your search found them."""
    return [
        {"id": "a1", "title": "HDMI cable 10 ft, 4K", "brand": "AmazonBasics"},
        {"id": "b2", "title": "USB C wall charger 20W", "brand": "Apple", "color": "White"},
        {"id": "c3", "title": "Anker USB C to USB C cable, 6 ft, braided", "brand": "Anker", "color": "Black"},
        {"id": "d4", "title": "USB C cable 3 ft, 2 pack", "brand": "Amazon Basics"},
    ][:limit]


if __name__ == "__main__":
    typed = "usb c cbale 6ft"
    print(f"typed: {typed!r} -> searched: {fix_typos(typed)!r}")
    for rank, product in enumerate(search(typed), start=1):
        print(f"{rank}. {product['score']:.3f}  {product['title']} ({product.get('brand', '')})")
