# Model card: RankForge served re-ranker (`minilm_distil_w10_bullets`, INT8 ONNX)

## What it does
Given a shopping query and a list of candidate products (title, optional brand, colour, bullet points), it
scores each product's relevance so the list can be sorted best first. It re-ranks; it does not retrieve.

## Model
- Architecture: cross-encoder, MiniLM-L12 (`cross-encoder/ms-marco-MiniLM-L-12-v2` start point), 33M
  parameters, one output score. Input: `query [SEP] title brand colour bullets`, cut at 128 tokens.
- Training: ESCI Task 1 train, US English, 323,302 pairs (~16,000 queries, ~77% of the official training
  queries; the rest is dev, dev2 and a 10% early-stopping hold-out). Target (knowledge distillation): for each
  pair, the score of the DeBERTa-v3-base fold model that never saw that query (out-of-fold), MSE loss,
  1 epoch, lr 7e-6 with 5,000 linear warm-up steps, batch 32, bf16, seed 42.
- Serving: ONNX Runtime, transformer kernel fusion, dynamic INT8 weights (per channel), 32 MB file.

## Evaluation
| Data | Metric | Value |
|---|---|---|
| Official ESCI Task 1 test, US (8,956 queries), PyTorch model | nDCG, full list | 0.8674 [0.8643, 0.8703] |
| same | nDCG@10 | 0.7743 [0.7702, 0.7783] |
| dev (2,001 held-out training queries), INT8 ONNX | nDCG, full list | 0.8654 (fp32 ONNX 0.8662) |
Gains: Exact 1, Substitute 0.1, Complement 0.01, Irrelevant 0. 95% CIs: query bootstrap.
For comparison on the same test: BM25 0.8202, Amazon's MiniLM recipe 0.8544, the DeBERTa teacher 0.8877.
Ready-made rerankers, zero-shot on dev (same product text): BGE-reranker-v2-m3 (568M) 0.8585 and
Qwen3-Reranker-0.6B (596M) 0.8540, both below this model's 0.8667 (paired CIs exclude 0), at 17x its size.

## Speed (laptop CPU, 16 threads, one model call at a time)
p50 69 ms, p95 232 ms for one request of ~16 candidates; 217-230 pairs/s (~11 requests/s) per process.

## Quick start (any computer, CPU only, no API key)

1. Install four libraries (Python 3.10 or newer):
   ```bash
   pip install onnxruntime transformers huggingface_hub numpy
   ```
2. Run this (also in the GitHub repo as `examples/quickstart.py`):
   ```python
   import numpy as np
   import onnxruntime as ort
   from huggingface_hub import snapshot_download
   from transformers import AutoTokenizer

   # Download the model once (about 35 MB); later runs use the saved copy and work offline.
   path = snapshot_download("jasirjru/shoprank-reranker-minilm-int8")
   tokenizer = AutoTokenizer.from_pretrained(path)
   model = ort.InferenceSession(f"{path}/model_int8.onnx", providers=["CPUExecutionProvider"])

   query = "iphone 12 case"
   # One text per product: title, brand, colour, bullets joined by single spaces (leave out what you don't have).
   products = [
       "Samsung 25W USB-C fast charger Samsung",
       "Tempered glass screen protector for iPhone 12 amFilm",
       "Clear case for iPhone 12 Pro Max, shockproof Spigen",
       "Silicone case for iPhone 12, soft touch Apple Black",
   ]

   inputs = tokenizer([query] * len(products), products, truncation=True, max_length=128,
                      padding=True, return_tensors="np")
   scores = model.run(["logits"], {k: v.astype(np.int64) for k, v in inputs.items()})[0].ravel()

   for rank, (score, product) in enumerate(sorted(zip(scores, products), reverse=True), start=1):
       print(f"{rank}. {score:.3f}  {product}")  # higher score = better match
   ```
3. Output:
   ```
   1. 0.969  Silicone case for iPhone 12, soft touch Apple Black
   2. 0.839  Clear case for iPhone 12 Pro Max, shockproof Spigen
   3. 0.469  Tempered glass screen protector for iPhone 12 amFilm
   4. 0.233  Samsung 25W USB-C fast charger Samsung
   ```
   The exact match comes first, then the near-substitute, the accessory, and the unrelated product. Scores compare
   products within one query; they are not probabilities.

## Use it in your own site search

RankForge re-ranks; it does not search your catalogue. Your existing search (keyword, vector or database) finds the
candidates, and RankForge puts the best one first:

```
shopper's query -> fix typos (optional) -> your search finds 20-200 candidates
                -> RankForge re-orders them -> show them best first
```

A complete, runnable file is `examples/site_search.py` in the GitHub repo. The core, for products stored as
dictionaries:

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

# Load ONCE when your server starts, not on every request.
PATH = snapshot_download("jasirjru/shoprank-reranker-minilm-int8")
TOKENIZER = AutoTokenizer.from_pretrained(PATH)
MODEL = ort.InferenceSession(f"{PATH}/model_int8.onnx", providers=["CPUExecutionProvider"])
FIELDS = ("title", "brand", "color", "bullets")  # the order the model was trained with


def product_text(product: dict) -> str:
    """Exactly the text the model was trained on: the fields joined by single spaces, missing ones left out."""
    return " ".join(str(product[f]) for f in FIELDS if product.get(f)).strip()


def rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Return the candidates best first, each with a 'score' (higher = better match)."""
    if not candidates:
        return []
    texts = [product_text(p) for p in candidates]
    inputs = TOKENIZER([query] * len(texts), texts, truncation=True, max_length=128,
                       padding=True, return_tensors="np")
    scores = MODEL.run(["logits"], {k: v.astype(np.int64) for k, v in inputs.items()})[0].ravel()
    ranked = sorted(zip(scores, range(len(candidates))), key=lambda s: -s[0])
    return [{**candidates[i], "score": round(float(score), 3)} for score, i in ranked]


# In your search endpoint:
#   results = rerank(query, your_search(query, limit=50))
```

What to expect:
- **Speed:** on a laptop CPU, one search of about 16 products takes about 70 ms (median), roughly 230 products
  per second per process. No GPU needed.
- **Input:** text only (title, brand, colour, bullets). Images are not used. Longer inputs are cut at 128 tokens.
- **Fit:** trained on English Amazon-style product search. Test it on your own searches first; for the best
  results, fine-tune it on your own search data with the training code in the GitHub repo.

## Optional: fix typos before ranking

One typo in a query costs the ranker about 0.026 dev nDCG; correcting the query first wins back 87-90% of that.
The download already contains `spell_vocab.json` (word counts from 1.2M Amazon product titles, brands and
colours). `fix_typos` below applies the same rule as the RankForge API; it gave identical output to the API's
corrector on all 33,873 dev queries it was checked on (clean and with injected typos):

```python
import json

with open(f"{PATH}/spell_vocab.json", encoding="utf-8") as f:
    VOCAB = json.load(f)  # word -> count in the catalogue
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def fix_typos(query: str) -> str:
    """A word of 4+ letters seen fewer than 5 times in the catalogue is replaced by the most frequent catalogue
    word exactly one edit away (delete, insert, replace, or swap two neighbours), but only if that word is at
    least 10x more frequent. Words with digits or symbols are never changed."""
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


print(fix_typos("usb c cbale 6ft"))  # usb c cable 6ft
```
Known misses: misspellings that are common in product titles stay ("wirless"), and rare non-English words or names
can be changed into English words ("llaves" -> "leaves", "nivda" -> "nivea").

## Run the full ranking API instead

The GitHub repo serves the same model as an HTTP API (`POST /rank`) with input checks, typo correction and request
limits built in: see "Serving" in its README (Docker, or a light install without PyTorch).

## Files and checksums
Published files (identical in both places, SHA-256 in `SHA256SUMS`): `model_int8.onnx`, `tokenizer.json`,
`tokenizer_config.json`, `serving.json` (input fields, max length), `quality.json` (dev results), and since
v1.1 `spell_vocab.json` (catalogue word counts for query spell correction).
- Hugging Face: https://huggingface.co/jasirjru/shoprank-reranker-minilm-int8
- GitHub release v1.1: https://github.com/jasirjru/shoprank/releases/tag/v1.1
- In the GitHub repo: `uv run python -m rankforge.serve.fetch` downloads them into the folder the API reads and
  checks every SHA-256.

## Intended use
Re-ranking a short candidate list (up to 200 products) for English product-search queries, e.g. after a
keyword or vector retrieval step. A teaching and portfolio project, not a production system.

## Not intended / known limits
- Other languages (ES, JP data exist in ESCI but were not used), other domains than Amazon-style products.
- Retrieval from a full catalogue: it must be given candidates.
- The ranker alone is sensitive to typos: one swapped letter pair in the longest query word lowers dev nDCG
  from 0.8654 to 0.8392 (INT8). Since v1.1 the API corrects the query first against the catalogue vocabulary
  (`spell_vocab.json`, one-edit corrections), which wins back 87-90% of the loss on dev and dev2 with no harm
  to clean queries; misspellings common in titles are not fixed, and rare non-English words can be wrongly
  "corrected"; words with attached punctuation or digits are left alone. The vocabulary is built from the
  titles, brands and colours of all 1.2M catalogue products (product text only, no labels or queries). Missing
  brand, colour and bullets cost ~0.01; upper/lower case makes no difference.
- Weaker on negation queries ("without", "not"): dev nDCG 0.8378 on 158 such queries vs 0.8667 overall. The
  model does read the negation word (deleting it changes the ranking a lot), so the cause is something else.
- Labels are noisy (ESCI paper: 91% annotator agreement). In a 100-pair sample chosen to find errors (the
  teacher's most extreme disagreements, judged by an LLM reviewer and spot-checked), 75 labels looked wrong.
  Label noise limits how high nDCG can go; how high exactly was not measured.
- Scores are relevance scores for ranking within one query, not calibrated probabilities; do not compare
  them across queries or use them as thresholds without calibration.
- Bias and safety: trained on Amazon US queries and human labels, it inherits their brand and popularity
  patterns; no fairness analysis was done.

## Data and licence
Shopping Queries Dataset (Reddy et al., 2022), Apache-2.0. Base model `cross-encoder/ms-marco-MiniLM-L-12-v2`
(Apache-2.0). Teacher `microsoft/deberta-v3-base` (MIT).
