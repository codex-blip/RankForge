# RankForge

**A neural re-ranker for product search. It puts the right product first.**

By Manan Kumar

Keyword search finds products that share words with a query, but often puts the wrong one on top. RankForge takes the
query and the products your search already found, scores each pair with a small transformer model, and returns the list
best first. The model is a 32 MB file that runs on a laptop CPU, with no GPU and no API key.

```
query -> your search finds 20-200 products -> RankForge fixes typos, scores each product, sorts -> best first
```

On Amazon's public shopping-search test (8,956 searches):

| | Keyword search (BM25) | RankForge |
|---|---|---|
| Right product at #1 | 62.7% | **74.7%** |
| Ranking score (nDCG, 1.0 = perfect) | 0.820 | **0.867** |

Built with Python, PyTorch, ONNX Runtime, FastAPI and Docker. The full write-up is in the
[technical report](RankForge_Technical_Project_Report.pdf).

## Try it in 2 minutes

```bash
pip install onnxruntime transformers huggingface_hub numpy
python examples/quickstart.py
```

This downloads the model once (about 35 MB) and ranks four products for "iphone 12 case":

```
1. 0.969  Silicone case for iPhone 12, soft touch Apple Black
2. 0.839  Clear case for iPhone 12 Pro Max, shockproof Spigen
3. 0.469  Tempered glass screen protector for iPhone 12 amFilm
4. 0.233  Samsung 25W USB-C fast charger Samsung
```

Scores only compare products within one search; they are not probabilities.

To add it to your own site search, start from [`examples/site_search.py`](examples/site_search.py). It loads the model
once, corrects typos, and gives you a `rerank(query, candidates)` function. The [model card](docs/MODEL_CARD.md)
explains it step by step.

## How it works

1. **Data.** Amazon's Shopping Queries dataset (ESCI), US English. People labelled each product as Exact, Substitute,
   Complement or Irrelevant for a query. Train, dev and test are split by query, so no test search is seen in training.
2. **Baselines.** BM25 keyword search, and LambdaMART (boosted trees) on 14 text features.
3. **Teacher.** Five DeBERTa-v3-base cross-encoders, which read the query and the product together. They are accurate
   but too slow to serve.
4. **Student.** A 33M-parameter MiniLM cross-encoder learns to copy the teacher's scores (knowledge distillation). Each
   training pair uses the score of the teacher model that never saw that query.
5. **Compression.** The student is exported to ONNX with INT8 weights.
6. **Serving.** A FastAPI service corrects typos against the catalogue's vocabulary, then ranks.

## Results

Official ESCI Task 1 test, US: 8,956 queries and 181,701 labelled pairs. The test set was scored once, with the systems
chosen in advance.

| System | nDCG [95% CI] | nDCG@10 | Right at #1 |
|---|---|---|---|
| BM25 on titles | 0.8202 [0.8170, 0.8232] | 0.6942 | 62.7% |
| LambdaMART, 14 text features | 0.8337 [0.8305, 0.8368] | 0.7172 | 65.8% |
| MiniLM, Amazon's training recipe | 0.8544 [0.8513, 0.8573] | 0.7527 | 71.6% |
| **Distilled MiniLM (the served model)** | **0.8674 [0.8643, 0.8703]** | **0.7743** | **74.7%** |
| DeBERTa-v3-base x5 (the teacher) | 0.8877 [0.8849, 0.8905] | 0.8092 | 79.0% |
| LightGBM stack on teacher + MiniLM scores | 0.8883 [0.8855, 0.8910] | 0.8099 | |

- nDCG covers the full candidate list, with gains Exact 1, Substitute 0.1, Complement 0.01, Irrelevant 0. Intervals come
  from 10,000 bootstrap resamples of the queries, and the scores were cross-checked with `pytrec_eval`.
- These are the PyTorch weights. The INT8 file was measured on the dev set only: 0.8654, against 0.8662 before
  compression.
- The stack is not clearly better than the teacher alone: +0.0006 [-0.0003, +0.0014].

What made a difference, measured on 2,001 dev queries:

| Change | Effect on nDCG [95% CI] |
|---|---|
| DeBERTa instead of MiniLM, same inputs | +0.0244 [+0.0197, +0.0292] |
| Adding bullet points to the input (MiniLM) | +0.0068 [+0.0032, +0.0104] |
| Learning from the teacher's scores (MiniLM) | +0.0064 [+0.0038, +0.0090] |
| Correcting typos before ranking, on queries with a typo | +0.0252 [+0.0211, +0.0292] |
| Correcting typos before ranking, on clean queries | +0.0003 [-0.0008, +0.0015], no harm |
| Training on misspelled queries instead | +0.0041 [+0.0019, +0.0062], rejected |

On the same dev queries, the served model (0.8667) also beats two much larger ready-made rerankers used without
fine-tuning: BGE-reranker-v2-m3 (568M parameters, 0.8585) and Qwen3-Reranker-0.6B (596M, 0.8540). Comparisons with
published results are in [`benchmark_position_2026-11-21.md`](docs/analysis/benchmark_position_2026-11-21.md).

## Serving

None of these options needs a GPU or any training. The model files are downloaded and checked by SHA-256.

```bash
# Option 1: Docker (small CPU image, no PyTorch)
docker build -t rankforge . && docker run --rm -p 8000:8000 rankforge

# Option 2: uv, serving packages only (about 200 MB; Linux/macOS shell)
uv venv .venv-serve && sh scripts/serve_requirements.sh
VIRTUAL_ENV=.venv-serve uv pip install --require-hashes -r requirements-serve.txt
PYTHONPATH=src .venv-serve/bin/python -m rankforge.serve.fetch
PYTHONPATH=src .venv-serve/bin/uvicorn rankforge.serve.app:app --port 8000

# Option 3: the full environment, which can also train (installs CUDA PyTorch, several GB)
uv sync --locked && uv run python -m rankforge.serve.fetch && uv run uvicorn rankforge.serve.app:app --port 8000
```

Rank some products:

```bash
curl -X POST localhost:8000/rank -H "Content-Type: application/json" \
  -d '{"query": "usb c cable 6ft", "products": [{"product_id": "a", "title": "Anker USB C cable, 6 ft"},
       {"product_id": "b", "title": "HDMI cable 10 ft"}]}'
```

Each product needs a `product_id` and a `title`; `brand`, `color` and `bullets` are optional. One request can hold up to
200 products. The response lists product ids and scores best first, plus `query_used` (the query after typo correction),
`model` and `latency_ms`. `GET /health` shows whether the service is up and whether typo correction is on.

| Setting | Default | What it does |
|---|---|---|
| `RANKFORGE_MODEL_DIR` | `data/processed/models/onnx/minilm_distil_w10_bullets` | Folder with the model files |
| `RANKFORGE_MODEL_FILE` | `model_int8.onnx` | Which model file to load |
| `RANKFORGE_THREADS` | ONNX Runtime's choice | CPU threads per model call |
| `RANKFORGE_MAX_CONCURRENT` | `1` | Model calls allowed at the same time |
| `RANKFORGE_SPELL` | on | `0` turns typo correction off |

**Speed.** Measured on one 16-core laptop CPU, with client and server on the same machine and a median of 16 products
per request:

| Model | Parallel requests | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|---|
| INT8 | 1 | 69 ms | 232 ms | 255 ms | 217 pairs/s |
| INT8 | 16 | 1,436 ms | 1,784 ms | 1,950 ms | 230 pairs/s |
| fp32 | 1 | 115 ms | 313 ms | 335 ms | 143 pairs/s |

The server runs one model call at a time, so parallel requests wait in line. One process handles about 11 requests per
second; more traffic needs more processes or machines.

### Demo

A local web page where you type a query and one product per line (`title | brand | colour | bullets`):

```bash
uv sync --group demo
uv run --group demo python -m rankforge.serve.demo   # http://127.0.0.1:7860
```

## Limits

- It re-ranks products that another search has found. It does not search a catalogue itself.
- It was trained and tested only on US English, Amazon-style product search. Images, price and stock are not used.
- Queries with "without" or "not" are the hardest group for every system tested.
- The typo tests use made-up one-letter mistakes, not real customer typos. The corrector skips words with digits or
  attached punctuation, and can wrongly "fix" rare names and non-English words ("llaves" becomes "leaves").
- The human labels are noisy, which limits how high any score can go.
- There is no authentication, rate limiting or monitoring, and speed was never measured over a network.

## Train it yourself

You need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. On an RTX 4060, each DeBERTa model takes about 30-35
minutes and each MiniLM fold about 5-6 minutes.

```bash
sudo apt-get install -y libgomp1               # Linux only, needed by LightGBM
uv sync --locked
uv run python -m rankforge.data.download       # about 1.16 GB, resumable
uv run python -m rankforge.data.ingest         # clean US tables and the train/dev/test split
uv run python -m rankforge.features.build      # 14 text features
uv run pytest -q && uv run ruff check src tests

# Teacher: 5 DeBERTa models, plus 5 MiniLM models for the stack
for k in 0 1 2 3 4; do
  uv run python -m rankforge.cross.oof --model microsoft/deberta-v3-base --fields title,brand,color,bullets \
      --lr 2e-5 --warmup-steps 1000 --fold $k --name deberta_oof
  uv run python -m rankforge.cross.oof --fold $k --name minilm_oof
done
uv run python -m rankforge.ltr.stack           # combine the scores, report on dev

# Student: distil, build the typo vocabulary, then export to INT8 ONNX
uv run python -m rankforge.cross.finetune --teacher deberta_oof --teacher-weight 1.0 \
    --fields title,brand,color,bullets --name minilm_distil_w10_bullets
uv run python -m rankforge.serve.spell build
uv run python -m rankforge.serve.onnx_export minilm_distil_w10_bullets
```

The test split is locked in code, so use dev for every choice.

## Project layout

| Path | What is there |
|---|---|
| `src/rankforge/data`, `features`, `retrieval` | Download, clean and split the data; text features; BM25 |
| `src/rankforge/ltr`, `dense`, `cross` | LambdaMART and stacking; two-tower model; cross-encoders and distillation |
| `src/rankforge/eval` | Metrics, confidence intervals, error analysis, typo tests, the final test run |
| `src/rankforge/serve` | API, typo correction, ONNX export, model download, demo, load test |
| `examples/` | Standalone scripts to copy into your own project |
| `site/` | Static project page |
| `docs/` | [Model card](docs/MODEL_CARD.md), [lab notebook](docs/lab_notebook.md), lessons (`learn/`), audits (`analysis/`) |

## Licence and data

Apache-2.0, see [LICENSE](LICENSE). Data: [Shopping Queries Dataset](https://github.com/amazon-science/esci-data)
(Reddy et al., 2022), Apache-2.0.

## Inspired by

RankForge is inspired by [jasirjru/shoprank](https://github.com/jasirjru/shoprank) by Jasir Abdul Hameed. The code is
adapted from that project under Apache-2.0, and the
[published model](https://huggingface.co/jasirjru/shoprank-reranker-minilm-int8) and the results and speed measurements
above come from it. The lab notebook, the audits and older changelog entries are its original records, so they still use
the name `shoprank`.
