"""Quick start: download RankForge from Hugging Face and rank products for one search (CPU only, no API key).

    pip install onnxruntime transformers huggingface_hub numpy
    python quickstart.py
"""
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
