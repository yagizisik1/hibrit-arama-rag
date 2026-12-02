"""Dense indeksi kurar. Her aşama AYRI süreçte (torch ve faiss aynı süreçte çökmesin).
  python scripts/build_index.py --model bge|minilm
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))
env.pop("KMP_DUPLICATE_LIB_OK", None)

STAGE_FAISS = """
from hybridrag.data.loader import load_dataset
from hybridrag.retrieval.dense import DenseRetriever
import sys
r = DenseRetriever(sys.argv[1]); r.index(load_dataset().corpus); print('faiss', r.save(), r.index_.ntotal)
"""

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="bge")
a = ap.parse_args()
sys.path.insert(0, str(ROOT / "src"))
from hybridrag.retrieval.dense import MODELS, encode_docs_subprocess, EMB_DIR, slug  # noqa: E402  (torch yok)

model = MODELS.get(a.model, a.model)
out = EMB_DIR / f"{slug(model)}_docs.npy"
if not out.exists():
    print("1/2 encode (torch süreci)")
    encode_docs_subprocess(model, out)
print("2/2 faiss (ayrı süreç)")
subprocess.run([sys.executable, "-c", STAGE_FAISS, model], check=True, env=env)
