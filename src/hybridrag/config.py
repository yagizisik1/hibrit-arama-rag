"""Ortak ayarlar. Değerler Faz 0'da sabitlendi; deney sonuçlarına bakarak değiştirme."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "indexes"
RESULTS_DIR = ROOT / "results"

DATASET_NAME = "beir/scifact/test"

# BM25
BM25_K1 = 1.2
BM25_B = 0.75

# Birleştirme / arama
RRF_K = 60
TOP_K = 100

# Modeller
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "qwen2.5:3b"  # Ollama; prompt ve cevap İngilizce
OLLAMA_HOST = "http://127.0.0.1:11434"
