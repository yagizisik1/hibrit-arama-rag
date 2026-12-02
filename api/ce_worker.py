"""Cross-Encoder işçi süreci (torch burada, faiss API sürecinde; R1).

stdin/stdout JSON satırları: {"pairs": [[sorgu, metin], ...]} -> {"scores": [...]}
Başlatma API tarafından yapılır: python -m api.ce_worker
"""
import json
import sys


def main():
    from sentence_transformers import CrossEncoder

    from hybridrag.config import CROSS_ENCODER_MODEL

    m = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512, device="cpu")
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        pairs = json.loads(line)["pairs"]
        s = m.predict([tuple(p) for p in pairs], batch_size=32, show_progress_bar=False)
        print(json.dumps({"scores": [float(x) for x in s]}), flush=True)


if __name__ == "__main__":
    main()
