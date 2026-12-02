"""R1 regresyonu: faiss + torch aynı süreçte macOS'ta OpenMP ile çöküyor.
Çözüm mimarisi: torch ayrı süreçte, faiss ana süreçte, OMP_NUM_THREADS=1, KMP_DUPLICATE_LIB_OK yok."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _env(**extra):
    e = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1")
    e.pop("KMP_DUPLICATE_LIB_OK", None)
    e.update(extra)
    return e


def test_kmp_workaround_not_used_in_project_code():
    for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")):
        txt = p.read_text()
        for line in txt.splitlines():
            if "KMP_DUPLICATE_LIB_OK" in line:
                # yalnız onu kaldıran satır (pop) olabilir
                assert ".pop(" in line, f"{p}: {line}"


def test_faiss_works_with_omp_1_and_torch_in_separate_process():
    """Ana süreç faiss kullanır, torch'u alt süreç kullanır; ikisi de hatasız biter."""
    code = (
        "import numpy as np, faiss, subprocess, sys\n"
        "i = faiss.IndexFlatIP(8); x = np.random.rand(20, 8).astype('float32'); i.add(x)\n"
        "assert i.search(x[:2], 3)[1].shape == (2, 3)\n"
        "r = subprocess.run([sys.executable, '-c', 'import torch; print(float((torch.rand(4)@torch.rand(4)).abs()>=0))'],"
        " capture_output=True, text=True)\n"
        "assert r.returncode == 0, r.stderr\n"
        "assert 'torch' not in sys.modules\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], env=_env(), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    assert "ok" in r.stdout


def test_query_encoder_worker_returns_normalized_vectors():
    from hybridrag.retrieval.dense import QueryEncoder

    enc = QueryEncoder("BAAI/bge-small-en-v1.5")
    try:
        v = enc.encode(["gene expression in cancer", "gene expression in cancer", "vitamin D"])
    finally:
        enc.close()
    assert v.shape == (3, 384)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert np.allclose(v[0], v[1])
    assert "torch" not in sys.modules  # ana süreçte torch yok
