"""Tek giriş noktası: API (FastAPI) ve arayüzü (Streamlit) birlikte açar.

    python main.py                 # gerçek indeks (SciFact), API :8000, arayüz :8501
    python main.py --mock          # küçük örnek veri, model indirmeden
Ctrl+C ikisini de kapatır.
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from importlib.util import find_spec
from pathlib import Path

# Windows'ta borulu/yönlendirilmiş çıktı cp1252 olabilir; Türkçe karakterler çökertmesin
for _akim in (sys.stdout, sys.stderr):
    if hasattr(_akim, "reconfigure"):
        _akim.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"


def port_dolu(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((HOST, port)) == 0


def cevap_veriyor(url: str) -> bool:
    try:
        # yerel adrese sistem proxy'si üzerinden gitme
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=2).close()
        return True
    except OSError:
        return False


def baslat(args: list, env: dict) -> subprocess.Popen:
    # POSIX'te ayrı süreç grubu: kapatırken torch alt süreçleri de birlikte kapanır
    return subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT, env=env,
                            start_new_session=os.name == "posix")


def sinyal(p: subprocess.Popen, sig: int) -> None:
    try:
        if os.name == "posix":
            os.killpg(p.pid, sig)
        elif p.poll() is None:
            p.terminate()
    except (ProcessLookupError, PermissionError):
        pass  # zaten kapanmış


def kapat(surecler: list) -> None:
    for p in surecler:
        sinyal(p, signal.SIGTERM)
    for p in surecler:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sinyal(p, getattr(signal, "SIGKILL", signal.SIGTERM))
            p.wait()


def bekle(url: str, surecler: list) -> None:
    """url cevap verene kadar bekler; süreçlerden biri kapanırsa çıkar."""
    while not cevap_veriyor(url):
        kontrol(surecler)
        time.sleep(0.5)


def kontrol(surecler: list) -> None:
    for p in surecler:
        if p.poll() is not None:
            sys.exit(f"Bir süreç beklenmedik şekilde kapandı (kod {p.returncode}). Yukarıdaki çıktıya bak.")


def durdur(*_):
    raise KeyboardInterrupt


def main() -> None:
    ap = argparse.ArgumentParser(description="Hibrit arama ve RAG: API + arayüz")
    ap.add_argument("--api-port", type=int, default=8000)
    ap.add_argument("--ui-port", type=int, default=8501)
    ap.add_argument("--mock", action="store_true", help="küçük örnek veriyle aç (HRAG_BACKEND=mock)")
    ap.add_argument("--no-browser", action="store_true", help="tarayıcıyı kendiliğinden açma")
    a = ap.parse_args()

    eksik = [m for m in ("fastapi", "uvicorn", "streamlit") if find_spec(m) is None]
    if eksik:
        sys.exit(f"Eksik paket: {', '.join(eksik)}. Sanal ortamı etkinleştirip "
                 "`pip install -r requirements.txt` çalıştır.")
    for ad, port, secenek in (("API", a.api_port, "--api-port"), ("Arayüz", a.ui_port, "--ui-port")):
        if port_dolu(port):
            sys.exit(f"{ad} portu {port} kullanımda. Açık olanı kapat ya da {secenek} ile başka port ver.")

    api_url, ui_url = f"http://{HOST}:{a.api_port}", f"http://localhost:{a.ui_port}"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "src")]))
    env["HRAG_BACKEND"] = "mock" if a.mock else os.environ.get("HRAG_BACKEND") or "real"
    env["HRAG_API"] = api_url  # arayüz bu betiğin açtığı API'ye bağlanır
    env["PYTHONUTF8"] = "1"  # alt süreçler (uvicorn, streamlit) de UTF-8 yazsın
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "1"  # faiss + torch çökmesine karşı (README)

    for ad in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, ad):
            signal.signal(getattr(signal, ad), durdur)

    surecler: list = []
    try:
        print(f"API açılıyor (backend={env['HRAG_BACKEND']})...", flush=True)
        if env["HRAG_BACKEND"] == "real":
            print("İlk çalıştırmada veri ve modeller indirilir, indeks kurulur; birkaç dakika sürebilir.", flush=True)
        surecler.append(baslat(["uvicorn", "api.main:app", "--host", HOST, "--port", str(a.api_port)], env))
        bekle(f"{api_url}/health", surecler)
        surecler.append(baslat(["streamlit", "run", "ui/app.py", "--server.port", str(a.ui_port),
                                "--server.headless", "true", "--browser.gatherUsageStats", "false"], env))
        bekle(f"{ui_url}/_stcore/health", surecler)
        print(f"\nHazır.\n  Arayüz: {ui_url}\n  API:    {api_url}/docs\nKapatmak için Ctrl+C.\n", flush=True)
        if not cevap_veriyor("http://127.0.0.1:11434/api/tags"):
            print("Not: Ollama kapalı. Arama ve karşılaştırma çalışır; RAG sekmesi için `ollama serve` "
                  "ve `ollama pull qwen2.5:3b` gerekir.", flush=True)
        if not a.no_browser:
            webbrowser.open(ui_url)
        while True:
            kontrol(surecler)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nKapatılıyor...", flush=True)
    finally:
        for ad in ("SIGINT", "SIGTERM", "SIGHUP"):  # ikinci Ctrl+C kapatmayı yarıda kesmesin
            if hasattr(signal, ad):
                signal.signal(getattr(signal, ad), signal.SIG_IGN)
        kapat(surecler)


if __name__ == "__main__":
    main()
