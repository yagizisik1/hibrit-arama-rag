"""Streamlit arayüzü (3 sekme). Başlatma: streamlit run ui/app.py
API adresi: HRAG_API (varsayılan http://127.0.0.1:8000). Arayüz Türkçe, veri/cevap İngilizce.
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st

API = os.environ.get("HRAG_API", "http://127.0.0.1:8000")
RESULTS = Path(__file__).resolve().parents[1] / "results"
YONTEM = {"BM25": "bm25", "Yoğun (dense)": "dense", "Hibrit (RRF)": "hybrid"}

st.set_page_config(page_title="Hibrit Arama ve RAG", layout="wide")
st.title("Hibrit Arama ve RAG")


ZAMAN_ASIMI = float(os.environ.get("HRAG_TIMEOUT", "150"))  # API'nin Ollama süresinden (120 sn) sonra vazgeç
MAX_CHARS = 2000


def hata_metni(detail):
    """API `detail` alanını sade Türkçe cümleye çevirir; sorguyu yankılamaz."""
    if isinstance(detail, list):  # FastAPI 422: [{"loc":..., "msg":..., "input":...}]
        parcalar = []
        for d in detail:
            msg = str(d.get("msg", "")) if isinstance(d, dict) else ""
            if "at most" in msg or "too long" in msg:
                parcalar.append(f"Sorgu en fazla {MAX_CHARS} karakter olabilir.")
            elif "at least" in msg or "too short" in msg:
                parcalar.append("Sorgu boş olamaz.")
            else:
                parcalar.append("İstek geçersiz, girdiyi kontrol et.")
        return " ".join(dict.fromkeys(parcalar)) or "İstek geçersiz, girdiyi kontrol et."
    msg = str(detail)
    if any(x in msg for x in ("urlopen", "Errno", "Traceback", "HTTPConnectionPool")):
        return "Servis şu an cevap veremiyor. Biraz sonra tekrar dene."
    return msg


def api(path, payload=None):
    try:
        r = requests.post(f"{API}{path}", json=payload, timeout=ZAMAN_ASIMI) if payload is not None else requests.get(f"{API}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.Timeout:
        st.error("Cevap zamanında gelmedi. Ollama yavaş olabilir, biraz sonra tekrar dene.")
    except requests.ConnectionError:
        st.error(f"API'ye ulaşılamıyor ({API}). API'yi `uvicorn api.main:app --port 8000` ile aç; "
                 "gerçek indeks için `HRAG_BACKEND=real` ile başlat. Farklı bir adresteyse arayüzü "
                 "`HRAG_API=http://adres:port streamlit run ui/app.py` ile aç.")
    except requests.HTTPError as e:
        try:
            detail = e.response.json().get("detail", "")
        except (ValueError, AttributeError):
            detail = ""
        st.error(f"API hatası: {hata_metni(detail) if detail else 'istek tamamlanamadı (' + str(e.response.status_code) + ').'}")
    except (requests.RequestException, ValueError):
        st.error("Beklenmeyen bir sorun oldu. Biraz sonra tekrar dene.")
    return None


def ozet(h, n=200):
    t = " ".join((h.get("text") or h["snippet"]).split())
    if len(t) <= n:
        return t
    return t[:n].rsplit(" ", 1)[0].rstrip(",;:.") + "…"


def turkce_mi(q):
    return any(c in q for c in "çğıöşüÇĞİÖŞÜ")


def dil_uyarisi(q):
    if turkce_mi(q):
        st.warning("Sorgun Türkçe görünüyor. Veri seti ve modeller İngilizce olduğu için sonuçlar zayıf çıkabilir; sorguyu İngilizce yaz.")


ESLESME_YOK = "Eşleşen sonuç bulunamadı (İngilizce deneyin)."
DIL_NOTU = "Not: Veri seti ve modeller İngilizce. Sorguyu İngilizce yaz; Türkçe sorgularda sonuçlar zayıf olur."


def kart(h, i):
    with st.container(border=True):
        st.markdown(f"**{i}. {h['title'].strip()}**  ·  skor `{h['score']}`  ·  `{h['doc_id']}`")
        st.write(ozet(h))


h = api("/health")
if not h:
    st.stop()
st.caption(f"API durumu: {h['status']} · backend: {h['backend']} · belge sayısı: {h['docs']}")
if h["backend"] == "mock":
    st.info("Şu an örnek (mock) veriyle çalışıyor. Gerçek indeks için API'yi HRAG_BACKEND=real ile aç.")

st.info("Arayüz Türkçe, ama veri seti (SciFact) ve modeller İngilizce: sorgularını İngilizce yaz.")
st.caption("Veri seti SciFact (BEIR), bilimsel/biyotıp ve sağlık alanından iddialar ve makale özetleri içerir. Yöntem (BM25, dense, RRF, RAG) alan bağımsızdır; proje yönergesi 4.1'de belirli bir alan şartı yoktur, SciFact seçimimizdir.")

tab1, tab2, tab3 = st.tabs(["Arama", "Karşılaştırma", "RAG"])

with tab1:
    with st.form("arama"):
        q = st.text_input("Sorgu", max_chars=MAX_CHARS, placeholder="vitamin D bone density")
        c1, c2, c3 = st.columns(3)
        yontem = c1.selectbox("Yöntem", list(YONTEM))
        k = c2.slider("Sonuç sayısı", 1, 10, 5)
        rr = c3.checkbox("Yeniden sırala (rerank)")
        st.caption(DIL_NOTU)
        git = st.form_submit_button("Ara")
    if git:
        st.session_state.pop("son_arama", None)
        if not q.strip():
            st.warning("Lütfen bir sorgu yaz.")
        else:
            dil_uyarisi(q)
            with st.spinner("Aranıyor..."):
                d = api("/search", {"query": q, "method": YONTEM[yontem], "rerank": rr, "top_k": k})
            if d:
                st.session_state["son_arama"] = (YONTEM[yontem], d)
    elif "son_arama" in st.session_state:  # başka sekmedeki gönderimde sonuç kaybolmasın
        son = st.session_state["son_arama"]
        if turkce_mi(son[1].get("query", "")):
            dil_uyarisi(son[1]["query"])
    if "son_arama" in st.session_state:
        m, d = st.session_state["son_arama"]
        if not d["hits"]:
            st.info("Sonuç bulunamadı.")
        elif m == "bm25" and all(x["score"] == 0 for x in d["hits"]):
            st.info(ESLESME_YOK)
        else:
            for i, x in enumerate(d["hits"], 1):
                kart(x, i)

with tab2:
    with st.form("karsilastir"):
        q2 = st.text_input("Sorgu", key="q2", max_chars=MAX_CHARS, placeholder="breast cancer gene")
        rr2 = st.checkbox("Yeniden sırala (rerank)", key="rr2")
        st.caption(DIL_NOTU)
        git2 = st.form_submit_button("Karşılaştır")
    if git2:
        st.session_state.pop("son_karsilastirma", None)
        if not q2.strip():
            st.warning("Lütfen bir sorgu yaz.")
        else:
            dil_uyarisi(q2)
            with st.spinner("Karşılaştırılıyor..."):
                d = api("/compare", {"query": q2, "rerank": rr2, "top_k": 5})
            if d:
                st.session_state["son_karsilastirma"] = d
    if "son_karsilastirma" in st.session_state:
        d = st.session_state["son_karsilastirma"]
        cols = st.columns(3)
        for col, (ad, m) in zip(cols, YONTEM.items()):
            with col:
                st.subheader(ad)
                hits = d["results"][m]
                if m == "bm25" and (not hits or all(x["score"] == 0 for x in hits)):
                    st.info(ESLESME_YOK)
                    continue
                for i, x in enumerate(hits, 1):
                    kart(x, i)
    st.divider()
    st.subheader("NDCG@10 sonuçları")
    # results/*.json düz biçimde: {"ndcg_at_10": ..., "method": "bm25", "n_queries": 300, ...}
    rows, gorulen = [], set()
    for f in sorted(RESULTS.glob("*.json")):
        try:
            v = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if isinstance(v, dict) and "ndcg_at_10" in v:
            # bm25_scratch bm25 ile birebir aynı sayıları verir; aynı metrik satırı tekrar gösterilmez
            iz = (v["ndcg_at_10"], v.get("recall_at_100"), v.get("mrr_at_10"))
            if iz in gorulen:
                continue
            gorulen.add(iz)
            rows.append({"Dosya": f.name, "Yöntem": v.get("method", f.stem),
                         "NDCG@10": round(v["ndcg_at_10"], 4),
                         "Recall@100": round(v.get("recall_at_100", 0), 4),
                         "MRR@10": round(v.get("mrr_at_10", 0), 4),
                         "Sorgu": v.get("n_queries", "")})
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("`results/` altında henüz NDCG dosyası yok. Değerlendirme (Faz 6) bitince burada görünecek.")

with tab3:
    with st.form("rag"):
        soru = st.text_area("Soru", max_chars=MAX_CHARS, placeholder="Does exercise help with depression?", height=80)
        st.caption(DIL_NOTU)
        sor = st.form_submit_button("Sor")
    if sor:
        st.session_state.pop("son_rag", None)
        if not soru.strip():
            st.warning("Lütfen bir soru yaz.")
        else:
            dil_uyarisi(soru)
            with st.spinner("Cevap hazırlanıyor..."):
                d = api("/ask", {"question": soru, "top_k": 5})
            if d:
                st.session_state["son_rag"] = d
    if "son_rag" in st.session_state:
        d = st.session_state["son_rag"]
        st.markdown("### Cevap")
        st.write(d["answer"])
        st.markdown("### Kaynaklar")
        for i, x in enumerate(d["sources"], 1):
            kart(x, i)
