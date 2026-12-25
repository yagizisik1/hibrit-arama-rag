# Hibrit Arama Mimarisi (Sparse BM25 + Dense Embeddings) ve RAG Entegrasyonu

Kategori: Anlamsal Arama ve Bağlantı Analizi.

BM25, yoğun (dense) vektör araması ve RRF ile birleştirme; üstüne Cross-Encoder ile yeniden sıralama ve Ollama ile kaynaklı cevap üretimi. Veri seti BEIR/SciFact (5183 doküman, 300 test sorgusu). Ayrıntılı anlatım için `report/rapor.pdf`, sunum notları için `report/sunum.md`.

> Veri seti SciFact (BEIR), bilimsel/biyotıp ve sağlık alanından iddialar ve makale özetleri içerir. Yöntem (BM25, dense, RRF, RAG) alan bağımsızdır; proje yönergesi 4.1'de belirli bir alan şartı yoktur, SciFact seçimimizdir.

| Modül | Sorumlu | Kapsam |
|---|---|---|
| Modül 2 | Fatih Kuruçay (2309011003) | Cross-Encoder, RAG, FastAPI, Streamlit arayüzü, E4, E5, E6 |
| Modül 1 | Yağız Işık (2309111025) | veri, ön işleme, BM25, dense + FAISS, RRF/ağırlıklı birleştirme, metrikler, E1, E2, E3, E7 |

## Ön Koşullar

- **Git:** Depoyu klonlamak için kurulu olmalıdır.
- **Python 3.11 veya üstü** (3.11 ve 3.12'de testler geçti; 3.13+ denenmedi). 3.9 ve 3.10 ile kurulum olmaz (macOS'un `/usr/bin/python3` sürümü eskidir).
- **İşletim sistemi:** macOS 15 veya üstü (Apple Silicon); `faiss-cpu` paketi daha eski macOS'ta kurulmaz. Linux ve Windows için bağımlılıklar çözümleniyor ama proje bu sistemlerde **denenmedi**.
- **Ek sistem bağımlılığı:** Ollama (yalnız RAG için; arama ve karşılaştırma onsuz çalışır). Başka sistem paketi gerekmez.
- İlk kurulum için internet ve yaklaşık 4 GB boş disk alanı.

## Kurulum

1. Depoyu klonlayın ve proje dizinine girin:
   ```bash
   git clone https://github.com/yagizisik1/hibrit-arama-rag.git
   cd hibrit-arama-rag
   ```

2. Sanal ortam oluşturun ve etkinleştirin:
   ```bash
   python3.11 -m venv .venv            # ya da 3.11'den yeni bir python
   ```
   - **Linux / macOS:** `source .venv/bin/activate`
   - **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`

3. Python paketlerini yükleyin:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Ortam değişkenleri (isteğe bağlı): proje bunlar olmadan çalışır. Değiştirmek isterseniz `cp .env.example .env` ile örnek dosyayı kopyalayın; dosya kendiliğinden okunmaz, kullanımı dosyanın başında yazıyor. API anahtarı gerekmez.

`uv` kullanmak istersen: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt`.

## Çalıştırma

```bash
python main.py
```

API (http://127.0.0.1:8000/docs) ve arayüz (http://localhost:8501) birlikte açılır, tarayıcı kendiliğinden gelir; **Ctrl+C** ikisini de kapatır. Temiz kurulumda ilk açılış veri ve modelleri indirip indeksi kurduğu için birkaç dakika sürer. Seçenekler: `--mock` (model indirmeden küçük örnek veri), `--no-browser`, `--api-port`, `--ui-port`.

**Beklenen çıktı:** terminalde API ve arayüz adresleri yazılır, tarayıcıda Arama / Karşılaştırma / RAG sekmeli arayüz (http://localhost:8501) açılır. Doğrulama: `http://127.0.0.1:8000/health` yanıtı `{"status":"ok","backend":"real","docs":5183}` olur.

RAG sekmesi için Ollama'yı kur ve ayrı bir terminalde aç (macOS: `brew install ollama`; diğer sistemler: https://ollama.com/download):

```bash
ollama serve
ollama pull qwen2.5:3b
```

### İndirme boyutları (yaklaşık, macOS'ta ölçüldü)

| Ne | Boyut |
|---|---|
| Python paketleri, torch dahil (diskte) | 1,5 GB |
| `qwen2.5:3b` (Ollama) | 1,9 GB |
| bge-small ve ms-marco Cross-Encoder (Hugging Face) | 230 MB |
| NLTK verisi | 70 MB |
| SciFact (`ir_datasets`) | 10 MB |

`--extra` deneyinin indirdiği `bge-reranker-base` bu tabloda yok.

### Ortam değişkenleri

Hepsi isteğe bağlı; örnek dosya `.env.example` (kendiliğinden okunmaz, kullanımı dosyanın başında).

| Değişken | Varsayılan | Ne yapar |
|---|---|---|
| `HRAG_BACKEND` | `main.py`: `real`; elle `uvicorn`: `mock` | `real` = SciFact ve modeller, `mock` = küçük örnek veri |
| `HRAG_API` | `http://127.0.0.1:8000` | arayüzün bağlandığı API (`main.py` kendi açtığı API'yi verir) |
| `HRAG_TIMEOUT` | `150` | arayüzün API'yi bekleme süresi (sn) |
| `HRAG_OLLAMA_TIMEOUT` | `120` | API'nin Ollama'yı bekleme süresi (sn) |

### Ortam kontrolü

```bash
python scripts/check_env.py
```

Python sürümünü, paketleri, veri setini ve Ollama'yı dener. Ollama kurulu ve açık değilse `[FAIL] Ollama ...` satırı ile `SONUÇ: HATA VAR` yazar; RAG kullanmayacaksan bu tek hata sorun değildir.

## Veri ve Model Hazırlığı

Veri ve modeller repoda yok; `.gitignore` bunları dışarıda tutar. İlk çalıştırmada SciFact `ir_datasets` ile (internet gerekir) `data/processed/` altına, modeller Hugging Face'ten indirilir; ayrıca ayrı bir hazırlık betiği çalıştırmak gerekmez. Boyutlar yukarıdaki tabloda. Deney öncesi indeksleri elle kurmak için aşağıdaki bölüme bakın.

## İndeks kurma

Demo için gerekmez (`python main.py` eksik indeksi kendisi kurar); deneyleri koşmadan önce gerekir. Bu bölümdeki ve sonraki komutlar, sanal ortam etkinken proje kök dizininde çalıştırılır (macOS, Linux ve Windows'ta aynı).

```bash
python scripts/build_index.py                      # dense (bge-small) indeksi
python scripts/run_experiments.py --method bm25    # BM25 indeksini kurar ve indexes/bm25.pkl olarak kaydeder
```

Dense için bge-small ile 5183 dokümanın kodlanması yaklaşık 4 dk (makine boşsa), yoğunsa 15 dk'yı bulabilir. Vektörler `indexes/embeddings/` altında önbelleğe alınır, ikinci çalıştırmada tekrar üretilmez. BM25 indeksi birkaç saniye sürer. API ve E4-E6 deneyleri `indexes/bm25.pkl` dosyasını okur; bu yüzden ikinci komut `build_index.py`'den sonra mutlaka çalıştırılmalı (temiz klonda bunu atlayınca `experiments_fatih.py` dosya bulunamadı hatası verdi).

## Testler

```bash
python -m pytest -q
```

## API ve arayüzü ayrı ayrı açmak

API iki modda açılır: `HRAG_BACKEND=real` gerçek BM25, dense (FAISS), hibrit, Cross-Encoder ve RAG ile (SciFact, 5183 doküman); `mock` (varsayılan, testler için) küçük örnek veriyle. İlk dense/rerank isteği modeli yüklediği için birkaç saniye sürer.

Terminal 1, API (http://127.0.0.1:8000, /docs ile şema):

```bash
# macOS / Linux
HRAG_BACKEND=real OMP_NUM_THREADS=1 python -m uvicorn api.main:app --port 8000
```

```powershell
# Windows (PowerShell)
$env:HRAG_BACKEND="real"; $env:OMP_NUM_THREADS="1"; python -m uvicorn api.main:app --port 8000
```

Terminal 2, arayüz (http://localhost:8501):

```bash
python -m streamlit run ui/app.py
```

Uç noktalar: `GET /health`, `POST /search`, `POST /compare`, `POST /ask`. Arayüzde üç sekme var: Arama, Karşılaştırma, RAG.

RAG için Ollama açık olmalı (yukarıda). Prompt ve cevap İngilizce. Komut satırından: `PYTHONPATH=src python -m hybridrag.rag "soru"` (Windows PowerShell: `$env:PYTHONPATH="src"; python -m hybridrag.rag "soru"`).

## Deneyler

```bash
python scripts/run_experiments.py --all          # E1-E7, tüm tablolar ve grafikler
python scripts/run_experiments.py --method bm25  # tek yöntem
python scripts/experiments_fatih.py --stage e4   # yalnız E4 (E5, E6 için de aynı)
python scripts/experiments_fatih.py --extra      # ek: bge-reranker-base
```

`--all` seed'lidir (SEED=42) ve sıfırdan çalışır; E4-E6 için `scripts/experiments_fatih.py`'yi de çağırır. Deney ve Ollama aynı anda çalışmaz (bellek): betik önce arama ve Cross-Encoder süreçlerini bitirir, Ollama'yı en sonda çağırır, bu yüzden E6 için Ollama'nın açık olması gerekir. Cross-Encoder skorları `results/cache_ce_pairs*.json` içinde saklanır (sorgu-doküman çifti başına); sıfırdan koşmak için bu dosyayı sil. E4'te 300 sorgu × 3 yöntem için yaklaşık 51 bin çift puanlanır, CPU'da yaklaşık 40-50 dk sürer (Apple M2); `--all` toplamda 1 saat 20 dk civarında.

E6 puanları elle verilmiştir ve depodaki `results/e6_scores.csv` dosyasından okunur; cevap değişirse (`cevap_sha` tutmazsa) `e6_rag.csv` o satırın puanını boş bırakır ve yeniden puanlanması gerekir.

## Çıktılar (`results/`)

| Dosya | İçerik |
|---|---|
| `summary.csv` | E1-E6 tüm satırlar (deney, grup, yöntem, ayar, metrikler) |
| `e1_main.csv` | E1: BM25 / Dense / Hibrit, 300 sorgu |
| `e2_subsets.csv`, `e2_overlap_thresholds.json` | E2: alt kümeler ve eşikler |
| `e3_rrf_k.csv`, `e3_alpha.csv`, `e3_dev_protocol.csv` | E3: RRF k ve alpha taramaları, %20 ayar kümesi protokolü |
| `e4_table.csv`, `e4_topn.csv`, `e4_wilcoxon.csv` | E4: 3 yöntem × CE yok/var, top_n = 10/20/50/100, Wilcoxon |
| `e4_interp.csv`, `e4x_reranker.csv` | E4 ek: skor karışımı, bge-reranker-base |
| `e5_latency.csv` | E5: ilk 100 sorgu, ortalama ve p95 ms |
| `e6_rag.csv`, `e6_rag.jsonl`, `e6_scores.csv` | E6: 15 soru, cevap, kaynaklar, puanlar |
| `e7_wilcoxon.csv` | E7: Wilcoxon p-değerleri (Bonferroni eşiğiyle) |
| `run_config.json` | seed, model, k1, b, k, alpha listesi |
| `figures/fig1_main.png` ... `fig6_per_query_diff.png` | Grafik 1-6 |

## Sonuç özeti (SciFact test, 300 sorgu)

| Yöntem | NDCG@10 | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 | 0,6879 | 0,9260 | 0,6499 |
| Dense (bge-small) | 0,7057 | 0,9433 | 0,6725 |
| Hibrit, RRF (k=60) | 0,7224 | 0,9633 | 0,6850 |
| Hibrit, ağırlıklı (alpha=0,5) | 0,7353 | 0,9683 | 0,6946 |

Alt kümelerde NDCG@10 (BM25 / Dense / RRF / ağırlıklı):

| Küme | n | BM25 | Dense | RRF | Ağırlıklı |
|---|---|---|---|---|---|
| Düşük örtüşme (alt %25) | 86 | 0,300 | 0,404 | 0,379 | 0,394 |
| Yüksek örtüşme (üst %25) | 76 | 0,963 | 0,924 | 0,961 | 0,971 |
| Eş anlamlı (yeniden yazılmış) | 41 | 0,670 | 0,705 | 0,671 | 0,709 |

İstatistiksel test (Wilcoxon, sorgu başına NDCG@10, Bonferroni ile 7 karşılaştırma için eşik p < 0,0071): Hibrit-RRF BM25'ten anlamlı olarak iyi (p = 0,0004), ağırlıklı hibrit de BM25'ten anlamlı olarak iyi (p = 1,3e-6). Hibritin dense'ten farkı Bonferroni eşiğini geçmiyor (RRF p = 0,16, ağırlıklı p = 0,021). Dense ile BM25 arasındaki fark da anlamlı değil (p = 0,23).

Cross-Encoder (ms-marco-MiniLM-L-6-v2, top_n = 50) hibrit NDCG@10 değerini 0,7224'ten 0,6928'e düşürdü; hiçbir CE var/yok farkı Bonferroni sonrası anlamlı değil. Gecikme: hibrit arama ortalama 15 ms, hibrit + CE (top_n = 50) 1363 ms. E6'da 15 sorunun doğruluk ortalaması 2,53, kaynağa dayanma ortalaması 2,73 (1-3 ölçeği).

## Deney ayrıntıları

### Eş anlamlı sorgu seti

`data/synonym_queries.jsonl`: SciFact test sorgularından elle seçtiğimiz 41 sorgu. Her birinde anahtar kelimeleri eş anlamlısıyla değiştirdik (ör. "deficiency" yerine "shortage", "mortality" yerine "death rates", "BAT" yerine "brown adipose tissue"). Aday kelimeleri kendimiz yazdık, LLM ya da WordNet çıktısı kullanmadık. Yeni sorgu orijinalin qrels'ini devralır. Alan: `id` (`syn_<orijinal id>`), `orig_id`, `original`, `text`.

SciFact sorguları uzun cümleler; değişikliklerimiz her sorguda birkaç kelimeyi etkiliyor, bu yüzden BM25 beklediğimiz kadar düşmedi (orijinal 0,672, yeni 0,670). Bunu sonuçlarda olduğu gibi bırakıyoruz.

### Düşük/yüksek örtüşme alt kümeleri

Her sorgu için `overlap = |Q ∩ D| / |Q|` hesapladık. Q sorgunun, D alakalı dokümanın (başlık + metin) stem'lenmiş ve stop-word'süz terim kümesi; birden çok alakalı doküman varsa ortalama alınır. Alt %25 ve üst %25 (<= 0,40 ve >= 0,80) alındı. Sınırda eşit değerler olduğu için kümeler tam 75 değil, 86 ve 76 sorgu.

### Ayar protokolü

Test setinde parametre ayarı yapmadık: varsayılanlar (k=60, alpha=0,5) deneylerden önce sabitlendi. E3'teki taramalar duyarlılık analizi olarak tüm sorgularda raporlanıyor. Sorguların %20'sini (60 sorgu, seed 42) ayar kümesi yaptık; k ve alpha bu kümede seçildi, kalan 240 sorguda ölçüldü (`results/e3_dev_protocol.csv`). Ayar kümesinde seçilen alpha=0,8 test kümesinde varsayılandan kötü çıktı (0,723 / 0,745); küçük kümede seçilen ayara güvenmedik ve varsayılanı koruduk.

### E6 puanlama kuralı

15 soru (`data/rag_questions.jsonl`, 13 SciFact konulu, 2 korpus dışı). Her cevap için üç alan:

- **Doğruluk (1-3):** 3 = cevap getirilen 5 kaynağa göre doğru ve eksiksiz (kaynaklarda yoksa doğru "bilmiyorum" da 3); 2 = kısmen doğru ya da eksik; 1 = yanlış ya da kaynakla çelişiyor.
- **Kaynağa dayanma (1-3):** 3 = her iddia gösterilen kaynakta var, atıflar yerinde; 2 = çoğu dayanıyor ama atıf eksik ya da çıkarım zayıf; 1 = iddialar kaynakta yok.
- **Halüsinasyon notu:** serbest metin; kaynakta bulunmayan bilgi, sayı ya da çelişki varsa yazılır. Sayısal iddialar kaynak metinde aranarak kontrol edildi.

Puanlamayı tek kişi yaptı; ikinci puanlayıcı yok, puanlar öznel ve puanlayıcılar arası uyum ölçülmedi. Ollama'da `seed=42`, `temperature=0.1` kullanıyoruz; yine de iki koşuda bir cevabın sözcükleri hafifçe değişebiliyor.

## Bilinen sorun: faiss + torch aynı süreçte çöküyor (macOS)

`faiss` ve `torch` aynı süreçte yüklenince OpenMP çakışır: segfault (exit 139) ya da `OMP Error #15` görülür.

- Dense sorgu kodlayıcı ve Cross-Encoder torch tarafında hep ayrı süreçte çalışır (`retrieval/encoder_cli.py`, `rerank/ce_cli.py`); FAISS ana süreçte kalır ve bu süreç torch import etmez.
- Arama süreçleri `OMP_NUM_THREADS=1` ile çalıştırılır.
- `KMP_DUPLICATE_LIB_OK=TRUE` KULLANMA: sessizce yanlış sonuç verebilir.
- `tests/test_dense_faiss_torch_coexist.py` bu durumu regresyon testi olarak denetler.

## Proje Yapısı

```text
README.md  requirements.txt  .gitignore  .env.example   kök dosyalar
src/hybridrag/{config,base,types}.py   ortak ayarlar ve arayüzler (base.py imzaları değişmez)
src/hybridrag/data/        yükleyici, ön işleme
src/hybridrag/retrieval/   BM25 (kütüphane + sıfırdan), dense, RRF/ağırlıklı birleştirme, hibrit
src/hybridrag/evaluation/  sıfırdan yazılmış metrikler (ranx ile testte doğrulanır)
src/hybridrag/rerank/      Cross-Encoder
src/hybridrag/rag/         prompt, Ollama istemcisi, RAG hattı
main.py                    API ve arayüzü birlikte açar
api/  ui/                  FastAPI servisi, Streamlit arayüzü
scripts/  tests/  results/  report/  data/{synonym_queries,rag_questions}.jsonl
```

Platform: macOS (Apple M2, 16 GB, yalnız CPU) üzerinde çalıştırıldı ve doğrulandı. Windows ve Linux'ta denenmedi.
