# Sunum taslağı: Hibrit Arama Mimarisi (Sparse BM25 + Dense Embeddings) ve RAG Entegrasyonu (11 slayt, ~12 dk)

Kategori: Anlamsal Arama ve Bağlantı Analizi. Yağız Işık (Modül 1) ve Fatih Kuruçay (Modül 2). Tüm sayılar `results/` dosyalarından.

## 1. Başlık
- Hibrit Arama Mimarisi (Sparse BM25 + Dense Embeddings) ve RAG Entegrasyonu, kategori: Anlamsal Arama ve Bağlantı Analizi
- Yağız Işık (2309111025, ekip lideri), Fatih Kuruçay (2309011003)
- Not: kimin hangi modülü yaptığını baştan söyle.

## 2. Problem
- Kelime eşleşmesi (BM25) eş anlamlıyı kaçırıyor; vektör araması nadir terimi (gen, ilaç adı) kaçırıyor.
- Örnek: "monocyte" sorgusu, makalede "myeloid/macrophage".
- Amaç: iki yöntemi birleştir, ölç, üstüne kaynaklı cevap ekle.

## 3. Veri ve düzenek
- BEIR/SciFact: 5183 özet, 300 sorgu, ikili ilgi etiketi.
- Metrikler: NDCG@10 (ana), Recall@100, MRR@10; sıfırdan yazıp ranx ile doğruladık.
- Seed 42, M2 Mac, yalnız CPU.

## 4. Mimari ve görev dağılımı
- Şekil: sorgu -> BM25 + dense -> RRF -> (Cross-Encoder) -> API / RAG.
- Modül 1 (Yağız): veri, BM25, dense, birleştirme, metrikler, E1-E3, E7.
- Modül 2 (Fatih): Cross-Encoder, RAG, API, arayüz, E4-E6.

## 5. Modül 1: BM25, dense, RRF (Yağız)
- BM25 k1 = 1,2, b = 0,75; kütüphaneli ve sıfırdan, sonuçlar aynı.
- Dense: bge-small, FAISS IndexFlatIP, sorgu öneki.
- RRF(d) = Σ 1/(60 + sıra); ağırlıklı: min-max, alpha = 0,5.
- Sorun: macOS'ta faiss + torch çöküyor; torch ayrı süreç, regresyon testi.

## 6. E1: ana sonuç (Yağız)
- NDCG@10: BM25 0,688, dense 0,706, RRF 0,722, ağırlıklı 0,735.
- Hibrit Recall@100: 0,963 ve 0,968.
- Wilcoxon: BM25'e karşı anlamlı (p = 0,0004 ve 1,3e-6); dense'e karşı anlamlı değil. Bunu açıkça söyle.

## 7. E2 ve E3: alt kümeler ve ayar (Yağız)
- Düşük örtüşme: BM25 0,300, dense 0,404; yüksek örtüşme: BM25 0,963, dense 0,924.
- Eş anlamlı sette BM25 düşmedi (0,672 -> 0,670): değişiklikler birkaç kelimeyle sınırlıydı.
- Ayar kümesi: alpha = 0,8 test kümesinde kötüleşti, varsayılanı koruduk.

## 8. Modül 2: Cross-Encoder (Fatih)
- ms-marco-MiniLM-L-6-v2, ilk top_n aday.
- Sonuç beklenenin tersi: hibrit 0,7224 -> 0,6928 (top_n = 50); hiçbir fark anlamlı değil.
- Gecikme: hibrit 15 ms, hibrit + CE (50) 1363 ms.
- Ek: skor karışımı 0,734, bge-reranker-base 0,730; ayarları test üzerinde seçildi, kesin değil.

## 9. Modül 2: RAG, API, arayüz (Fatih)
- Top 5 kaynak, qwen2.5:3b (Ollama), atıflı İngilizce cevap, kaynak yoksa "bilmiyorum".
- FastAPI: /search, /compare, /ask; Streamlit: Arama, Karşılaştırma, RAG.
- E6 (15 soru): doğruluk ort. 2,53, dayanma 2,73; 1 yanlış cevap (BRCA1); 2 korpus dışı soruda doğru ret.
- Demo: arayüzde "breast cancer gene mutation" sorgusunu üç yöntemle karşılaştır.

## 10. Tartışma ve sınırlılıklar
- Hibrit BM25'ten anlamlı iyi, dense'ten fark küçük.
- Cross-Encoder bu veride kazandırmadı; gecikme çok arttı.
- Veri seti SciFact (BEIR): bilimsel/biyotıp ve sağlık alanından iddialar ve makale özetleri. Yöntem (BM25, dense, RRF, RAG) alan bağımsız; yönerge 4.1'de alan şartı yok, SciFact bizim seçimimiz.
- Sonuçlar yalnız SciFact (sağlık/biyotıp, İngilizce) için ölçüldü; eş anlamlı set 41 elle seçilmiş sorgu, küçük örnek.
- Tek veri seti, E6 küçük ve tek puanlayıcı, ayar kümesi 60 sorgu, yalnız macOS.

## 11. Sonuç ve soru-cevap
- Çalışan hat: API, arayüz, 6 grafik, tekrar üretilebilir deneyler (`run_experiments.py --all`).
- Olası sorular: neden SciFact? neden 3B model? RRF mi ağırlıklı mı? (cevaplar raporun 13. bölümünde)
- Teşekkür.
