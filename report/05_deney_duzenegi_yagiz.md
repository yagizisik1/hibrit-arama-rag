# 5. Deney düzeneği (taslak, Yağız)

**Veri seti.** BEIR/SciFact test bölümü: 5183 doküman (başlık + özet), 300 sorgu ve ikili ilgi etiketleri (qrels). Veri `ir_datasets` ile indirilip yerel JSONL'e yazılıyor.

**Yöntemler.**

| Yöntem | Ayar |
|---|---|
| BM25 | k1 = 1,2, b = 0,75; küçük harf, noktalama ve stop-word atma, Snowball stem; sorguya ve dokümana aynı fonksiyon uygulanıyor |
| Dense | BAAI/bge-small-en-v1.5, FAISS IndexFlatIP (tam arama), kosinüs benzerliği |
| Hibrit (RRF) | RRF(d) = Σ 1/(k + sıra_i(d)), k = 60 |
| Hibrit (ağırlıklı) | min-max normalize edilmiş skorların (1 - alpha)·BM25 + alpha·dense toplamı, alpha = 0,5 |

Her yöntem 100 doküman döndürüyor. Varsayılan k = 60 ve alpha = 0,5 deneylerden önce belirlendi.

**Metrikler.** NDCG@10 (ana metrik), Recall@100, MRR@10, Precision@5. Hepsi sıfırdan yazıldı, `ranx` ile testte karşılaştırıldı. SciFact etiketleri ikili olduğu için ranx'in doğrusal ve üstel kazanç formülleri aynı sonucu veriyor.

**Alt kümeler.**

- *Düşük / yüksek örtüşme:* her sorgu için overlap = |Q ∩ D| / |Q| hesapladık (stem'li, stop-word'süz terim kümeleri; birden fazla alakalı doküman varsa ortalama). Alt %25 (overlap <= 0,40, 86 sorgu) düşük, üst %25 (>= 0,80, 76 sorgu) yüksek örtüşme kümesi. Eşitlikler yüzünden kümeler 75'ten biraz büyük.
- *Eş anlamlı:* 41 sorguyu elle yeniden yazdık (`data/synonym_queries.jsonl`), orijinalin qrels'ini kullandık. Aday kelimeleri biz seçtik.

**İstatistiksel test.** Sorgu başına NDCG@10 değerleri üzerinde eşli Wilcoxon işareti-sıra testi (`scipy.stats.wilcoxon`). 7 karşılaştırma yaptığımız için Bonferroni eşiği 0,05 / 7 ≈ 0,0071.

**Ayar kümesi.** Test setinde ayar yapmamak için sorguların %20'sini (60 sorgu, seed 42) ayrı tuttuk; k ve alpha bu kümede seçildi, kalan 240 sorguda ölçüldü.

**Ortam.** Apple M2 Mac, 16 GB, yalnız CPU, Python 3.11. Seed 42.
