# 6. Bulgular: E1, E2, E3, E7 (taslak, Yağız)

Tüm sayılar `results/` altındaki CSV dosyalarından alındı.

## E1: ana karşılaştırma (`e1_main.csv`, Grafik 1)

| Yöntem | NDCG@10 | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 | 0,6879 | 0,9260 | 0,6499 |
| Dense | 0,7057 | 0,9433 | 0,6725 |
| Hibrit RRF | 0,7224 | 0,9633 | 0,6850 |
| Hibrit ağırlıklı | 0,7353 | 0,9683 | 0,6946 |

İki hibrit de üç metrikte BM25 ve dense'ten önde.

## E2: alt kümeler (`e2_subsets.csv`, Grafik 2)

| Küme | n | BM25 | Dense | RRF | Ağırlıklı |
|---|---|---|---|---|---|
| Düşük örtüşme | 86 | 0,300 | 0,404 | 0,379 | 0,394 |
| Yüksek örtüşme | 76 | 0,963 | 0,924 | 0,961 | 0,971 |
| Eş anlamlı (orijinal) | 41 | 0,672 | 0,723 | 0,703 | 0,745 |
| Eş anlamlı (yeniden yazılmış) | 41 | 0,670 | 0,705 | 0,671 | 0,709 |

Düşük örtüşmede BM25 belirgin düşüyor (0,300), dense 0,404 ile en iyisi. Hibritler iki yöntemin arasında kalıyor ama BM25'ten çok daha iyi; Recall@100 hibritlerde en yüksek (RRF 0,884, ağırlıklı 0,901; BM25 0,754, dense 0,826). Yüksek örtüşmede durum tersine dönüyor: BM25 0,963, dense 0,924. Ağırlıklı hibrit bu kümede de en iyi (0,971).

Eş anlamlı sette beklediğimiz büyük BM25 düşüşünü görmedik (0,672 → 0,670). SciFact sorguları uzun cümleler ve biz her sorguda yalnızca birkaç kelime değiştirdik; geri kalan terimler BM25'e yetmeye devam etti. Bu bulguyu olduğu gibi raporluyoruz. Dense da orijinal sorguya göre biraz düştü (0,723 → 0,705), yani onun için de eş anlamlı değişiklik tamamen etkisiz değil.

## E3: birleştirme ayarları (`e3_rrf_k.csv`, `e3_alpha.csv`, Grafik 3)

RRF k = 10, 30, 60, 100 için NDCG@10: 0,7313, 0,7276, 0,7224, 0,7222. Fark küçük; k büyüdükçe hafifçe düşüyor.

Alpha taramasında alpha = 0 (yalnız BM25) 0,6879, alpha = 1 (yalnız dense) 0,7057, en iyi nokta alpha = 0,5 ile 0,7353. Eğri ortada tepe yapıyor.

Ayar kümesi protokolü (`e3_dev_protocol.csv`): 60 sorguluk ayar kümesinde RRF için k = 10, ağırlıklı için alpha = 0,8 seçildi. Kalan 240 sorguda k = 10 varsayılandan iyi (0,7368, varsayılan 0,7268), ama alpha = 0,8 varsayılandan kötü (0,7230, varsayılan 0,7446). Küçük bir kümede seçilen ayar tutarlı bir kazanç getirmediği için varsayılanları (k = 60, alpha = 0,5) koruduk.

## E7: istatistiksel anlamlılık (`e7_wilcoxon.csv`)

Bonferroni eşiği 7 karşılaştırma için p < 0,0071.

| Karşılaştırma | Ort. fark | p | Anlamlı |
|---|---|---|---|
| Hibrit RRF - BM25 | +0,0345 | 0,0004 | evet |
| Hibrit RRF - Dense | +0,0167 | 0,159 | hayır |
| Ağırlıklı - BM25 | +0,0474 | 1,3e-6 | evet |
| Ağırlıklı - Dense | +0,0296 | 0,021 | hayır |
| Dense - BM25 | +0,0178 | 0,233 | hayır |
| Hibrit RRF - BM25 (eş anlamlı set) | +0,0017 | 0,663 | hayır |
| Dense - BM25 (eş anlamlı set) | +0,0350 | 0,465 | hayır |

Hibrit RRF, BM25'ten istatistiksel olarak anlamlı ölçüde daha iyi (p = 0,0004); sorguların 69'unda kazanıyor, 23'ünde kaybediyor, 208'inde eşit (Grafik 6). Hibritin dense'e üstünlüğü ise Bonferroni düzeltmesinden sonra anlamlı değil; bu farkı "kesin" diye sunmuyoruz. Cross-Encoder'lı ve CE'siz karşılaştırma (E7'nin son satırı) Fatih'in modülünde yapılacak.
