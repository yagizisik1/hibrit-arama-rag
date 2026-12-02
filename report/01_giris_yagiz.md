# 1. Giriş (taslak, Yağız)

Bilimsel makale ve iddia metinlerinde arama yaparken tek bir yöntem her sorguda iyi çalışmıyor. BM25 gibi kelime eşleşmesine dayanan yöntemler, sorgudaki terimlerin dokümanda aynen geçtiği durumlarda çok iyi sonuç veriyor; ama sorguyla doküman farklı kelimelerle aynı şeyi anlatıyorsa dokümanı kaçırabiliyor. Yoğun (dense) vektör araması ise anlamca yakın metinleri bulabiliyor, buna karşılık nadir terimlerde ve kısaltmalarda zayıf kalabiliyor.

Bu projede iki yöntemi birleştiren bir hibrit arama hattı kurduk ve BEIR içindeki SciFact veri setinde (5183 doküman, 300 test sorgusu) karşılaştırdık. Modül 1'in (bizim bölümümüz) katkıları şunlar:

1. BM25'i hem `rank_bm25` kütüphanesiyle hem sıfırdan yazarak kurduk, ikisinin sonuçlarını karşılaştırdık.
2. bge-small modeliyle FAISS üzerinde dense arama yaptık. Mac'te `faiss` ve `torch` aynı süreçte çökme yaptığı için torch'u ayrı bir sürece aldık.
3. İki yöntemi Reciprocal Rank Fusion (RRF) ve min-max ile ağırlıklı skor birleştirmesiyle bir araya getirdik.
4. NDCG@10, Recall@100, MRR@10 ve Precision@5 metriklerini sıfırdan yazıp `ranx` ile doğruladık.
5. Düşük kelime örtüşmeli ve eş anlamlı sorgu alt kümeleri kurduk, Wilcoxon testiyle farkların anlamlı olup olmadığına baktık.

Tüm sayılar `results/` altındaki dosyalardan geliyor ve `scripts/run_experiments.py --all` komutuyla baştan üretilebiliyor.
