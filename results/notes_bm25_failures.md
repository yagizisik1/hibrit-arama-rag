# BM25'in bulamadığı sorgular (SciFact test)

BM25 (rank_bm25, k1=1.2, b=0.75) 300 sorgunun 46'sında NDCG@10 = 0 verdi; 21 sorguda ilgili doküman ilk 100'e bile girmedi.
Bunlardan rastgele (seed=1) 5 tanesini tek tek açıp baktık. Hepsinde aynı şey var: sorgudaki kelimelerle ilgili dokümandaki kelimeler tutmuyor.

| Sorgu | İlgili dokümanın sırası | Ne oldu |
|---|---|---|
| 437 – "Functional consequences of genomic alterations due to Myelodysplastic syndrome (MDS) ... lack of an animal model" | >100 | İlgili doküman glioma ve iPSC modellerini anlatıyor, "MDS" ve "myelodysplastic" hiç geçmiyor. Sorgu ile doküman arasında ortak kelime yok, bağlantı ancak "hastalığın model hücreyle çalışılması" anlamından kurulur. |
| 1213 – "deregulated and prolonged activation of monocytes ... inflammatory diseases" | >100 | Doküman KLF2 ve makrofaj/nötrofil aktivasyonu hakkında. "monocyte" yerine "myeloid/macrophage" yazılmış, bu yüzden kelime eşleşmesi yok. Eş anlamlı ve üst-alt kavram sorunu. |
| 303 – "DMRT1 is a sex-determining gene ... MHM region" | 17 | İlk sırayı "MHM region" geçen başka bir makale aldı. İlgili doküman tavuğun cinsiyet kimliğini anlatıyor, aynı terimleri az kullanıyor. Nadir terimler (MHM) tek başına baskın çıktı. |
| 623 – "low serum vitamin D ... multiple sclerosis" | 12 | İlk sıradaki doküman "low serum vitamin D" ifadesini tam içeriyor ama diyabetle ilgili. İlgili doküman güneş maruziyetini ölçüyor (vitamin D'nin dolaylı göstergesi), "vitamin D" kelimesi başlıkta yok. BM25 konuyu değil kelimeyi saydı. |
| 431 – "FoxO3a activation in neuronal death is mediated by ROS" | >100 | İlgili doküman SIRT1 ve FOXO düzenlemesi; "FoxO3a" yerine "FOXO", "ROS" yerine "oxidative stress" geçiyor. Kısaltma ve yazım biçimi farkı. |

## Çıkarım (dense retrieval gerekçesi)

1. Eş anlamlılar ve kısaltmalar (ROS / oxidative stress, monocyte / myeloid, FoxO3a / FOXO) BM25 için ayrı kelime. Dense gömme bunları yakın vektörlere koyabilir.
2. Dolaylı ilişki (vitamin D ↔ güneş maruziyeti) kelime örtüşmesiyle yakalanmıyor, anlam benzerliği gerekiyor.
3. Tersine, BM25 nadir ve özel terimleri (DMRT1, MHM) çok iyi yakalıyor. Bu yüzden dense'in yerine geçmek yerine ikisinin birleşimi (hibrit) mantıklı görünüyor.
4. Sayılar: NDCG@10 = 0,688, Recall@100 = 0,926. Yani ilgili doküman çoğu zaman havuzda var, sorun sıralamada. Bu da bir reranker'ın işe yarayacağını gösteriyor.
