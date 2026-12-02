# Dense (bge-small) ile BM25'in karşılaştırması

300 sorgudan 72'sinde dense, 56'sında BM25 daha iyi çıktı (NDCG@10'a göre), 172'sinde ikisi eşit. Yani iki yöntem birbirini tamamlıyor.
NDCG@10: BM25 0,6879 · bge-small 0,7057 · MiniLM 0,6484.

## Dense'in kazandığı 5 sorgu (BM25 0 ya da 0,29, dense 1,0)
| Sorgu | Neden dense buldu |
|---|---|
| 1088 "Silencing of Bcl2 ... tumors" | İlgili makale "Antiapoptotic BCL-2 is required for maintenance of a model leukemia". Sorguda "silencing", makalede "antiapoptotic/required" var; anlam yakın, kelime farklı. |
| 1278 "co-IR blockade does not cause adverse autoimmune events" | İlgili makale "Is autoimmunity the Achilles' heel of cancer immunotherapy?". "co-IR blockade" ile "cancer immunotherapy" kelime olarak ortak değil, anlam olarak aynı konu. |
| 1368 "Vitamin D deficiency effects the term of delivery" | Makale "maternal serum 25-hydroxyvitamin D level and pregnancy..." diyor. "vitamin D" ile "25-hydroxyvitamin D" ve "term of delivery" ile "pregnancy" arasındaki bağı dense kurdu. |
| 598 "Incidence rates of cervical cancer have increased ... screening programs" | Makale "Mass screening programmes and trends in cervical cancer in Finland". Aynı konu, farklı ifade. |
| 1279 (1278'in olumlu hali) | Aynı doküman; olumsuz/olumlu cümle farkı dense için sorun olmadı. |

## Dense'in kaybettiği 5 sorgu (BM25 1,0, dense 0 ya da 0,32)
| Sorgu | Neden dense kaçırdı |
|---|---|
| 198 "CCL19 is absent within dLNs" | Kısa ve özel isimli sorgu (CCL19, dLN). Doküman kemokin gradyanlarını anlatıyor; BM25 "CCL19" teriminden buldu, dense genel "kemokin/lenf" anlamına gitti. |
| 660 "Ivermectin is used to treat onchocerciasis" | Nadir terimler (ivermectin, onchocerciasis) BM25 için çok ayırt edici. Dense modeli bu kelimeleri iyi ayıramadı, genel halk sağlığı dokümanlarını getirdi. |
| 674 "LDL cholesterol has no involvement in ... cardiovascular disease" | İlgili makale LDL genetiği. Dense "kardiyovasküler" kavramına dağıldı, BM25 "LDL cholesterol" ifadesine tuttu. |
| 1363 "Venules have a thinner or absent smooth layer compared to arterioles" | İlgili doküman hücre kültürü hakkında, konu uzak. Kelime örtüşmesi (venule, arteriole) işe yaradı. |
| 295 "Crosstalk between DCs and ILCs ... intestinal homeostasis" | Kısaltmalar (DC, ILC). Doküman T-bet'i anlatıyor; BM25 "intestinal" ve "ILC" ile yakaladı. |

## Çıkarım
Dense eş anlamlıları, parafrazları ve dolaylı ilişkileri yakalıyor (ROS / oxidative stress gibi, bkz. notes_bm25_failures.md). BM25 ise nadir özel adları, gen/ilaç adlarını ve kısaltmaları yakalıyor. İkisinin sıralamasını RRF ile birleştirmek bu yüzden mantıklı: hibrit NDCG@10 0,7224 (RRF) ve 0,7353 (ağırlıklı, 0,5/0,5).

> Not: "Neden" sütunlarındaki açıklamalar sorgu ve ilgili doküman metnine bakarak yaptığımız yorumdur; dense'in getirdiği ilk dokümanları tek tek açıp doğrulamadık.
