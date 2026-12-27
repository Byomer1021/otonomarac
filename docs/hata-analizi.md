# Hata analizi

Bu belge sistemin nerede ve ne kadar şaştığını sayıyla anlatıyor. Sayıların hepsi depodaki
tablolardan çıkıyor, testler de onları yeniden hesaplıyor:

```bash
python scripts/kitti_score.py          # 1-4. bölümler, results/kitti.json
python scripts/failure_analysis.py     # 5. bölüm, results/own_scenes.json
```

Sürüm 1'in hata analizi git geçmişinde duruyor (`a43638c`). Orada hataların *belirtileri*
ölçülmüştü: mesafe zıplıyor, gece süre üretilmiyor. Doğrusunun ne olduğu bilinmediği için sebepler
tahmindi ve ikisi yanlış çıktı.

---

## 1. Doğrusu nereden geliyor

KITTI araçları kamerayla birlikte dönen bir lazerle taradı ve her aracın çevresine elle üç boyutlu
kutu çizdi. Sistemin takip ettiği her kutu, aynı karedeki lazer kutusuyla eşleştirildi. Mesafe
oradan okunuyor, gerçek çarpışma süresi de lazer mesafesinin o andaki eğiminden.

| | Sürüş | Araç | Mesafe gözlemi | Süre gözlemi |
|---|---|---|---|---|
| Geliştirme | 6 | 129 | 822 | 2.955 |
| Test | 10 | 348 | 2.148 | 8.220 |

Yöntem ve bütün eşikler geliştirme sürüşlerinde seçildi. Test sürüşleri yöntem bittikten sonra bir
kez puanlandı. Aşağıdaki tabloların hepsi test sürüşlerinden.

Üç sürüş bilerek yok (0009, 0011, 0018). Depth Anything'in eğitim verisinde bu sürüşlerin
bilgisayarda yeniden çizilmiş halleri var, onları da koymak derinlik modeline haksız avantaj olurdu.

---

## 2. Mesafe

Medyan hata, yüzde olarak:

| Yöntem | Hepsi | 0-10 m | 10-20 | 20-30 | 30-45 | 45-60 | Açık | Örtülü |
|---|---|---|---|---|---|---|---|---|
| Zemine değen satır (sürüm 1'in yolu) | 9,5 | 9,1 | 6,6 | 8,9 | 12,8 | 14,4 | 8,0 | 10,8 |
| Depth Anything, metrik | 33,7 | 34,5 | 34,6 | 39,7 | 28,9 | 17,4 | 34,2 | 32,8 |
| Depth Anything, yola ölçeklenmiş | 7,9 | 6,0 | 7,2 | 9,0 | 7,8 | 8,2 | 7,1 | 8,8 |
| **Aracın boyu (sürüm 2)** | **6,8** | 7,4 | 5,5 | 5,8 | 8,6 | 9,4 | 5,9 | 8,3 |
| Gözlem | 2.148 | 224 | 632 | 572 | 510 | 210 | | |

**Zemine değen satır** uzakta bozuluyor, çünkü ufka yaklaştıkça bir piksel gitgide daha çok metre
ediyor. Araç gaza ya da frene bastığında burnu yarım dereceden az oynuyor ve bu, 40 metredeki bir
aracın mesafesini metrelerce kaydırıyor. Sürüm 1'in dediği gibi bu kaçınılmaz. Kaçınılabilir olan,
her karede yeniden oradan okumak.

**Aracın boyu** aynı satırı kullanıyor ama bir kez öğrenmek için. Yakındaki okumalar ağır basıyor ve
iz boyunca birikiyor. Bu yüzden kazanç en çok 20 metrenin ötesinde.

**Derinlik modeli** en yakın bantta cetvelden biraz iyi. Uzaklarda aralarında fark yok. Bir ikinci
ağın bedeline değmediği için varsayılan olarak kapalı.

Örtülü araçlarda her yöntem kötüleşiyor. Aracın altı görünmüyorsa kutu yukarıda bitiyor, boyu da
kısa okunuyor.

---

## 3. Çarpışmaya kalan süre

Lazere göre on saniyeden az kalmış 8.220 gözlem (334 araç):

| | Sürüm 1 | Sürüm 2 |
|---|---|---|
| Süre üretilen | %20 | **%69** |
| Söylenen süre bölü gerçek, medyan | 0,72 | **1,00** |
| %20 içinde | %24 | **%69** |
| %30 içinde | %41 | **%82** |
| Yaklaşmayan araca verilen süre | 118 | **25** |
| Yaklaşma hızının hatası, medyan | | 1,15 m/s |

**Sürüm 1'in süreleri kısaydı ve sebebi formüldeydi.** README şöyle diyordu: mesafe *k* katı yanlışsa
hız da *k* katı yanlıştır, bölününce *k* sadeleşir. Doğru, ama mesafe kameradan ölçülüyorsa. Haritanın
başlangıcı kameranın altı metre ilerisindeki bir çizgiydi. On metredeki araç dört metre sayılıyor,
hızı ise değişmiyordu, yani süre yarıdan aza iniyordu. Belge bu kaymayı "güvenli yönde, ölçülmemiş
bir hata" diye not etmişti. Ölçülünce uyarıların çoğunu bozduğu görüldü.

Sürüm 2'de mesafe yok. Aracın görüntüdeki boyunun tersi zamana göre bir doğruya oturtuluyor ve sıfıra
ulaştığı an okunuyor. `tests/test_risk.py` bunu bilinen hızlarla deniyor.

**Ne zaman susuyor?** Uydurma kendi standart hatasını veriyor. Hata değerin beşte birini geçince süre
yazılmıyor. Kutusunun boyu onda biri kadar titreyen bir araçta altmış denemenin en fazla yüzde on
beşinde süre çıkıyor, kapı olmasa yarısından çoğunda çıkardı. Kapının yakalayamadığı şey yavaş ve
düzgün bir kayma: araç yarı örtülürken kutusu usulca kısalıyorsa bu da düzgün bir doğru gibi görünür.

---

## 4. Uyarılar

Uyarı, önümüzdeki 1,7 metrelik koridorda dört saniyeden az kalmış araca veriliyor. Test sürüşlerinde
bunu 253 karede 23 araç gerektiriyordu.

| | Sürüm 1 | Sürüm 2 |
|---|---|---|
| Uyarı verilen kare | 169 | 258 |
| Kesinlik | 0,28 | **0,72** |
| Altı saniye ve 2,5 metre de haklı sayılırsa | 0,64 | **0,95** |
| Duyarlık | 0,19 | **0,74** |
| Uyarılan araç, 23 içinden | 9 | **20** |
| Boşuna uyarılan araç | **5** | 10 |

Boşuna uyarılan araç sayısı arttı. Sürüm 1 çok az konuştuğu için az yanılıyordu. Sürüm 2'nin fazladan
uyardıkları çoğunlukla sınırın hemen ötesinde kalanlar.

---

## 5. Yağmur, sis ve gece

Bu koşullar yalnızca dashcam kliplerinde var ve orada lazer yok. Bu yüzden sürelerin sınavı başka
türlü kuruldu. Sistem *t* anında geçmiş 1,2 saniyeye bakıyor. Sonradan bakınca *t* anının iki yanı da
görülüyor, yani aracın o anda gerçekten ne hızla büyüdüğü bilinebiliyor. İkisi karşılaştırılıyor.

Önce sınavın kendisi sınandı. KITTI test sürüşlerinde aynı 3.996 gözlemi lazer %66, bu sınav %64
oranında %20 içinde buluyor. Biraz sert ama güvenilir.

| Klip | Parlaklık | Kare başına araç | Delikli iz | Sürüm 1, %20 içinde | Sürüm 2, %20 içinde | %30 içinde | Gözlem |
|---|---|---|---|---|---|---|---|
| Kuru, şehir | 114 | 9,0 | %32 | %17 | **%50** | %69 | 4.794 |
| Kuru, kırsal | 132 | 0,3 | %0 | süre yok | **%71** | %79 | 24 |
| Yağmur, açık yol | 129 | 7,6 | %35 | %0 | **%45** | %51 | 207 |
| Yağmur, sis | 128 | 5,8 | %23 | 6 gözlem | **%48** | %61 | 98 |
| Gece, otoyol | 28 | 4,7 | %47 | süre yok | **%32** | %43 | 143 |
| Gece, şehir | 16 | 5,4 | %37 | %7 | **%20** | %46 | 308 |

**Şehir KITTI'den zor.** Aynı sınav KITTI'de %64 verirken Maltepe'de %50 veriyor. Muhtemel sebep daha
sıkışık trafik ve birbirini örten araçlar, ama bunu ayrıca ölçmedim.

**Yağmurun bedeli az.** Sürüm 1 yağmurda neredeyse hiç süre üretmiyordu ve bunu havaya bağlıyordu.
Aynı kutulardan boyla hesaplanınca süre çıkıyor, isabeti de kuru şehre yakın.

**Gece kullanılamaz.** Karanlık şehirde beş süreden dördü beşte birden fazla şaşıyor. Formül kutunun boyuna
güveniyor, karanlıkta ise kutunun nerede bittiği belli değil. Farların saçılması muhtemelen payı büyük
ama bunu ayrıca ölçmedim. Denenecek ilk şey gece görüntüsüyle eğitilmiş bir dedektör.

**Yoğun trafikte uyarı çok.** Kuru şehir klibinde bir dakikada 26 ayrı araç dört saniyenin altına
iniyor. Çoğu yanaştığımız kuyruk. Koridor düz bir şerit olarak alındığı için virajda yandaki şerit de
içine girebiliyor.

---

## 6. Kaputtaki hayaletler

Sürüm 1'den kalan ve hâlâ geçerli bir bulgu. `detection.conf` ByteTrack'in ikinci eşleştirme turu için
0,05'te duruyor. Boş yolda aynı eşik kaputun yansımalarını araca çeviriyordu. Kutusunun yarısından fazlası
kaput çizgisinin altında kalan tespitler takibe girmiyor. Ölçüt yarısı, çünkü tekerlekleri kaputun arkasında
kalan gerçek bir aracın kutusu çizgiye dayanıyor ama yarısını geçmiyor.

---

## Bilinen ve çözülmemiş kısıtlar

- **Gece.** 5. bölüm.
- **Dashcam kliplerindeki metreler tipik otomobil boyuna dayanıyor** (1,50 m). Süre bundan etkilenmiyor.
- **Yalnızca araçlar sınandı.** Yayanın ve bisikletlinin mesafesi ölçülmedi.
- **Yanımızdan geçen araçlar** kadrajın kenarında kesiliyor, boyları kısa okunuyor ve süreleri uzun çıkıyor.
- **Süre kamerada bitiyor.** Tampon 1,5 ile 2 metre ileride, 10 m/s'de bu 0,2 saniye.
- **Gecikme.** Süre son 1,2 saniyenin ortalaması. Öndeki araç sert fren yaparsa arkadan geliyor.
- **Kameranın yan yatıklığı** (bir iki derece) ve yolun eğimi hesaba katılmıyor.
- **Gerçek zamanlı değil.** README'deki hız tablosu.
