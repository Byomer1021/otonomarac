# Tek kameradan sürüş algısı, lazerle sınanmış

English version: [README.md](README.md)

[![testler](https://github.com/Byomer1021/otonomarac/actions/workflows/test.yml/badge.svg)](https://github.com/Byomer1021/otonomarac/actions/workflows/test.yml)

Öne bakan tek bir kamera giriyor. Çıkan videoda her aracın ve yayanın **kaç metre
uzakta** olduğu ve çarpışmaya **kaç saniye kaldığı** yazıyor, yanında da sürülebilir
alanı gösteren kuşbakışı bir harita var. Ekran kartı gerekmiyor.

İlk sürümde metreler ve saniyeler benim tahminimdi, karşılaştıracak bir şey yoktu. İkinci
sürüm ikisini de KITTI veri setinin lazer ölçümüyle karşılaştırıyor. Test sürüşleri, yöntem
bitene kadar kenarda bekledi.

![Maltepe'de çekilmiş dashcam görüntüsünde araçların mesafesi, çarpışma süresi ve kuşbakışı harita](docs/assets/demo.gif)

*Dashcam görüntüsü, Maltepe/İstanbul. **Solda** her araç takip numarası ve mesafesiyle.
Dört saniyeden az kaldığında kutu sarıya, iki saniyenin altında kırmızıya dönüyor. **Sağda**
aynı araçlar yol düzleminde, sürülebilir alanın ve şerit boyasının üstünde. Haritadaki
boşluklar kameranın göremediği yönler.*

**[▶ Tarayıcıda dene](https://huggingface.co/spaces/byomer1021/otonomarac)**: bir klip yükle,
işaretlenmiş videoyu ve ölçüm raporunu al. Kurulum yok.

---

## Ne kadar iyi?

On KITTI sürüşü, 348 araç. Hiçbiri yöntem seçilirken kullanılmadı.

| | Sürüm 1 | Sürüm 2 |
|---|---|---|
| Mesafe, medyan hata | %9,5 [8,4 - 10,3] | **%6,8** [6,1 - 7,7] |
| Çarpışma süresi gerçeğin %20 yakınında | %24 [21 - 27] | **%69** [67 - 71] |
| Yaklaşan araç gözlemlerinden süre alanlar | %20 | **%69** |
| Yaklaşmayan araca verilen süreler | 118 | **25** |
| 4 saniyenin altında uyarı, kesinlik ve duyarlık | 0,28 ve 0,19 | **0,72 ve 0,74** |
| Uyarı gereken 23 araçtan uyarılanlar | 9 | **20** |
| Boşuna uyarılan araçlar | **5** | 10 |

Köşeli parantezler, araçlar yeniden rastgele çekildiğinde sonuçların %90'ının düştüğü aralık.
Sürüm 1, kendi formülü ve kendi eşikleriyle aynı kutular üzerinde çalıştırıldı. Üstelik ona
KITTI'nin gerçek kamerası verildi. Bu onu olduğundan iyi gösteriyor, çünkü kendi kamerasının
ölçeği yanlıştı ([aşağıda](#kamera-görüntünün-kendisinden-ölçülüyor)).

![Çarpışma süresi ne kadar şaşıyor, sürüm 1 ve sürüm 2](docs/assets/ttc-error.png)

Yöntem ve bütün eşikler başka altı sürüşte seçildi. Orada mesafe hatası %7,6, sürelerin %20
içinde kalanı %70 çıkmıştı, yani test sürüşlerine geçerken bir şey kaybolmadı. Boşuna uyarıların
çoğu sınırın hemen ötesinde. Altı saniye ve yandan 2,5 metre de haklı uyarı sayılırsa kesinlik
0,72'den 0,95'e çıkıyor.

**Derinlik modeli daha iyi yapmaz mıydı?** Sürüm 1 bu karşılaştırmayı söz verip yapmamıştı. Depth
Anything'in metrik modeli aynı araçlarda %34 şaşıyor, neredeyse hepsi tek bir sabit çarpan.
Öndeki yola göre ölçeklenince %7,9'a [7,4 - 8,5] iniyor. Bu, aşağıda anlatılan cetvelden iyi değil,
birkaç karede bir ikinci bir ağ çalıştırmayı gerektiriyor ve süreye faydası yok. Derinlik bu yüzden
artık isteğe bağlı bir katman ve varsayılan olarak kapalı.

---

## Nasıl ölçüyor?

**Mesafe aracın boyundan çıkıyor.** Boyu `H` metre olan araç görüntüde `h` pikselse `f · H / h`
metre uzaktadır. `H` bilinmiyor ama araç takip edildiği sürece değişmiyor. Sistem onu tekerleklerin
yere değdiği satırdan öğreniyor, en çok da araç yakındayken, çünkü orada bir piksellik hata birkaç
santimetre ediyor. Sonrasında aracın kendisi cetvel oluyor. Sürüm 1 mesafeyi her karede temas
satırından okuyordu ve bizim araç burnunu her indirdiğinde mesafe zıplıyordu.

**Süre kutunun ne hızla büyüdüğünden çıkıyor.** Araç sabit hızla yaklaşırken `1 / h` düz bir çizgi
boyunca azalır ve temas anında sıfıra ulaşır. Son 1,2 saniyeye uydurulan doğru süreyi veriyor.
Aracın boyu da odak uzaklığı da sadeleştiği için bu, kamerası bilinmeyen videoda da çalışıyor.
Uydurma kendi standart hatasını da veriyor. Hata değerin beşte birini geçerse süre yazılmıyor.

### Kamera görüntünün kendisinden ölçülüyor

Metre için odak uzaklığı, ufuk ve kamera yüksekliği gerekiyor. Sürüm 1 yolun üstünde elle dört
nokta seçiyor ve aradaki parçanın 12 metre olduğunu *varsayıyordu*.
[`scripts/calibrate_camera.py`](scripts/calibrate_camera.py) ne nokta istiyor ne de yol hakkında bir
varsayım. Ufku ve yüksekliği yüzlerce araç kutusundan, odak uzaklığını duvar ve direklerin
eğiminden okuyor.

| 1920×1080 | Maltepe kamerası | İstanbul kamerası |
|---|---|---|
| Ufuk, araç kutularından | 750. satır [747 - 754] | 721. satır [718 - 723] |
| Ufuk bir daha, şerit çizgilerinden | 758. satır | 732. satır |
| Odak uzaklığı | 816 piksel [792 - 840] | 1176 piksel [1128 - 1202] |
| Kamera yüksekliği | 0,97 m | 1,35 m |
| Sürüm 1'in "12 metre" dediği parça aslında | **17,3 m** | **3,7 m** |

Cevabın bilindiği KITTI'de aynı betik ufku 176,5. satırda (doğrusu 172,9), kamerayı 1,63 metrede
(doğrusu 1,65) buluyor.

---

## Yağmur, sis ve gece

KITTI gündüz ve kuru. Yağmur ve karanlık yalnızca altı dashcam klibinde var, orada da lazer yok.
Süreler yine de sonradan bakarak sınanabiliyor. Sistem *t* anında yalnızca geçmişi görüyor. Kayıtta
ise bir sonraki saniye de var, yani aracın *t* anında gerçekten ne hızla büyüdüğü sonradan okunup
karşılaştırılabiliyor. KITTI'de lazerin %66 dediği yerde bu sınav %64 diyor. Yani adil bir hakem,
biraz da sert.

| Klip | Parlaklık | Sürüm 1, %20 içinde | Sürüm 2, %20 içinde | %30 içinde | Gözlem |
|---|---|---|---|---|---|
| Kuru, şehir | 114 | %17 | **%50** | %69 | 4.794 |
| Kuru, kırsal | 132 | süre vermedi | **%71** | %79 | 24 |
| Yağmur, açık yol | 129 | %0 | **%45** | %51 | 207 |
| Yağmur, sis | 128 | çok az | **%48** | %61 | 98 |
| Gece, otoyol | 28 | çok az | **%32** | %43 | 143 |
| Gece, şehir | 16 | %7 | **%20** | %46 | 308 |

Sürüm 1 yağmurda ve karanlıkta susuyor, buna da kapsam sınırı diyordu. Sebep hava değilmiş, temas
satırıymış. Yağmurun bedeli artık küçük. **Gece hâlâ kullanılamaz:** karanlık şehirde beş süreden
dördü gerçeğin beşte birinden fazla şaşıyor.

---

## Sürüm 1 neyi yanlış söyledi?

| Sürüm 1 ne diyordu | Ölçülen | Neden |
|---|---|---|
| Çarpışma süresi ölçek belirsizliğinden etkilenmiyor | Süreleri ortanca durumda %28 kısaydı | Mesafeyi kameradan değil, 6 metre ilerideki bir yol çizgisinden ölçüyordu. Mesafe bölü hızda ölçek ancak ikisi de kameradan başlarsa sadeleşir |
| Haritadaki metreler bir katsayı kadar belirsiz | Bir kamerada 1,4 kat kısa, ötekinde 3,2 kat uzun | Kalibrasyon parçasının boyu varsayılmıştı |
| Yağmurda ve gece süre yok, bu bir kapsam sınırı | Yağmurda %45 ile %48'i beşte bir içinde | Titreyen dedektör değil, zemine değen satırdı |
| Canlı demo örnek klipte haritayı gösteriyor | Hiç göstermedi | Gradio örneği başka bir yola kopyalıyor, kod ise yolları karşılaştırıyordu. Artık içeriği karşılaştırıyor |
| "Yöntem B sonra gelecek ve ikisi karşılaştırılacak" | Yukarıda yazılı | Yapılmamıştı |

---

## Sınırlar

- **Gece.** Yukarıdaki tablo.
- **Yoğun trafikte fazla uyarıyor.** Bir dakikalık şehir içi sürüşte 26 araç dört saniyenin altına
  indi, çoğu yanaştığımız kuyruklar. Hiçbir sürücü böyle bir alarmı açık tutmaz.
- **Yalnızca araçlar sınandı.** Yaya ve bisikletli aynı koddan 1,70 metrelik tipik boyla geçiyor,
  ne kadar tuttuğu ölçülmedi.
- **Süre kamerada bitiyor, tamponda değil.** Tampon 1,5 ile 2 metre daha ileride.
- **Son 1,2 saniyeye bakıyor.** Öndeki araç sert fren yaparsa süre gecikmeyle uyuyor.
- **Yanımızdan geçen araçlar kadrajın kenarında kesiliyor** ve süreleri fazla uzun çıkıyor.
  Kendi yolumuzdaki araçlar kadrajı doldurana kadar bundan etkilenmiyor.
- **Yol düz ve kamera yatay sayılıyor.** Kameralarımız bir iki derece yan yatık, bu hesaba katılmıyor.
  Hiçbir klipte dik yokuş da yok.
- **Dashcam kliplerindeki metreler tipik otomobilin 1,50 metre olmasına dayanıyor.** Orada lazer
  yok. Trafik ortalamada %5 uzunsa bütün mesafeler %5 kısa çıkar.

---

## Kurulum

Python 3.10 ve üstü. Önce donanıma uygun PyTorch, sonra gerisi:

```bash
git clone https://github.com/Byomer1021/otonomarac && cd otonomarac
python -m venv .venv                  # Windows: .venv\Scripts\activate, digerleri: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
python scripts/smoke_test.py          # her katmani sentetik bir karede bir kez calistirir
```

Pascal kartlar (GTX 10xx) PyTorch'un `cu118` sürümünü istiyor. Model ağırlıkları ilk çalıştırmada iniyor.

## Kullanım

```bash
python -m perception.cli --input surus.mp4                                # her video: kutu, takip, sure
python scripts/calibrate_camera.py surus.mp4 --hood 0.85                  # kamerani bir kez olc
python -m perception.cli --input surus.mp4 --config configs/maltepe.yaml  # kamera belliyse metre ve harita
python app.py                                                             # web arayuzu (requirements-app.txt)
```

`--hood` kaputun başladığı yer, görüntü yüksekliğine oranla. Kalibrasyon betiği, config dosyasının
`camera:` bölümüne yazılacak dört sayıyı veriyor. Onlar yoksa metre ve harita gösterilmiyor, çünkü
uydurma değerler ölçülmüş gibi görünürdü.

İki ayar adının düşündürdüğünden farklı davranıyor. `detection.conf` düşük kalmalı (0,05), çünkü
ByteTrack kaybolan izleri zayıf tespitlerden kurtarıyor ve yüksek eşik onları baştan atıyor.
`match_thresh` büyüdükçe de eşleştirme gevşiyor, çünkü sınırladığı şey `1 - IoU`.

## Hız

Dizüstü işlemcisinde (Core i7-8750H, ekran kartı kullanılmadan), [`examples/`](examples) klibinin 150
karesi üzerinden ortalama. Her hücre iki koşunun aralığı, makine o sırada başka iş yapmıyordu.

| Kare başına milisaniye | Tam ayar ([maltepe.yaml](configs/maltepe.yaml)) | Hafif ayar ([spaces.yaml](configs/spaces.yaml)) |
|---|---:|---:|
| Tespit | 113-133 | 40-46 |
| Segmentasyon, atladığı karelere yayılmış | 54-61 | 16-18 |
| Çizim | 10-12 | 3-4 |
| Takip | 3-4 | 3 |
| Mesafe, çarpışma süresi ve uyarı birlikte | 0,6 | 0,6 |
| **Karenin tamamı** | **197-226** (saniyede 4-5 kare) | **68-78** (saniyede 13-15 kare) |

Yani tam ayar bu makinede gerçek zamanlı değil, hafif ayar da saniyede 30 karelik görüntünün yaklaşık
yarısına yetişiyor. v2'nin eklediği hesap bir milisaniyeyi bulmuyor.

Ücretsiz CPU katmanı daha hafif bir ayar kullanıyor ([configs/spaces.yaml](configs/spaces.yaml)): en küçük
dedektör 480 pikselde, segmentasyon on karede bir. Uygulama ilk 15 saniyeyi çevrimdışı işliyor.

## Sayıları yeniden üretmek

Kutular, izler ve lazer mesafeleri [`results/`](results) içinde. Yani puanlamak için ne video ne model
gerekiyor. Testler yukarıdaki tablolardaki her sayıyı yeniden hesaplıyor.

```bash
pip install pytest && python -m pytest       # results/*.json dosyalarini saklanan kutulardan hesaplar
python scripts/kitti_score.py                # KITTI'de mesafe, sure, uyari
python scripts/failure_analysis.py           # alti dashcam klibi
python scripts/fetch_kitti.py                # ~5 GB, yalniz sol kamera ve 3B kutular
python scripts/kitti_run.py --part test      # tespit, takip ve derinlik bastan, CPU'da saatler
```

## Klasörler

```
src/perception/   detection, tracking, ranging, risk, bev, segmentation, depth, visualize, pipeline
scripts/          calibrate_camera, kitti_*, failure_analysis, tracking_sweep, make_demo, smoke_test, deploy_space
configs/          kamera basina bir dosya
results/          saklanan kutular, izler, lazer mesafeleri ve onlardan hesaplanan puanlar
docs/             hata analizi ve muhendislik gunlugu
tests/            olcum kodu ve yayimlanan butun sayilar
```

## Veri ve lisans

Kod MIT. Dedektör (Ultralytics YOLOv8) AGPL-3.0 ve ayrıca iniyor.

`results/kitti_*` tabloları [KITTI ham verisinden](https://www.cvlibs.net/datasets/kitti/raw_data.php) türetildi
(Geiger, Lenz, Stiller ve Urtasun, *Vision meets Robotics: The KITTI Dataset*, 2013). KITTI, CC BY-NC-SA 3.0 ile
dağıtılıyor ve aynı koşullar bu tablolar için de geçerli. Depoda KITTI görüntüsü yok.

Örnek klipte (`examples/maltepe.mp4`) ve ondan üretilen demoda plakalar bulanık.
