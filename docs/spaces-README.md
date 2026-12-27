---
title: Otonomarac - Surus Algisi
emoji: 🚗
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# Otonomaraç: tek kameradan sürüş algısı

Öne bakan tek bir kameradan araçları bulup takip ediyor, her birinin kaç metre ötede olduğunu ve
çarpışmaya kaç saniye kaldığını yazıyor. Yanına sürülebilir alanı ve kuşbakışı haritayı çiziyor.

Mesafe için derinlik ağı kullanmıyor. Aracın boyu bir kez ölçülüyor, sonrasında aracın kendisi cetvel
oluyor. Süre ise aracın görüntüde ne hızla büyüdüğünden çıkıyor, yani metreye ihtiyacı yok. İkisi de
KITTI'nin lazeriyle ölçüldü: mesafe hatasının medyanı %6,8, sürelerin %69'u gerçeğin %20 yakınında.

Ücretsiz CPU katmanında çalışıyor ve gerçek zamanlı değil. Video yükleniyor, ilk 15 saniyesi çevrimdışı
işleniyor, sonuç dönüyor.

Bu bir araştırma demosudur, araçta kullanılmak için değildir. Kaynak kod, ölçümler ve günlük:
[github.com/Byomer1021/otonomarac](https://github.com/Byomer1021/otonomarac)
