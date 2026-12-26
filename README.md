# Öğretmen Konuşma İşlevlerinin Sınıflandırılmasında Bağlamın Etkisi

Doğal Dil İşleme – Doktora Final Projesi. TalkMoves veri setinde bağlamın miktarı, konuşmacısı ve temsil biçiminin
öğretmen konuşma işlevi sınıflandırmasına etkisini karşılaştırır.

## Veri

Kaynak: https://github.com/SumnerLab/TalkMoves (CC BY-NC-SA 4.0). Veri bu pakete eklenmemiştir. İndirip şu düzende yerleştirin:

    veri/TalkMoves-main/data/train_data_504.xlsx
    veri/TalkMoves-main/data/test_data_63.xlsx

## Kurulum

Python 3.12 veya üzeri:

    pip install -r requirements.txt

## Çalıştırma sırası

Hızlı doğrulama (birkaç dakika): `TalkMoves_Deney.ipynb` dosyasını açıp bütün hücreleri çalıştırın.

Bütün deneyler (iki çekirdekte yaklaşık 45 dakika, GPU gerekmez):

    python calistir.py veri/TalkMoves-main/data   # ayar araması, test, bootstrap, çapraz doğrulama, DVM
    python ablasyon.py                            # A1–A4 koşulları
    python yorumla.py                             # katsayılar ve örnek türleri
    python sekiller.py                            # Şekil 1–3

## Dosyalar

| Dosya | İçerik |
|---|---|
| `talkmoves.py` | Yükleme, temizleme, bağlam, öznitelik, model ve değerlendirme işlevleri |
| `calistir.py` | Ana deneyler |
| `ablasyon.py` | Ablasyon deneyleri |
| `yorumla.py` | Katsayı ve örnek türü çözümlemesi |
| `sekiller.py` | Şekiller |
| `TalkMoves_Deney.ipynb` | Uçtan uca çalıştırılabilir defter |
| `sonuclar/` | Makaledeki tabloların dayandığı sonuç dosyaları |

Bütün rastgele işlemlerde tohum 42'dir. Farklı kütüphane sürümleri son basamaklarda küçük farklar doğurabilir.
