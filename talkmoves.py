"""TalkMoves: konuşma bağlamının öğretmen konuşma işlevi sınıflandırmasına etkisi.
Veri yükleme, temizleme, bağlam çıkarma, öznitelik kurma, eğitim ve değerlendirme işlevleri."""
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MaxAbsScaler

TOHUM = 42
SINIFLAR = ["Yok", "Birlikte tutma", "İlişkilendirme", "Tekrar etme",
            "Yeniden ifade", "Doğruluk", "Gerekçe"]
SINIF_EN = ["None", "Keeping Everyone Together", "Getting Students to Relate", "Restating",
            "Revoicing", "Pressing for Accuracy", "Pressing for Reasoning"]
MAKS_K = 10

# ---------------------------------------------------------------- veri
def normalle(s):
    """Küçük harf + harf/rakam dışı karakterleri boşluğa çevirme."""
    return re.sub(r"\W+", " ", str(s).lower()).strip()


def yukle(klasor):
    """Resmî eğitim (504) ve test (63) dosyalarını okur."""
    klasor = Path(klasor)
    parcalar = []
    for bolum, ad in (("egitim", "train_data_504.xlsx"), ("test", "test_data_63.xlsx")):
        d = pd.read_excel(klasor / ad, keep_default_na=False, na_values=[""])
        d["bolum"] = bolum
        parcalar.append(d)
    d = pd.concat(parcalar, ignore_index=True)
    return d.rename(columns={"Transcript": "ders", "Speaker": "konusmaci",
                             "Sentence": "cumle", "Tag": "etiket"})[
        ["bolum", "ders", "konusmaci", "cumle", "etiket"]]


def benzer_dersler(d, esik=0.2, en_az_kelime=6):
    """Uzun cümleleri örtüşen ders çiftleri. Oran = ortak / küçük dersin cümle kümesi."""
    kume = {}
    for k, g in d.groupby(["bolum", "ders"]):
        kume[k] = {c for c in g.metin if len(c.split()) >= en_az_kelime}
    cift = []
    for a, b in itertools.combinations(kume, 2):
        m = min(len(kume[a]), len(kume[b]))
        if m >= 5:
            o = len(kume[a] & kume[b]) / m
            if o >= esik:
                cift.append((a, b, m, o))
    return pd.DataFrame(cift, columns=["a", "b", "kucuk", "oran"]).sort_values("oran", ascending=False)


def temizle(d):
    """Temizleme adımlarını uygular; (veri, adım tablosu, benzer ders çiftleri) döndürür."""
    adim = []
    def say(ad):
        adim.append((ad, len(d), int((d.konusmaci == "T").sum()), d.ders.nunique()))
    say("Ham veri")
    d = d.assign(metin=d.cumle.fillna("").map(normalle))
    d = d[~d.metin.isin(["", "nan"])]          # "nan": derlenmiş dosyada kayıp cümlenin metne dönüşmüş hâli
    say("Boş cümleler çıkarıldı")
    cift = benzer_dersler(d)
    boy = d.groupby("ders").size()
    at = set()
    for r in cift[cift.oran >= 0.8].itertuples():       # neredeyse aynı ders: küçüğü at
        if r.a[0] == r.b[0] == "egitim" and not {r.a[1], r.b[1]} & at:
            at.add(min((r.a[1], r.b[1]), key=lambda x: (boy[x], x)))
    d = d[~d.ders.isin(at)]
    say("Tekrar eden eğitim dersleri çıkarıldı")
    # kalan benzer dersler aynı grupta tutulur (birleşim-bul)
    ust = {x: x for x in d.ders.unique()}
    def bul(x):
        while ust[x] != x:
            x = ust[x]
        return x
    for r in cift.itertuples():
        if r.a[1] in ust and r.b[1] in ust:
            ust[bul(r.a[1])] = bul(r.b[1])
    d = d.assign(grup=d.ders.map(bul)).reset_index(drop=True)
    return d, pd.DataFrame(adim, columns=["adım", "cümle", "öğretmen cümlesi", "ders"]), cift


# ---------------------------------------------------------------- bağlam
def baglam_kur(d):
    """Her öğretmen cümlesi için YALNIZCA geçmiş cümlelerden bağlam alanları üretir."""
    satir = []
    for (bolum, ders), g in d.groupby(["bolum", "ders"], sort=False):
        gecmis, son = [], {"T": "", "S": ""}
        sonS_uzaklik = 99
        for kon, metin, et in zip(g.konusmaci, g.metin, g.etiket):
            if kon == "T" and pd.notna(et):
                r = dict(bolum=bolum, ders=ders, grup=g.grup.iloc[0], hedef=metin, y=int(et),
                         sonT=son["T"], sonS=son["S"], uzaklik=sonS_uzaklik,
                         onceki=gecmis[-1][0] if gecmis else "-")
                for i in range(1, MAKS_K + 1):
                    r[f"c{i}"] = (" ".join(gecmis[-i][0].lower() + "_" + w for w in gecmis[-i][1].split())
                                  if len(gecmis) >= i else "")
                satir.append(r)
            gecmis.append((kon, metin))
            son[kon] = metin
            sonS_uzaklik = 1 if kon == "S" else min(sonS_uzaklik + 1, 99)
    o = pd.DataFrame(satir)
    for k in (1, 2, 3, 5, 10):          # son k cümle, konuşmacı ön ekiyle tek torba
        o[f"k{k}"] = o[[f"c{i}" for i in range(1, k + 1)]].agg(" ".join, axis=1).str.strip()
    # denetim: aynı bölümdeki rastgele bir öğretmen cümlesinin son öğrenci cümlesi
    rng = np.random.default_rng(TOHUM)
    o["rastS"], o["rastUz"] = "", 99
    for b in o.bolum.unique():
        i = np.where(o.bolum == b)[0]
        j = rng.permutation(i)
        o.loc[i, "rastS"] = o.sonS.values[j]
        o.loc[i, "rastUz"] = o.uzaklik.values[j]
    return o.drop(columns=[f"c{i}" for i in range(1, MAKS_K + 1)])


def ortusme(hedef, ogrenci, uzaklik):
    """Hedef cümle ile öğrenci cümlesi arasındaki sözcüksel ilişki (7 öznitelik)."""
    r = np.zeros((len(hedef), 7), dtype=np.float32)
    for i, (h, s, u) in enumerate(zip(hedef, ogrenci, uzaklik)):
        hl, sl = h.split(), s.split()
        H, S = set(hl), set(sl)
        if S:
            n = len(H & S)
            hb, sb = set(zip(hl, hl[1:])), set(zip(sl, sl[1:]))
            r[i, 0] = n / len(H)                       # hedefin ne kadarı öğrenciden
            r[i, 1] = n / len(S)                       # öğrencinin ne kadarı tekrarlandı
            r[i, 2] = n / len(H | S)                   # Jaccard
            r[i, 3] = f" {h} " in f" {s} "             # hedef, öğrenci cümlesinin birebir parçası
            r[i, 4] = f" {s} " in f" {h} "             # öğrenci cümlesi hedefin içinde
            r[i, 5] = len(hb & sb) / max(len(hb), 1)   # ortak ikili oranı
        r[i, 6] = 1 / u                                # yakınlık
    return r


# koşul adı -> (TF-IDF alanları, örtüşme özniteliği için (öğrenci alanı, uzaklık alanı))
KOSULLAR = {
    "B0 Yalnız hedef": (["hedef"], None),
    "M1 Son 1 cümle": (["hedef", "k1"], None),
    "M2 Son 2 cümle": (["hedef", "k2"], None),
    "M3 Son 3 cümle": (["hedef", "k3"], None),
    "M5 Son 5 cümle": (["hedef", "k5"], None),
    "M10 Son 10 cümle": (["hedef", "k10"], None),
    "K-Öğretmen": (["hedef", "sonT"], None),
    "K-Öğrenci": (["hedef", "sonS"], None),
    "K-İkisi": (["hedef", "sonT", "sonS"], None),
    "T-Örtüşme": (["hedef"], ("sonS", "uzaklik")),
    "T-Tümü": (["hedef", "sonT", "sonS"], ("sonS", "uzaklik")),
    "D-Rastgele öğrenci": (["hedef", "rastS"], ("rastS", "rastUz")),
}
# Ablasyon: üçüncü öğe, örtüşme matrisinden kullanılacak sütunlar (0-5 sözcüksel, 6 yakınlık)
ABLASYON = {
    "A1 Yalnız yakınlık": (["hedef"], ("sonS", "uzaklik", [6])),
    "A2 Yalnız sözcüksel örtüşme": (["hedef"], ("sonS", "uzaklik", [0, 1, 2, 3, 4, 5])),
    "A3 Son 1 cümle, konuşmacısız": (["hedef", "k1ham"], None),
    "A4 Son 1 cümle + örtüşme": (["hedef", "k1"], ("sonS", "uzaklik")),
}


def oznitelik(kosul, egt, *digerleri):
    """TF-IDF ve ölçekleyici yalnızca `egt` üzerinde kurulur."""
    alanlar, ort = {**KOSULLAR, **ABLASYON}[kosul]
    cikti = [[] for _ in range(1 + len(digerleri))]
    for a in alanlar:
        v = TfidfVectorizer(lowercase=False, token_pattern=r"\S+", ngram_range=(1, 2),
                            min_df=3, sublinear_tf=True, dtype=np.float32)
        cikti[0].append(v.fit_transform(egt[a]))
        for c, x in zip(cikti[1:], digerleri):
            c.append(v.transform(x[a]))
    if ort:
        s = MaxAbsScaler()
        for n, (c, x) in enumerate(zip(cikti, (egt,) + digerleri)):
            m = ortusme(x.hedef, x[ort[0]], x[ort[1]])
            if len(ort) == 3:
                m = m[:, ort[2]]
            c.append(csr_matrix(s.fit_transform(m) if n == 0 else s.transform(m)))
    return [hstack(c).tocsr() for c in cikti]


def agirlik(y, us):
    """Sınıf ağırlığı = (ters sıklık)^us. us=0 ağırlıksız, us=1 'balanced'."""
    n = np.bincount(y, minlength=7)
    w = (len(y) / (7 * n)) ** us
    return dict(enumerate(w))


def model(C, us, y):
    return LogisticRegression(C=C, class_weight=agirlik(y, us), max_iter=400, tol=1e-3)


# ---------------------------------------------------------------- değerlendirme
def f1_cm(cm):
    """Karışıklık matris(ler)inden sınıf F1'leri; son iki boyut 7x7."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    p = cm.sum(-1) + cm.sum(-2)
    return np.divide(2 * tp, p, out=np.zeros_like(tp, dtype=float), where=p > 0)


def macro(y, p):
    return f1_cm(confusion_matrix(y, p, labels=range(7))).mean()


def ders_cm(y, p, kume):
    return np.stack([confusion_matrix(y[kume == k], p[kume == k], labels=range(7))
                     for k in np.unique(kume)])


def bootstrap(y, pa, pb, kume, B=10000):
    """Ders kümeli eşleştirilmiş bootstrap: b-a farkı (sınıf F1'leri + macro)."""
    A, Bm = ders_cm(y, pa, kume), ders_cm(y, pb, kume)
    n = len(A)
    w = np.random.default_rng(TOHUM).multinomial(n, np.ones(n) / n, size=B)
    f = lambda M: f1_cm(np.tensordot(w, M, 1))
    fa, fb = f(A), f(Bm)
    fark = np.column_stack([fb - fa, (fb - fa).mean(1)])
    nokta = f1_cm(Bm.sum(0)) - f1_cm(A.sum(0))
    nokta = np.append(nokta, nokta.mean())
    p = np.minimum(1, 2 * np.minimum((fark <= 0).mean(0) + 1 / B, (fark >= 0).mean(0) + 1 / B))
    return nokta, np.percentile(fark, 2.5, 0), np.percentile(fark, 97.5, 0), p


def macro_ga(y, p, kume, B=10000):
    M = ders_cm(y, p, kume)
    n = len(M)
    w = np.random.default_rng(TOHUM).multinomial(n, np.ones(n) / n, size=B)
    return np.percentile(f1_cm(np.tensordot(w, M, 1)).mean(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    s = np.argsort(p)
    q = np.empty_like(p)
    m = 0
    for i, k in enumerate(s):
        m = max(m, (len(p) - i) * p[k])
        q[k] = min(1, m)
    return q


def egitim_dogrulama(o):
    """Eğitim derslerini grup düzeyinde %85/%15 ayırır."""
    e = o[o.bolum == "egitim"].reset_index(drop=True)
    i, j = next(GroupShuffleSplit(1, test_size=0.15, random_state=TOHUM).split(e, groups=e.grup))
    return e, e.iloc[i].reset_index(drop=True), e.iloc[j].reset_index(drop=True)
