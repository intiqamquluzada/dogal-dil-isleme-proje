"""Tüm deneyleri çalıştırır ve sonuclar/ klasörüne yazar.  Kullanım: python calistir.py <veri_klasoru>"""
import json
import sys
import warnings

from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from talkmoves import *

S = Path("sonuclar"); S.mkdir(exist_ok=True)
C_IZGARA, US_IZGARA = (0.1, 0.3, 1, 3), (0, 0.5, 1)
ANA = ["B0 Yalnız hedef", "K-Öğrenci", "T-Örtüşme", "T-Tümü"]


def dogrula(kosul, e, v):
    X, V = oznitelik(kosul, e, v)
    return [dict(kosul=kosul, C=C, us=u, f1=macro(v.y, model(C, u, e.y).fit(X, e.y).predict(V)))
            for C in C_IZGARA for u in US_IZGARA]


def sinama(kosul, C, u, E, T):
    X, V = oznitelik(kosul, E, T)
    return kosul, X.shape[1], model(C, u, E.y).fit(X, E.y).predict(V)


def capraz(kosul, C, u, E, f, i, j):
    a, b = E.iloc[i].reset_index(drop=True), E.iloc[j].reset_index(drop=True)
    X, V = oznitelik(kosul, a, b)
    return dict(kosul=kosul, kat=f, f1=macro(b.y, model(C, u, a.y).fit(X, a.y).predict(V)))


def dvm(kosul, e, v, E, T):
    X, V = oznitelik(kosul, e, v)
    f = lambda C, u, X, y: LinearSVC(C=C, class_weight=agirlik(y, u), random_state=TOHUM).fit(X, y)
    izg = [(macro(v.y, f(C, u, X, e.y).predict(V)), C, u) for C in (0.03, 0.1, 0.3, 1) for u in US_IZGARA]
    d, C, u = max(izg)
    X, V = oznitelik(kosul, E, T)
    p = f(C, u, X, E.y).predict(V)
    return dict(kosul=kosul, C=C, us=u, dogrulama=d, macro_f1=macro(T.y, p), dogruluk=(p == T.y).mean())


if __name__ == "__main__":
    d, adim, cift = temizle(yukle(sys.argv[1]))
    adim.to_csv(S / "temizleme.csv", index=False)
    cift.to_csv(S / "benzer_dersler.csv", index=False)
    o = baglam_kur(d)
    o.to_pickle(S / "ornekler.pkl"); d.to_pickle(S / "temiz.pkl")
    E, e, v = egitim_dogrulama(o)
    T = o[o.bolum == "test"].reset_index(drop=True)
    pd.DataFrame([dict(kume=n, ornek=len(x), ders=x.ders.nunique(), grup=x.grup.nunique())
                  for n, x in (("Eğitim", e), ("Doğrulama", v), ("Test", T))]).to_csv(S / "bolme.csv", index=False)
    assert not set(e.grup) & set(v.grup) and not set(E.grup) & set(T.grup)

    par = Parallel(n_jobs=2, verbose=5)
    izgara = pd.DataFrame(sum(par(delayed(dogrula)(k, e, v) for k in KOSULLAR), []))
    izgara.to_csv(S / "izgara.csv", index=False)
    en = izgara.sort_values("f1", ascending=False).drop_duplicates("kosul").set_index("kosul").loc[list(KOSULLAR)]

    r = par(delayed(sinama)(k, en.C[k], en.us[k], E, T) for k in KOSULLAR)
    P = {k: p for k, n, p in r}
    boyut = {k: n for k, n, p in r}
    pd.DataFrame(P).assign(y=T.y).to_csv(S / "tahminler.csv", index=False)
    y, kume = T.y.values, T.grup.values
    satir = []
    for k, p in P.items():
        lo, hi = macro_ga(y, p, kume)
        f = f1_cm(confusion_matrix(y, p, labels=range(7)))
        satir.append(dict(kosul=k, C=en.C[k], us=en.us[k], oznitelik=boyut[k], dogrulama=en.f1[k], macro_f1=f.mean(),
                          alt=lo, ust=hi, dogruluk=(p == y).mean(), macro_f1_6=f[1:].mean(), **dict(zip(SINIFLAR, f))))
    pd.DataFrame(satir).to_csv(S / "test.csv", index=False)

    plan = [("B0 Yalnız hedef", k) for k in KOSULLAR if k[0] != "B"] + [
        ("K-Öğretmen", "K-Öğrenci"), ("K-Öğrenci", "K-İkisi"), ("K-Öğrenci", "T-Örtüşme"),
        ("T-Örtüşme", "T-Tümü"), ("K-İkisi", "T-Tümü"), ("M1 Son 1 cümle", "M10 Son 10 cümle")]
    fark = []
    for a, b in plan:
        n, lo, hi, p = bootstrap(y, P[a], P[b], kume)
        fark += [dict(a=a, b=b, olcut=s, fark=n[i], alt=lo[i], ust=hi[i], p=p[i])
                 for i, s in enumerate(SINIFLAR + ["Macro-F1"])]
    fark = pd.DataFrame(fark)
    m = fark.olcut == "Macro-F1"
    fark.loc[m, "p_holm"] = holm(fark.p[m])
    fark.to_csv(S / "farklar.csv", index=False)

    kat = list(GroupKFold(5, shuffle=True, random_state=TOHUM).split(E, groups=E.grup))
    pd.DataFrame(par(delayed(capraz)(k, en.C[k], en.us[k], E, f, i, j) for k in ANA
                     for f, (i, j) in enumerate(kat))).to_csv(S / "capraz.csv", index=False)
    pd.DataFrame(par(delayed(dvm)(k, e, v, E, T) for k in ANA)).to_csv(S / "dvm.csv", index=False)
    print("TAMAM")
