"""Ablasyon koşulları (calistir.py bittikten sonra).  Kullanım: python ablasyon.py"""
from joblib import Parallel, delayed

from calistir import S, dogrula, sinama
from talkmoves import *

if __name__ == "__main__":
    o = pd.read_pickle(S / "ornekler.pkl")
    o["k1ham"] = o.k1.str.replace(r"(^| )[ts]_", r"\1", regex=True)      # konuşmacı ön ekini sil
    E, e, v = egitim_dogrulama(o)
    T = o[o.bolum == "test"].reset_index(drop=True)
    par = Parallel(n_jobs=2, verbose=5)
    g = pd.DataFrame(sum(par(delayed(dogrula)(k, e, v) for k in ABLASYON), []))
    g.to_csv(S / "ablasyon_izgara.csv", index=False)
    en = g.sort_values("f1", ascending=False).drop_duplicates("kosul").set_index("kosul").loc[list(ABLASYON)]
    r = par(delayed(sinama)(k, en.C[k], en.us[k], E, T) for k in ABLASYON)
    P = {k: p for k, n, p in r}
    ana = pd.read_csv(S / "tahminler.csv")
    y, kume = T.y.values, T.grup.values
    satir = []
    for k, p in P.items():
        f = f1_cm(confusion_matrix(y, p, labels=range(7)))
        lo, hi = macro_ga(y, p, kume)
        satir.append(dict(kosul=k, C=en.C[k], us=en.us[k], dogrulama=en.f1[k], macro_f1=f.mean(), alt=lo, ust=hi,
                          dogruluk=(p == y).mean(), **dict(zip(SINIFLAR, f))))
    pd.DataFrame(satir).to_csv(S / "ablasyon.csv", index=False)
    tum = {**{c: ana[c].values for c in KOSULLAR}, **P}
    fark = []
    for a, b in (("B0 Yalnız hedef", "A1 Yalnız yakınlık"), ("B0 Yalnız hedef", "A2 Yalnız sözcüksel örtüşme"),
                 ("A2 Yalnız sözcüksel örtüşme", "T-Örtüşme"), ("A3 Son 1 cümle, konuşmacısız", "M1 Son 1 cümle"),
                 ("T-Örtüşme", "A4 Son 1 cümle + örtüşme")):
        n, lo, hi, p = bootstrap(y, tum[a], tum[b], kume)
        fark.append(dict(a=a, b=b, fark=n[-1], alt=lo[-1], ust=hi[-1], p=p[-1]))
    fark = pd.DataFrame(fark)
    fark["p_holm"] = holm(fark.p)
    fark.to_csv(S / "ablasyon_farklar.csv", index=False)
    pd.DataFrame(P).to_csv(S / "ablasyon_tahminler.csv", index=False)
    print("TAMAM")
