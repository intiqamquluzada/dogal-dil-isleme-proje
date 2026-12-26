"""T-Örtüşme modelinin katsayıları ve örnek türüne göre başarım (calistir.py bittikten sonra)."""
from talkmoves import *

S = Path("sonuclar")
if __name__ == "__main__":
    o = pd.read_pickle(S / "ornekler.pkl")
    E, T = (o[o.bolum == b].reset_index(drop=True) for b in ("egitim", "test"))
    a = pd.read_csv(S / "test.csv").set_index("kosul").loc["T-Örtüşme"]
    v = TfidfVectorizer(lowercase=False, token_pattern=r"\S+", ngram_range=(1, 2), min_df=3, sublinear_tf=True, dtype=np.float32)
    X = v.fit_transform(E.hedef)
    s = MaxAbsScaler()
    m = model(a.C, a.us, E.y).fit(hstack([X, csr_matrix(s.fit_transform(ortusme(E.hedef, E.sonS, E.uzaklik)))]).tocsr(), E.y)
    ad = np.array(v.get_feature_names_out())
    r = []
    for i, c in enumerate(SINIFLAR):
        k = m.coef_[i]
        r.append(dict(sinif=c, ngram="; ".join(ad[np.argsort(-k[:-7])[:8]]), **{f"o{j+1}": k[-7 + j] for j in range(7)}))
    pd.DataFrame(r).to_csv(S / "katsayilar.csv", index=False)

    P = pd.read_csv(S / "tahminler.csv")
    n = T.hedef.str.split().str.len()
    grup = {"Öğrenciden hemen sonra": T.onceki == "S", "Öğretmenin kendi cümlesinden sonra": T.onceki != "S",
            "1–3 sözcük": n <= 3, "4–10 sözcük": n.between(4, 10), "11+ sözcük": n > 10}
    pd.DataFrame([dict(tur=g, n=int(q.sum()), **{k: macro(T.y[q], P[k][q]) for k in ("B0 Yalnız hedef", "M1 Son 1 cümle", "T-Örtüşme")})
                  for g, q in grup.items()]).to_csv(S / "turler.csv", index=False)
    print(pd.read_csv(S / "katsayilar.csv").round(2).to_string()); print(pd.read_csv(S / "turler.csv").round(3).to_string())
