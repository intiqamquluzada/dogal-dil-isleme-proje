"""Makaledeki şekilleri sonuclar/ içinden üretir."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from talkmoves import *

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
S = Path("sonuclar")
MAVI, GRI, TURUNCU = "#1f5a92", "#9aa5b1", "#c8641b"
tr = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")


def eda():
    o = pd.read_pickle(S / "ornekler.pkl")
    fig, a = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    n = o.y.value_counts().sort_index()
    a[0].barh(SINIFLAR, n, color=MAVI)
    for i, v in enumerate(n):
        a[0].text(v * 1.08, i, f"{v:,}".replace(",", "."), va="center", fontsize=8)
    a[0].set_xscale("log"); a[0].set_xlim(1000, 900000); a[0].invert_yaxis()
    a[0].set_xlabel("Cümle sayısı (log ölçek)"); a[0].set_title("(a) Sınıf dağılımı", fontsize=9)
    m = ortusme(o.hedef, o.sonS, o.uzaklik)[:, 0]
    g = pd.Series(m).groupby(o.y.values).mean()
    a[1].barh(SINIFLAR, g, color=[TURUNCU if i in (3, 4) else GRI for i in range(7)])
    for i, v in enumerate(g):
        a[1].text(v + .02, i, tr(v), va="center", fontsize=8)
    a[1].set_xlim(0, 1.12); a[1].xaxis.set_major_formatter(lambda v, _: tr(v, 1)); a[1].set_xlabel("Ortalama örtüşme oranı"); a[1].set_title("(b) Son öğrenci cümlesiyle örtüşme", fontsize=9)
    fig.tight_layout(); fig.savefig(S / "sekil1.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def pencere():
    t = pd.read_csv(S / "test.csv").set_index("kosul")
    ad = ["B0 Yalnız hedef", "M1 Son 1 cümle", "M2 Son 2 cümle", "M3 Son 3 cümle", "M5 Son 5 cümle", "M10 Son 10 cümle"]
    x, y = [0, 1, 2, 3, 5, 10], t.macro_f1[ad]
    fig, a = plt.subplots(figsize=(5.6, 2.7))
    a.errorbar(x, y, yerr=[y - t.alt[ad], t.ust[ad] - y], color=MAVI, marker="o", capsize=3, lw=1.6)
    for i, v in zip(x, y):
        a.annotate(tr(v, 3), (i, v), xytext=(7, 7) if i else (7, -10), textcoords="offset points", fontsize=8)
    k = t.loc["T-Örtüşme"]
    a.axhline(k.macro_f1, color=TURUNCU, ls="--", lw=1.4)
    a.text(10, k.macro_f1 - .006, f"T-Örtüşme: {tr(k.macro_f1, 3)}", color=TURUNCU, ha="right", va="top", fontsize=8)
    a.set_xticks(x); a.set_ylim(.5, .72); a.set_xlabel("Eklenen önceki cümle sayısı (k)"); a.set_ylabel("Test macro-F1")
    a.yaxis.set_major_formatter(lambda v, _: tr(v))
    fig.tight_layout(); fig.savefig(S / "sekil2.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def karisiklik():
    p = pd.read_csv(S / "tahminler.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True)
    for a, k, b in zip(ax, ("B0 Yalnız hedef", "T-Örtüşme"), ("(a) B0: yalnız hedef", "(b) T-Örtüşme")):
        c = confusion_matrix(p.y, p[k], labels=range(7), normalize="true") * 100
        a.imshow(c, cmap="Blues", vmin=0, vmax=100)
        for i in range(7):
            for j in range(7):
                a.text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color="white" if c[i, j] > 55 else "#222")
        a.set_xticks(range(7), SINIFLAR, rotation=45, ha="right", fontsize=7.5); a.set_yticks(range(7), SINIFLAR, fontsize=7.5)
        a.set_title(b, fontsize=9); a.set_xlabel("Tahmin"); a.spines[:].set_visible(False)
    ax[0].set_ylabel("Gerçek etiket")
    fig.tight_layout(); fig.savefig(S / "sekil3.png", dpi=220, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    eda(); pencere(); karisiklik()
