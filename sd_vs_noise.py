"""sd of the velocity estimates vs white noise, standard estimator vs split noise
(the code's --mat-noise), from the summaries noise_scan_report.sh writes.  Run
from the boost folder:
    python sd_vs_noise.py
The two estimators share each data sim's CMB sky, so their difference is measured
paired: a bootstrap over data sims resamples both together.

Three directions: along the input velocity, and two across it,
    across_RA   towards increasing RA at the input direction (east)
    across_Dec  towards increasing Dec at the input direction (north)
For each estimator (aberration, modulation, joint) and direction, two plots in
sd_vs_noise/:
    <estimator>_<direction>_sd.png     sd of the standard and split-noise estimates
    <estimator>_<direction>_diff.png   split-noise sd minus standard sd (paired)
18 in all.  Also prints a table and writes sd_vs_noise/sd_vs_noise.csv.  The
existing 14 uK-arcmin run (cache_boost/dr6_act_lensed_lout10) is included if both
its summaries are there."""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = [(5, "dr6_act_nt5_lensed_lout10"), (10, "dr6_act_nt10_lensed_lout10"),
          (14, "dr6_act_lensed_lout10"), (15, "dr6_act_nt15_lensed_lout10"),
          (20, "dr6_act_nt20_lensed_lout10"), (25, "dr6_act_nt25_lensed_lout10")]
EST = ("aberration", "modulation", "joint")
DIRS = ("along", "across_RA", "across_Dec")
DIR_TEXT = {"along": "along the input direction",
            "across_RA": "across the input direction, towards increasing RA",
            "across_Dec": "across the input direction, towards increasing Dec"}
NBOOT = 4000
OUTDIR = "sd_vs_noise"
rng = np.random.default_rng(1)


def basis(v):
    """Unit vectors along v, east (increasing RA) and north (increasing Dec) at v."""
    n = v / np.linalg.norm(v)
    east = np.cross([0.0, 0.0, 1.0], n)
    east /= np.linalg.norm(east)
    north = np.cross(n, east)
    return {"along": n, "across_RA": east, "across_Dec": north}


rows = []
for nt, tag in LEVELS:
    p_std = os.path.join("cache_boost", tag, "summary.npz")
    p_spl = os.path.join("cache_boost", tag, "mat_noise", "summary.npz")   # split noise
    if not (os.path.exists(p_std) and os.path.exists(p_spl)):
        print(f"{nt:>2} uK-arcmin: missing {p_std if not os.path.exists(p_std) else p_spl}")
        continue
    s, m = np.load(p_std), np.load(p_spl)
    axes = basis(s["v_true"])
    for e in EST:
        for dname, dvec in axes.items():
            a, b = s[e + ".vel"] @ dvec, m[e + ".vel"] @ dvec
            n = min(len(a), len(b))            # data sims 0..n-1 in both, same CMB
            a, b = a[:n], b[:n]
            sa, sb = a.std(ddof=1), b.std(ddof=1)
            idx = rng.integers(0, n, (NBOOT, n))
            A, B = a[idx].std(axis=1, ddof=1), b[idx].std(axis=1, ddof=1)
            rows.append(dict(noise=nt, est=e, dir=dname, n=n,
                             sd_std=sa, err_std=A.std(), sd_split=sb, err_split=B.std(),
                             diff=sb - sa, err_diff=(B - A).std(),
                             ratio=sb / sa, err_ratio=(B / A).std(),
                             corr=np.corrcoef(a, b)[0, 1]))

if not rows:
    raise SystemExit("no summaries yet: run noise_scan_report.sh first")
os.makedirs(OUTDIR, exist_ok=True)

print(f"sd of the velocity estimate, km/s ({NBOOT} paired bootstrap resamples)\n")
print(f"{'est':10s} {'direction':10s} {'noise':>5s} {'n':>5s} {'standard':>14s} "
      f"{'split noise':>14s} {'split - std':>13s} {'ratio':>16s} {'corr':>5s}")
for r in rows:
    print(f"{r['est']:10s} {r['dir']:10s} {r['noise']:5d} {r['n']:5d} "
          f"{r['sd_std']:7.1f} ± {r['err_std']:4.1f} {r['sd_split']:7.1f} ± {r['err_split']:4.1f}"
          f" {r['diff']:+6.1f} ± {r['err_diff']:4.1f} {r['ratio']:7.4f} ± {r['err_ratio']:.4f}"
          f" {r['corr']:5.2f}")
with open(os.path.join(OUTDIR, "sd_vs_noise.csv"), "w") as f:
    keys = list(rows[0])
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(str(r[k]) for k in keys) + "\n")

INK, GREY = "#222222", "0.6"
C_STD, C_SPL = "#2a6fdb", "#d1495b"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
for e in EST:
    for d in DIRS:
        rs = [r for r in rows if r["est"] == e and r["dir"] == d]
        x = np.array([r["noise"] for r in rs], float)
        nsim = min(r["n"] for r in rs)
        sub = f"DR6 mask, lensed CMB, ACT preset with the white noise varied ({nsim} data sims each)"

        fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
        ax.errorbar(x - 0.15, [r["sd_std"] for r in rs], [r["err_std"] for r in rs],
                    fmt="o-", color=C_STD, ms=6, lw=1.8, capsize=3, label="standard")
        ax.errorbar(x + 0.15, [r["sd_split"] for r in rs], [r["err_split"] for r in rs],
                    fmt="s-", color=C_SPL, ms=6, lw=1.8, capsize=3, label="split noise")
        if 14 in x:
            ax.axvline(14, color="0.8", lw=1, ls=":", zorder=0)
        ax.set_xticks(x)
        ax.set_xlabel(r"white noise in T [$\mu$K-arcmin]")
        ax.set_ylabel(f"{e} sd [km/s]")
        ax.set_title(f"{e.capitalize()} sd, {DIR_TEXT[d]}\n{sub}", fontsize=10)
        ax.legend(frameon=False, loc="upper left")
        fig.savefig(os.path.join(OUTDIR, f"{e}_{d}_sd.png"), dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
        ax.errorbar(x, [r["diff"] for r in rs], [r["err_diff"] for r in rs],
                    fmt="o", color=INK, ms=6, capsize=3)
        ax.axhline(0, color=GREY, lw=0.8)
        if 14 in x:
            ax.axvline(14, color="0.8", lw=1, ls=":", zorder=0)
        ax.set_xticks(x)
        ax.set_xlabel(r"white noise in T [$\mu$K-arcmin]")
        ax.set_ylabel("split noise − standard\nsd [km/s, paired]")
        ax.set_title(f"{e.capitalize()}: split-noise sd minus standard sd, {DIR_TEXT[d]}\n{sub}",
                     fontsize=10)
        fig.savefig(os.path.join(OUTDIR, f"{e}_{d}_diff.png"), dpi=200)
        plt.close(fig)

print(f"\nwrote {len(EST) * len(DIRS) * 2} plots and sd_vs_noise.csv to {OUTDIR}/")
