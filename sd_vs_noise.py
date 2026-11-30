"""sd along the input direction vs white noise, standard estimator vs --mat-noise,
from the summaries noise_scan_report.sh writes.  Run from the boost folder:
    python sd_vs_noise.py
The two estimators share each data sim's CMB sky, so their difference is measured
paired: a bootstrap over data sims resamples both together.  Prints a table, writes
sd_vs_noise.csv and sd_vs_noise.png.  The existing 14 uK-arcmin run
(cache_boost/dr6_act_lensed_lout10) is included if both its summaries are there."""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = [(5, "dr6_act_nt5_lensed_lout10"), (10, "dr6_act_nt10_lensed_lout10"),
          (14, "dr6_act_lensed_lout10"), (15, "dr6_act_nt15_lensed_lout10"),
          (20, "dr6_act_nt20_lensed_lout10"), (25, "dr6_act_nt25_lensed_lout10")]
EST = ("aberration", "modulation", "joint")
NBOOT = 4000
rng = np.random.default_rng(1)

rows = []
for nt, tag in LEVELS:
    p_std = os.path.join("cache_boost", tag, "summary.npz")
    p_mat = os.path.join("cache_boost", tag, "mat_noise", "summary.npz")
    if not (os.path.exists(p_std) and os.path.exists(p_mat)):
        print(f"{nt:>2} uK-arcmin: missing {p_std if not os.path.exists(p_std) else p_mat}")
        continue
    s, m = np.load(p_std), np.load(p_mat)
    n_in = s["v_true"] / np.linalg.norm(s["v_true"])
    for e in EST:
        a, b = s[e + ".vel"] @ n_in, m[e + ".vel"] @ n_in
        n = min(len(a), len(b))            # data sims 0..n-1 in both, same CMB
        a, b = a[:n], b[:n]
        sa, sb = a.std(ddof=1), b.std(ddof=1)
        idx = rng.integers(0, n, (NBOOT, n))
        A, B = a[idx].std(axis=1, ddof=1), b[idx].std(axis=1, ddof=1)
        d, q = B - A, B**2 - A**2
        rows.append(dict(noise=nt, est=e, n=n, sd_std=sa, err_std=A.std(),
                         sd_mat=sb, err_mat=B.std(), diff=sb - sa, err_diff=d.std(),
                         ratio=sb / sa, err_ratio=(B / A).std(),
                         excess=np.sign(sb**2 - sa**2) * np.sqrt(abs(sb**2 - sa**2)),
                         corr=np.corrcoef(a, b)[0, 1]))

if not rows:
    raise SystemExit("no summaries yet: run noise_scan_report.sh first")
print(f"sd along the input direction, km/s ({NBOOT} paired bootstrap resamples)\n")
print(f"{'est':10s} {'noise':>5s} {'n':>5s} {'standard':>14s} {'mat-noise':>14s}"
      f" {'mat - std':>13s} {'ratio':>14s} {'sqrt(dvar)':>10s} {'corr':>5s}")
for r in rows:
    print(f"{r['est']:10s} {r['noise']:5d} {r['n']:5d} "
          f"{r['sd_std']:7.1f} ± {r['err_std']:4.1f} {r['sd_mat']:7.1f} ± {r['err_mat']:4.1f}"
          f" {r['diff']:+6.1f} ± {r['err_diff']:4.1f} {r['ratio']:7.4f} ± {r['err_ratio']:.4f}"
          f" {r['excess']:10.1f} {r['corr']:5.2f}")
with open("sd_vs_noise.csv", "w") as f:
    keys = list(rows[0])
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(str(r[k]) for k in keys) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
colours = {"aberration": "#2a6fdb", "modulation": "#d1495b", "joint": "#3a3a3a"}
for e in EST:
    rs = [r for r in rows if r["est"] == e]
    x = np.array([r["noise"] for r in rs])
    for key, ls, lab in (("std", "-", "standard"), ("mat", "--", "mat-noise")):
        axes[0].errorbar(x, [r["sd_" + key] for r in rs], [r["err_" + key] for r in rs],
                         ls=ls, marker="o", ms=4, capsize=2, color=colours[e],
                         label=f"{e}, {lab}")
    axes[1].errorbar(x, [r["ratio"] for r in rs], [r["err_ratio"] for r in rs],
                     marker="o", ms=4, capsize=2, color=colours[e], label=e)
axes[0].set_xlabel("T white noise (uK-arcmin)")
axes[0].set_ylabel("sd along input (km/s)")
axes[0].legend(fontsize=8)
axes[1].axhline(1, color="0.6", lw=0.8)
axes[1].set_xlabel("T white noise (uK-arcmin)")
axes[1].set_ylabel("sd mat-noise / sd standard (paired)")
axes[1].legend(fontsize=8)
fig.suptitle("DR6 mask, lensed CMB, ACT preset with the white noise varied")
fig.savefig("sd_vs_noise.png", dpi=150)
print("\nwrote sd_vs_noise.csv and sd_vs_noise.png")
