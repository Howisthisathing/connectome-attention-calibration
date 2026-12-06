"""
make_brainmap_figure.py -- Fig. 4: cohort-mean received-attention maps of the
profile-only model for the first three seeds (0, 1, 2; not selected), next to node strength.
Axial view (left-right x anterior-posterior). Each map is z-scored so colours are comparable.

Usage:  python code/make_brainmap_figure.py   (needs data/scale33_normalized.npz and data/attn_A*.npy)
"""
import os, json, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
SEEDS = [0, 1, 2]

d = np.load(f"{D}/scale33_normalized.npz"); sp = np.load(f"{D}/splits.npz")
xyz = d["coords"]; Xte = d["X_log"][sp["test"]].astype(float)
strength = Xte.sum(2).mean(0)                                         # test-cohort mean strength


def sal(seed):
    f = f"{D}/attn_A.npy" if seed == 0 else f"{D}/attn_A_seed{seed}.npy"
    A = np.asarray(np.load(f, mmap_mode="r"), np.float32)
    return A.sum(3).mean((1, 2)).mean(0)                              # cohort-mean received attention


maps = {s: sal(s) for s in SEEDS}
z = lambda v: (v - v.mean()) / v.std()
stats = {"rho_with_strength": {s: float(spearmanr(maps[s], strength)[0]) for s in SEEDS},
         "rho_between_seeds": {f"{i}-{j}": float(spearmanr(maps[i], maps[j])[0])
                               for i, j in itertools.combinations(SEEDS, 2)}}
json.dump(stats, open(os.path.join(RES, "brainmap_stats.json"), "w"), indent=2)
print(json.dumps(stats, indent=2))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8,
                     "pdf.fonttype": 42})
panels = [("Strength", z(strength), None)] + \
         [(f"Attn. seed {s}", z(maps[s]), stats["rho_with_strength"][s]) for s in SEEDS]
fig, axs = plt.subplots(1, 4, figsize=(3.5, 1.55))
for ax, (title, v, r) in zip(axs, panels):
    o = np.argsort(np.abs(v))                                           # draw extremes on top
    sc = ax.scatter(xyz[o, 0], xyz[o, 1], c=v[o], s=9, cmap="RdBu_r", vmin=-2.5, vmax=2.5,
                    edgecolor="#333", lw=0.2)
    ax.set_title(title, fontsize=7.5, pad=2)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    if r is not None:
        ax.text(0.5, -0.04, f"ρ$_{{str}}$ = {r:.2f}", transform=ax.transAxes, ha="center",
                va="top", fontsize=7.5)
cb = fig.colorbar(sc, ax=axs, fraction=0.03, pad=0.02, shrink=0.8)
cb.set_label("z-score", fontsize=7.5); cb.ax.tick_params(labelsize=7)
fig.subplots_adjust(left=0.01, right=0.86, wspace=0.05, top=0.86, bottom=0.12)
fig.savefig(os.path.join(FIG, "fig4_brainmaps.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig4_brainmaps.png"), dpi=250, bbox_inches="tight")
print("saved figures/fig4_brainmaps.pdf/.png")
