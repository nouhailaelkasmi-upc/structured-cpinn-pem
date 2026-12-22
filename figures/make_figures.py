"""Result figures of the article, drawn from the evaluation results (no MATLAB needed).

    python figures/make_figures.py            (from the repository root)

Inputs : figures/rollouts.mat (written by figures/export_rollouts.m)
         results/summary_all.csv, results/summary_size_study.csv (experiments/run_evaluation.m)
         results/identification_summary.csv (experiments/run_identification.m)
Output : figures/output/*.pdf and *.png
"""
import os
import numpy as np, pandas as pd, scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FD = os.path.join(ROOT, "figures"); RD = os.path.join(ROOT, "results")
OUT = os.path.join(FD, "output"); os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100",
         magenta="#e87ba4", green="#008300", ink="#222222", grey="#8a8a8a", light="#d9d9d9")
SER = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"]]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "lines.linewidth": 1.1, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
W1, W2 = 3.54, 7.48           # single / double column width [in]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def plabel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


M = sio.loadmat(os.path.join(FD, "rollouts.mat"), squeeze_me=True, struct_as_record=False)
R = pd.read_csv(os.path.join(RD, "summary_all.csv"))
A = pd.read_csv(os.path.join(RD, "summary_size_study.csv"))


def rm(model, sc):
    r = R[(R.Model == model) & (R.Scenario == sc)]
    return 1e3 * float(r.RMSE_Ucell_mean.iloc[0]), 1e3 * float(r.RMSE_Ucell_std.iloc[0])


def rollout_fig(key, name, show_windows=True, tlim=None, leg="best"):
    d = M[key]
    fig, ax = plt.subplots(4, 1, figsize=(W1, 4.2), sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 1, 1.6, 1.1]))
    ax[0].plot(d.t, d.I, color=C["ink"]); ax[0].set_ylabel("$I$ [A]")
    ax[1].plot(d.t, d.T - 273.15, color=C["ink"]); ax[1].set_ylabel(r"$T$ [$^\circ$C]")
    ax[2].plot(d.t, d.Utrue, color=C["ink"], lw=1.6, label="reference (exact EEC)")
    ax[2].plot(d.t, d.Upred, color=C["orange"], lw=1.0, ls="--", label="CPINN rollout")
    ax[2].set_ylabel(r"$U_\mathrm{cell}$ [V]"); ax[2].legend(loc=leg)
    ax[3].plot(d.t, 1e3 * (d.Upred - d.Utrue), color=C["blue"], lw=0.8 if show_windows else 0.3)
    ax[3].axhline(0, color=C["grey"], lw=0.5); ax[3].set_ylabel("error [mV]")
    ax[3].set_xlabel("$t$ [s]")
    if show_windows:
        nb = int(round(d.t[-1] / d.Tw))
        for a in ax:
            for k in range(1, nb + 1):
                a.axvline(k * d.Tw, color=C["light"], lw=0.5, zorder=0)
    ax[3].set_xlim(0, d.t[-1] if tlim is None else tlim)
    for a, l in zip(ax, "abcd"):
        plabel(a, l)
    fig.align_ylabels(ax)
    save(fig, name)


rollout_fig("S3_main", "fig_rollout_quasicont", show_windows=False, leg="lower right")


def rollout_pair_fig(keys, titles, name):
    """Standard (left) and out-of-distribution (right) rollouts side by side, shared row scales."""
    fig, ax = plt.subplots(4, 2, figsize=(W2, 4.2), sharex="col", sharey="row",
                           gridspec_kw=dict(height_ratios=[1, 1, 1.6, 1.1]))
    for j, (key, ttl) in enumerate(zip(keys, titles)):
        d = M[key]
        a = ax[:, j]
        a[0].plot(d.t, d.I, color=C["ink"]); a[0].set_title(ttl)
        a[1].plot(d.t, d.T - 273.15, color=C["ink"])
        a[2].plot(d.t, d.Utrue, color=C["ink"], lw=1.6, label="reference (exact EEC)")
        a[2].plot(d.t, d.Upred, color=C["orange"], lw=1.0, ls="--", label="CPINN rollout")
        a[3].plot(d.t, 1e3 * (d.Upred - d.Utrue), color=C["blue"], lw=0.8)
        a[3].axhline(0, color=C["grey"], lw=0.5); a[3].set_xlabel("$t$ [s]")
        nb = int(round(d.t[-1] / d.Tw))
        for x in a:
            for k in range(1, nb + 1):
                x.axvline(k * d.Tw, color=C["light"], lw=0.5, zorder=0)
        a[3].set_xlim(0, d.t[-1])
        for x, l in zip(a, "abcd" if j == 0 else "efgh"):
            plabel(x, l)
    ax[0, 0].set_ylabel("$I$ [A]"); ax[1, 0].set_ylabel(r"$T$ [$^\circ$C]")
    ax[2, 0].set_ylabel(r"$U_\mathrm{cell}$ [V]"); ax[3, 0].set_ylabel("error [mV]")
    ax[2, 0].legend(loc="best")
    fig.align_ylabels(ax[:, 0])
    save(fig, name)


rollout_pair_fig(("S1_main", "S4_main"), ("Standard (S1)", "Out of distribution (S4)"),
                 "fig_rollout_inrange_ood")

# --- direct prediction beyond Ttrain
fig, ax = plt.subplots(1, 2, figsize=(W2, 1.9))
for k, (key, lab) in enumerate([("S5_a1", r"$\alpha=1$"), ("S5_a5", r"$\alpha=5$"), ("S5_a10", r"$\alpha=10$")]):
    d = M[key]; x = d.t / d.Ttrain
    ax[1].plot(x, 1e3 * (d.Upred - d.Utrue), color=SER[k], label=lab + r" ($3\times128$)")
dm = M["S5_main"]
ax[0].plot(dm.t / dm.Ttrain, dm.Utrue, color=C["ink"], lw=1.6, label="reference")
ax[0].plot(dm.t / dm.Ttrain, dm.Upred, color=C["orange"], ls="--", label=r"CPINN $3\times64$, $\alpha=5$")
for a in ax:
    a.axvspan(1, 2, color="#f3f3f3", zorder=0); a.set_xlim(0, 2)
    a.set_xlabel(r"$t/T_\mathrm{train}$ [-]")
ax[0].set_ylabel(r"$U_\mathrm{cell}$ [V]"); ax[0].legend(loc="lower right")
ax[1].set_ylabel("error [mV]"); ax[1].legend(loc="lower left", ncol=1, fontsize=6.5)
ax[1].text(1.03, 0.35, "outside training\ninterval", transform=ax[1].get_xaxis_transform(),
           ha="left", va="top", color=C["grey"], fontsize=7)
plabel(ax[0], "a"); plabel(ax[1], "b")
save(fig, "fig_direct")

# --- alpha sweep: error traces over the first two input segments of one benchmark rollout
alphas = [1, 5, 10]
fig, ax = plt.subplots(figsize=(W2, 1.9))
cb = {a: M[f"CB_a{a}"] for a in alphas}
for k, a in enumerate(alphas):
    d = cb[a]; m = d.t < 12.2
    ax.plot(d.t[m], 1e3 * (d.Upred[m] - d.Utrue[m]), color=SER[[0, 2, 3][k]], lw=0.8,
            label=f"$\\alpha={a}$ ($T_w$={d.Tw:.2f} s)")
for s_ in range(1, 3):
    ax.axvline(s_ * cb[1].Dseg, color=C["grey"], lw=0.6, ls=":")
ax.set_xlabel("$t$ [s]"); ax.set_ylabel("error [mV]"); ax.set_ylim(-1.2, 2.0)
ax.set_xlim(0, 12.2)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7)
save(fig, "fig_alpha")

# --- ablation: structured vs single network
scs = ["S1", "S2", "S3", "S4"]
scl = ["standard\n(S1)", "many short\nwindows (S2)", "quasi-cont.\n(S3)", "OOD\n(S4)"]
fig = plt.figure(figsize=(W2, 2.1))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1])
grp = [("a5_3x128_seed42", "structured, 2$\\times$(3$\\times$128)", C["blue"]),
       ("a5_single_3x128", "single, 3$\\times$128", C["orange"]),
       ("a5_single_3x183", "single, 3$\\times$183 (equal params)", C["yellow"])]
x = np.arange(len(scs)); w = 0.26
for i, (m, lab, col) in enumerate(grp):
    v = [rm(m, s)[0] for s in scs]
    ax0.bar(x + (i - 1) * w, v, w * 0.92, color=col, label=lab)
ax0.set_yscale("log"); ax0.set_yticks([0.2, 0.5, 1, 2, 5]); ax0.set_ylim(0.15, 10)
ax0.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax0.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax0.set_xticks(x); ax0.set_xticklabels(scl)
ax0.set_ylabel("RMSE $U_\\mathrm{cell}$ [mV]"); ax0.legend(loc="upper left"); ax0.grid(axis="x", visible=False)
for key, lab, col in [("S1_a5", "structured", C["blue"]), ("S1_single", "single 3$\\times$128", C["orange"])]:
    d = M[key]; m = d.t <= 4 * d.Tw
    ax1.plot(d.t[m], 1e3 * (d.Upred[m] - d.Utrue[m]), color=col, lw=0.8, label=lab)
for k in range(1, 4):
    ax1.axvline(k * M["S1_a5"].Tw, color=C["light"], lw=0.6, zorder=0)
ax1.set_xlabel("$t$ [s]"); ax1.set_ylabel("error [mV]"); ax1.legend(loc="lower right")
plabel(ax0, "a"); plabel(ax1, "b")
fig.tight_layout(w_pad=1.5)
save(fig, "fig_ablation")

# --- network size and seed
A["Model"] = A["Model"].astype(str)
G = A.groupby(["Layers", "Width"])
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.15), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
depths, widths = [2, 3, 4], [32, 64, 128]
for p, (col, ttl) in enumerate([("S1_inrange_mV", "S1 RMSE [mV]"), ("S4_OOD_mV", "S4 RMSE [mV]")]):
    Z = np.full((3, 3), np.nan); N = np.zeros((3, 3), int)
    for i, dd in enumerate(depths):
        for j, ww in enumerate(widths):
            if (dd, ww) in G.groups:
                g = G.get_group((dd, ww)); Z[i, j] = g[col].mean(); N[i, j] = len(g)
    im = ax[p].imshow(np.ma.masked_invalid(Z), cmap="Blues", origin="lower", aspect="auto",
                      vmin=0, vmax=np.nanmax(Z) * 1.25)
    for i in range(3):
        for j in range(3):
            if np.isnan(Z[i, j]):
                continue
            else:
                ax[p].text(j, i, f"{Z[i, j]:.2f}\n(n={N[i, j]})", ha="center", va="center", fontsize=7,
                           color="white" if Z[i, j] > 0.7 * np.nanmax(Z) * 1.25 else C["ink"])
    ax[p].set_xticks(range(3)); ax[p].set_xticklabels(widths); ax[p].set_yticks(range(3)); ax[p].set_yticklabels(depths)
    ax[p].set_xlabel("neurons per layer"); ax[p].set_ylabel("hidden layers"); ax[p].set_title(ttl); ax[p].grid(False)
for j, ww in enumerate(widths):
    g = A[(A.Layers == 3) & (A.Width == ww)]
    xx = j + np.linspace(-0.12, 0.12, len(g)) if len(g) > 1 else [j]
    ax[2].plot(xx, g.S1_inrange_mV, "o", color=C["blue"], ms=4, label="individual seeds" if j == 0 else None)
    ax[2].plot([j - .25, j + .25], [g.S1_inrange_mV.mean()] * 2, color=C["ink"], lw=1.5, label="mean" if j == 0 else None)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(widths); ax[2].set_xlabel("neurons per layer (3 layers)")
ax[2].set_ylabel("S1 RMSE [mV]"); ax[2].set_ylim(0, None); ax[2].legend(loc="lower left")
ax[2].set_title("seed spread")
for a, l in zip(ax, "abc"):
    plabel(a, l)
fig.tight_layout(w_pad=1.2)
save(fig, "fig_architecture")

# --- parameter identification
V = pd.read_csv(os.path.join(RD, "identification_summary.csv"))
names = ["R1", "C1", "R2", "C2", "Rohm_ref", "beta", "Urev_T0", "gamma"]
tex = ["$R_1$", "$C_1$", "$R_2$", "$C_2$", "$R_{\\Omega,\\mathrm{ref}}$", "$\\beta$", "$U_\\mathrm{rev}(T_0)$", "$\\gamma$"]
rows = [("least_squares_noise5mV", "least squares, 5 mV", C["grey"]),
        ("inverse_full8_noise0mV", "inverse CPINN, 0 mV", C["blue"]),
        ("inverse_full8_noise1mV", "inverse CPINN, 1 mV", C["yellow"]),
        ("inverse_full8_noise5mV", "inverse CPINN, 5 mV", C["orange"]),
        ("inverse_full8_knownstates", "inverse CPINN, 0 mV, known initial states", C["aqua"])]
fig, ax = plt.subplots(figsize=(W2, 2.3)); x = np.arange(8); w = 0.16
for i, (case, lab, col) in enumerate(rows):
    r = V[V.Case == case].iloc[0]
    ax.bar(x + (i - 2) * w, [r[f"err_{n}_pct"] for n in names], w * 0.92, color=col, label=lab)
ax.axhline(0, color=C["ink"], lw=0.5); ax.set_xticks(x); ax.set_xticklabels(tex)
ax.set_ylabel("relative error [%]"); ax.grid(axis="x", visible=False)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
save(fig, "fig_inverse")
