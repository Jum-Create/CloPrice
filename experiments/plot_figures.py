#!/usr/bin/env python3
"""Generate Figures 2–4 from recorded measurements and simulation results."""
from __future__ import annotations

import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = Path(os.getenv("CLOPRICE_PLOT_INPUT", ROOT / "experiments" / "results"))
FIG_DIR = (ROOT / "PAPER-EN" / "figures") if (ROOT / "PAPER-EN").is_dir() else (ROOT / "figures")

GREEN, AMBER, BLUE, MUTED = "#1D5B50", "#D97706", "#1D4ED8", "#64748B"
LEGEND_SIZE, NOTE_SIZE = 6.2, 6.0

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": LEGEND_SIZE,
        "axes.axisbelow": True,
        "axes.titlepad": 4.5,
        "grid.linewidth": 0.48,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "lines.markeredgewidth": 0.72,
    }
)


# =============================================================================
# Figure 2: Bilateral Security Plane, Positive-Cap Frontier (4 KGs), & DuckDB BGP
# =============================================================================

def plot_fig2_security_market(e10: dict) -> None:
    fig = plt.figure(figsize=(7.15, 2.42))
    gs = GridSpec(
        1,
        3,
        figure=fig,
        left=0.104,
        right=0.990,
        top=0.830,
        bottom=0.200,
        wspace=0.27,
        width_ratios=[1.24, 1.24, 0.88],
    )

    # -------------------------------------------------------------------------
    # Panel (a): Diverging Two-Threat Butterfly Bar Chart (Seller Drift vs. Buyer Split LB)
    # -------------------------------------------------------------------------
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.10)
    ax_aL = fig.add_subplot(gs_a[0, 0])
    ax_aR = fig.add_subplot(gs_a[0, 1])

    d3 = e10["suite_d_cq_widerule_security"]["d3_bilateral_security_audit"]["datasets"]
    ds_all = list(d3.keys())
    eps_sec = float(d3["Syn-Equity"]["eps_sec"])

    rows_d3 = [
        ("GQP", "GQP", "stored"),
        ("ARIA", "ARIA", "stored"),
        ("QIRANA", "QIRANA", "stored"),
        ("QIRANA-Cl [Minimal Baseline Extension]", "QIRANA-Cl*", "adapt"),
        ("ARIA-Cl [Minimal Baseline Extension]", "ARIA-Cl*", "adapt"),
        ("CDKT-XOS [Minimal Baseline Extension]", "CDKT-XOS*", "zero"),
        ("CloPrice-Legacy (Eq.5)", "Legacy", "pos"),
        ("CloPrice (SBMS-ME+OC)", "CloPrice", "hero"),
    ]
    y_pos = np.arange(len(rows_d3), dtype=np.float64)

    for ax_sub in (ax_aL, ax_aR):
        ax_sub.axhspan(4.52, 7.52, facecolor="#ECFDF5", alpha=0.55, zorder=0)
        ax_sub.axhline(2.5, color="#CBD5E1", ls=":", lw=0.75, zorder=1)
        ax_sub.axhline(4.5, color="#94A3B8", ls="--", lw=0.75, zorder=1)
        ax_sub.set_ylim(7.55, -0.95)

    ax_aR.axvspan(0.0, eps_sec, facecolor="#D1FAE5", alpha=0.50, zorder=0)
    ax_aR.axvline(eps_sec, color="#B91C1C", linestyle="--", linewidth=1.0, zorder=3)

    for idx, (m_key, lbl, kind) in enumerate(rows_d3):
        max_pid = max(
            max(float(d3[ds]["summary"][m_key]["pid_mat_pct_mean"]), float(d3[ds]["summary"][m_key]["pid_pad_pct_mean"]))
            for ds in ds_all
        )
        max_lb = max(float(d3[ds]["summary"][m_key]["max_leak_max"]) for ds in ds_all)

        # Left side: Seller Storage Drift (%)
        if max_pid > 1e-6:
            ax_aL.barh(idx, max_pid, height=0.58, facecolor="#DC2626", edgecolor="white", lw=0.4, alpha=0.86, zorder=4)
            ax_aL.text(max_pid + 14.0, idx, f"{max_pid:.0f}%", ha="right", va="center", fontsize=5.55, fontweight="bold", color="#991B1B", zorder=5)
        else:
            ax_aL.text(16.0, idx, "0%", ha="right", va="center", fontsize=5.55, fontweight="bold", color="#065F46", zorder=5)

        # Right side: Buyer Split Saving LB ($)
        if max_lb > eps_sec + 1e-6:
            ax_aR.barh(idx, max_lb, height=0.58, facecolor="#DC2626", edgecolor="white", lw=0.4, alpha=0.86, zorder=4)
            ax_aR.text(max_lb + 0.40, idx, rf"\${max_lb:.2f}", ha="left", va="center", fontsize=5.55, fontweight="bold", color="#991B1B", zorder=5)
        elif kind == "adapt":
            ax_aR.barh(idx, max_lb, height=0.52, facecolor="#94A3B8", edgecolor="none", zorder=4)
            ax_aR.text(
                0.65,
                idx,
                r"\$0 found",
                ha="left",
                va="center",
                fontsize=5.35,
                color="#475569",
                bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=6,
            )
        elif kind == "zero":
            ax_aR.barh(idx, max_lb, height=0.56, facecolor="#E2E8F0", edgecolor="#35689C", hatch="///", lw=0.55, zorder=4)
            ax_aR.text(
                0.75,
                idx,
                r"\$0 (ε=0)",
                ha="left",
                va="center",
                fontsize=5.35,
                color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.06", facecolor="#ECFDF5", edgecolor="none", alpha=0.92),
                zorder=6,
            )
        elif kind == "pos":
            ax_aR.barh(idx, max_lb, height=0.58, facecolor="#D97706", edgecolor="white", lw=0.4, alpha=0.90, zorder=4)
            ax_aR.text(max_lb + 0.45, idx, rf"\${max_lb:.2f} found", ha="left", va="center", fontsize=5.55, fontweight="bold", color="#92400E", zorder=5)
        else:
            ax_aR.barh(idx, max_lb, height=0.60, facecolor="#1D5B50", edgecolor="white", lw=0.4, alpha=0.95, zorder=4)
            ax_aR.text(max_lb + 0.45, idx, rf"\${max_lb:.2f} found", ha="left", va="center", fontsize=5.55, fontweight="bold", color="#065F46", zorder=5)

    ax_aL.set_xlim(665.0, 0.0)
    ax_aL.set_xticks([0, 250, 500])
    ax_aL.set_xticklabels(["0", "250", "500"], fontsize=6.5)
    ax_aL.set_yticks(y_pos)
    ax_aL.set_yticklabels([r[1] for r in rows_d3], fontsize=6.2)
    for tick_lbl, (_, _, kind) in zip(ax_aL.get_yticklabels(), rows_d3):
        if kind == "hero":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#065F46")
    ax_aL.spines["left"].set_visible(False)
    ax_aL.spines["right"].set_visible(True)
    ax_aL.spines["right"].set_color("#0F766E")
    ax_aL.spines["right"].set_linewidth(0.85)
    ax_aL.tick_params(axis="y", length=0.0, pad=4.0)
    ax_aL.set_xlabel("← Seller drift (%)", fontsize=6.9, labelpad=2.5)
    ax_aL.grid(True, axis="x", linestyle=":", alpha=0.4)

    ax_aR.set_xlim(0.0, 24.8)
    ax_aR.set_xticks([0, 4, 10, 16])
    ax_aR.set_xticklabels(["0", "4", "10", "16"], fontsize=6.5)
    ax_aR.tick_params(axis="y", left=False, labelleft=False)
    ax_aR.spines["left"].set_color("#0F766E")
    ax_aR.spines["left"].set_linewidth(0.85)
    ax_aR.set_xlabel("Saving found ($) →", fontsize=6.9, labelpad=2.5)
    ax_aR.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax_aR.text(eps_sec + 0.35, -0.62, rf"\${eps_sec:.0f} cap", ha="left", va="center", fontsize=5.55, fontweight="bold", color="#B91C1C")

    # Centered title across both butterfly sub-axes
    pos_L, pos_R = ax_aL.get_position(), ax_aR.get_position()
    fig.text(
        0.5 * (pos_L.x0 + pos_R.x1),
        pos_L.y1 + 0.020,
        "(a) Bilateral safety audit (4 KGs)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
    )

    # -------------------------------------------------------------------------
    # Panel (b): Positive-cap MixRev and paired outcomes against Legacy
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    b2 = e10["suite_b2_baseline_ladder_m256"]["datasets"]
    kg_keys = ["UMLS", "FB15k-237", "Kinship", "Syn-Equity"]
    kg_lbls = ["UMLS", "FB15k", "Kinship", "Syn-Eq"]
    x_b = np.arange(len(kg_keys), dtype=np.float64)
    w_b = 0.19

    pos_methods = [
        ("Dual-IRLS-Cap [Minimal Baseline Extension]", "Dual-IRLS-Cap*", "#64748B"),
        ("ProxySPEX-Cap [Minimal Baseline Extension]", "ProxySPEX-Cap*", "#7A5195"),
        ("CloPrice-Legacy (Eq.5)", "Legacy", "#D97706"),
        ("CloPrice (SBMS-ME+OC)", "CloPrice (ME+OC)", "#1D5B50"),
    ]

    top_by_kg = np.zeros(len(kg_keys), dtype=np.float64)
    for idx_m, (m_key, lbl, col) in enumerate(pos_methods):
        means = np.array([float(b2[ds]["summary"][m_key]["mixed_50_revenue_mean"]) for ds in kg_keys])
        stds = np.array([float(b2[ds]["summary"][m_key]["mixed_50_revenue_std"]) for ds in kg_keys])
        top_by_kg = np.maximum(top_by_kg, means + stds)
        ax_b.bar(
            x_b + (idx_m - 1.5) * w_b,
            means,
            yerr=stds,
            capsize=1.05,
            width=w_b,
            facecolor=col,
            edgecolor="white",
            linewidth=0.4,
            alpha=0.93,
            error_kw=dict(elinewidth=0.50, ecolor="#475569", capthick=0.50, alpha=0.82),
            label=lbl,
            zorder=4,
        )

    for idx_k, ds in enumerate(kg_keys):
        runs = sorted(b2[ds]["per_seed"], key=lambda r: r["seed"])
        deltas = np.array([
            float(r["methods"]["CloPrice (SBMS-ME+OC)"]["mixed_50_revenue"])
            - float(r["methods"]["CloPrice-Legacy (Eq.5)"]["mixed_50_revenue"])
            for r in runs
        ])
        wins = int(np.sum(deltas > 1e-6))
        losses = int(np.sum(deltas < -1e-6))
        gain = float(deltas.mean())
        sgn = "+" if gain >= 0 else "−"
        col_t = "#065F46" if gain >= 0 else "#92400E"
        ax_b.text(
            x_b[idx_k],
            top_by_kg[idx_k] + 0.10,
            rf"{sgn}\${abs(gain):.2f}" + f"\n{wins}W/{losses}L",
            ha="center",
            va="bottom",
            fontsize=5.45,
            fontweight="bold",
            color=col_t,
            linespacing=1.08,
            bbox=dict(fc="white", ec="none", pad=0.04),
            zorder=6,
        )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(kg_lbls, fontsize=6.9)
    ax_b.set_ylim(0.0, 7.00)
    ax_b.set_yticks([0, 1, 2, 3, 4, 5])
    ax_b.set_ylabel("Simulated MixRev ($)", fontsize=7.6)
    ax_b.set_title(r"(b) MixRev ($m_0{=}256$)")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_b.legend(
        loc="upper right",
        ncol=2,
        fontsize=5.85,
        frameon=True,
        framealpha=0.95,
        handlelength=0.95,
        columnspacing=0.65,
        handletextpad=0.28,
        labelspacing=0.16,
        borderpad=0.20,
    )

    # -------------------------------------------------------------------------
    # Panel (c): Direct DuckDB SPARQL BGP (Zero-Cap Hatched vs. Positive-Cap Solid)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    d1 = e10["suite_d_cq_widerule_security"]["d1_duckdb_sparql_cq"]
    cq_ds = ["UMLS", "Kinship", "FB15k-237"]
    cq_lbls = ["UMLS", "Kinship", "FB15k"]
    x_c = np.arange(len(cq_ds), dtype=np.float64)
    w_c = 0.25

    m_order_cq = [
        ("CDKT-XOS [Minimal Baseline Extension]", "CDKT-XOS* (ε=0)", "#E2E8F0", "#35689C", "///"),
        ("CloPrice-Legacy (Eq.5)", "Legacy (pos. ε)", "#D97706", "white", None),
        ("CloPrice (SBMS-ME)", "ME (pos. ε)", "#1D5B50", "white", None),
    ]
    bars_by_m = {}
    for idx_m, (mk, lbl, fc, ec, ht) in enumerate(m_order_cq):
        means = [float(d1[ds]["direct_bgp"][mk]["cq_mixed_50_revenue_mean"]) for ds in cq_ds]
        stds = [float(d1[ds]["direct_bgp"][mk]["cq_mixed_50_revenue_std"]) for ds in cq_ds]
        b = ax_c.bar(
            x_c + (idx_m - 1) * w_c,
            means,
            yerr=stds,
            capsize=1.35,
            width=w_c,
            facecolor=fc,
            edgecolor=ec,
            hatch=ht,
            alpha=0.93,
            linewidth=0.55,
            error_kw=dict(elinewidth=0.52, ecolor="#475569", capthick=0.52, alpha=0.82),
            label=lbl,
            zorder=4,
        )
        bars_by_m[mk] = (means, stds, b)

    me_means, me_stds, me_bars = bars_by_m["CloPrice (SBMS-ME)"]
    lg_means, _, _ = bars_by_m["CloPrice-Legacy (Eq.5)"]
    for rect, mv, ms, lv in zip(me_bars, me_means, me_stds, lg_means):
        diff = mv - lv
        ax_c.text(
            rect.get_x() + rect.get_width() / 2.0,
            mv + ms + 0.18,
            f"+${diff:.2f}",
            ha="center",
            va="bottom",
            fontsize=NOTE_SIZE,
            fontweight="bold",
            color="#065F46",
        )

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cq_lbls)
    ax_c.set_ylim(0.0, 10.35)
    ax_c.set_ylabel("Simulated MixRev ($)")
    ax_c.set_title("(c) Direct DuckDB BGPs")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_c.legend(loc="upper right", fontsize=5.85, frameon=True, framealpha=0.94, handlelength=1.05, labelspacing=0.16, borderpad=0.18)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig2_security_market.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG_DIR / "fig2_security_market.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# =============================================================================
# Figure 3: Numerical gaps, growing-index ablation and matched additions
# =============================================================================

def curve(ax,x,y,label,index):
    colors = [MUTED,AMBER,GREEN,BLUE]
    marker = ["^","s","o","D"][index]
    ax.plot(x,y,color=colors[index],label=label,marker=marker,
            ls=[":","--","-","-."][index],lw=1.15, ms=3.1, mfc="white" if index!=2 else GREEN)


def plot_fig3_bridge_certification(e10: dict) -> None:
    fig = plt.figure(figsize=(7.15, 2.22))
    gs = GridSpec(1, 3, figure=fig, left=0.066, right=0.988, top=0.805, bottom=0.215, wspace=0.33)

    # -------------------------------------------------------------------------
    # Panel (a): Numerical training gaps on three graphs, with all four checked below
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    b1 = e10["suite_b1_cut_budget_certificate"]["datasets"]
    m_vals = np.array([16, 32, 64, 128, 256], dtype=np.float64)
    m_keys = [f"m={int(m)}" for m in m_vals]

    def _b1_series(ds: str, method: str) -> np.ndarray:
        return np.array([float(b1[ds][mk]["insample_unreg"][method]["rel_regret_pct_mean"]) for mk in m_keys])

    ax_a.plot(m_vals, _b1_series("UMLS", "CloPrice-Legacy (Eq.5)"), "--s", color="#D97706", lw=0.95, ms=2.35, mfc="white", mew=0.72, label="UMLS Legacy")
    ax_a.plot(m_vals, _b1_series("UMLS", "CloPrice (SBMS-ME+OC)"), "-o", color="#1D5B50", lw=1.25, ms=2.55, mew=0.5, label="UMLS ME+OC")
    ax_a.plot(m_vals, _b1_series("Syn-Equity", "CloPrice-Legacy (Eq.5)"), ":^", color="#B56357", lw=0.90, ms=2.3, mfc="white", mew=0.70, label="Syn-Eq Legacy")
    ax_a.plot(m_vals, _b1_series("Syn-Equity", "CloPrice (SBMS-ME+OC)"), "-^", color="#0284C7", lw=1.05, ms=2.35, mew=0.5, label="Syn-Eq ME+OC")
    ax_a.plot(m_vals, _b1_series("FB15k-237", "CloPrice-Legacy (Eq.5)"), "--D", color="#7A5195", lw=0.90, ms=2.15, mfc="white", mew=0.70, label="FB15k Legacy")
    ax_a.plot(m_vals, _b1_series("FB15k-237", "CloPrice (SBMS-ME+OC)"), "-D", color="#0F766E", lw=1.05, ms=2.25, mfc="white", mew=0.72, label="FB15k ME+OC")

    audited = [row for ds in b1.values() for data in ds.values() for row in data["per_seed"]]
    assert len(audited) == 200 and all(row["certified_exact"] for row in audited)
    ax_a.set_xscale("log", base=2)
    ax_a.set_xlim(14, 321)
    ax_a.set_xticks([16, 32, 64, 128, 256])
    ax_a.set_xticklabels(["16", "32", "64", "128", "256"])
    ax_a.set_ylim(-0.38, 12.2)
    ax_a.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax_a.set_xlabel(r"Initial cuts $m_0$")
    ax_a.set_ylabel(r"Training gap (%)")
    ax_a.set_title("(a) Standard graphs", y=1.08)
    ax_a.grid(True, linestyle=":", alpha=0.45)
    handles, labels = ax_a.get_legend_handles_labels()
    order = [0, 2, 4, 1, 3, 5]
    ax_a.legend(
        [handles[i] for i in order], [labels[i] for i in order], loc="upper right",
        ncol=2,
        fontsize=5.6,
        frameon=True,
        framealpha=0.95,
        handlelength=1.05,
        columnspacing=0.5,
        handletextpad=0.25,
        labelspacing=0.13,
        borderpad=0.18,
    )

    # -------------------------------------------------------------------------
    # Panel (b): growing index. Only the four recorded budgets are available.
    ax_b = fig.add_subplot(gs[0, 1])
    c = e10["suite_c_multihop_ordercut_ablation"]["multihop_3hop_kg"]
    xs = [16, 32, 64, 128, 256]
    assert set(c) == {f"m={m}" for m in xs[:-1]}

    def means(block,method):
        rows = block["per_seed"]
        assert len(rows)==10
        avg = np.mean([100.*max(0.,1.-r["insample"][method]["J_T"]/r["ub_lat"]) for r in rows])
        assert abs(avg-block["insample_unreg"][method]["rel_regret_pct_mean"]) < 1.e-8
        return avg
    from matplotlib.colors import LinearSegmentedColormap
    bud = xs[:-1]
    methods = ["RandomCut (ConeCut only)", "ConeCut + SepCut", "ConeCut + SepCut + OrderCut"]
    mat = np.array([[means(c[f"m={m}"], method) for m in bud] for method in methods])
    ax = ax_b
    pos = ax.get_position()
    ax.set_position([pos.x0 + .035, pos.y0, pos.width - .035, pos.height])
    ax.imshow(mat,cmap=LinearSegmentedColormap.from_list('gap',['#eef6f2','#99cbb9','#3c8975','#11483c']),vmin=0,vmax=35,aspect='auto',interpolation='nearest')
    for (i,j),v in np.ndenumerate(mat):
     ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=7.3,color='white' if v>21 else '#0d2821')
    for x in [.5,1.5,2.5]:ax.axvline(x,color='white',lw=1)
    for y in [.5,1.5]:ax.axhline(y,color='white',lw=1)
    ax.set_xticks(range(4),bud)
    ax.set_yticks(range(3),['ConeCut','+ SepCut','+ OrderCut'],fontsize=6.7)
    ax.tick_params(length=0,pad=3)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_title('(b) 3-Hop, growing index',y=1.08)
    ax.text(.5,1.018,'Mean training gap (%)',transform=ax.transAxes,ha='center',va='bottom',fontsize=6.8)
    ax.set_xlabel(r'Initial cuts $m_0$')

    # Panel (c): compare equal numbers of random and targeted additions.
    ax_c = fig.add_subplot(gs[0, 2])
    rows = json.loads((RES_DIR / "exp5_matched_controls.json").read_text(encoding="utf-8"))["runs"]
    budgets = [16, 32, 64, 128, 256]
    sep_err, rnd_err, oc_err = [], [], []
    tot_pos = 0
    for m in budgets:
        group = sorted((r for r in rows if r["dataset"] == "3-Hop" and r["m"] == m), key=lambda v: v["seed"])
        assert len(group) == len({r["seed"] for r in group}) == 10
        assert all(r["targeted"][k] == r["random"][k] for r in group for k in ("cuts", "distinct"))
        sep_err.append(np.mean([100.0 * float(r["sep_order"]["spurious_order_rate"]) for r in group]))
        rnd_err.append(np.mean([100.0 * float(r["random"]["order"]["spurious_order_rate"]) for r in group]))
        oc_err.append(np.mean([100.0 * float(r["targeted"]["order"]["spurious_order_rate"]) for r in group]))
        deltas = [float(r["targeted"]["fits"]["ME"]["menu_revenue"]) - float(r["random"]["fits"]["ME"]["menu_revenue"]) for r in group]
        tot_pos += sum(1 for d in deltas if d > 1e-6)

    ax_c.plot(m_vals, sep_err, ":D", color="#B91C1C", lw=0.95, ms=3.0, mew=0.5, label="SepCut")
    ax_c.plot(m_vals, rnd_err, "--s", color="#D97706", lw=1.00, ms=3.0, mfc="white", mew=0.72, label="+ random")
    ax_c.plot(m_vals, oc_err, "-o", color="#1D5B50", lw=1.25, ms=3.0, mew=0.5, label="+ OrderCut")

    assert max(oc_err) < 1e-10 and tot_pos == 50
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks([16, 32, 64, 128, 256])
    ax_c.set_xticklabels(["16", "32", "64", "128", "256"])
    ax_c.set_ylim(-0.04, 0.92)
    ax_c.set_xlabel(r"Initial cuts $m_0$")
    ax_c.set_ylabel("False inclusions (%)")
    ax_c.set_title("(c) 3-Hop, equal additions", y=1.08)
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="upper right", fontsize=LEGEND_SIZE, frameon=True, framealpha=0.94, handlelength=1.2, labelspacing=0.16, borderpad=0.18)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig3_bridge_certification.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG_DIR / "fig3_bridge_certification.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# =============================================================================
# Figure 4: System measurements
# =============================================================================

def plot_fig4_systems_updates(e11: dict) -> None:
    fig = plt.figure(figsize=(7.15, 2.08))
    # Equal widths with room for the two facing latency and throughput axes.
    gs = GridSpec(1, 5, figure=fig, left=.056, right=.994, top=.765, bottom=.295,
                  wspace=0., width_ratios=[1., .49, 1., .235, 1.])

    # -------------------------------------------------------------------------
    # Panel (a): Native C99 latency (one thread) and 16-process throughput
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    p1 = e11["part1_c99_latency_qps_memory_1m"]
    ds_specs = [
        ("Syn-Equity", "Syn-Eq\n(145)"),
        ("UMLS", "UMLS\n(6k)"),
        ("FB15k-237", "FB15k\n(306k)"),
        ("SF-1M", "SF-1M\n(1.05M)"),
        ("PrimeKG-Det-1M", "Prime\n(1.10M)"),
    ]
    x_a = np.arange(len(ds_specs), dtype=np.float64)
    w_a = 0.34

    sb_p50 = [float(p1[k]["cloprice_sbms_me"]["w1_general_catalog_list"]["p50_us"]) for k, _ in ds_specs]
    sb_p99 = [float(p1[k]["cloprice_sbms_me"]["w1_general_catalog_list"]["p99_us"]) for k, _ in ds_specs]
    lg_p50 = [float(p1[k]["cloprice_legacy_eq5"]["w1_general_catalog_list"]["p50_us"]) for k, _ in ds_specs]
    for g, _ in ds_specs:
        r = p1[g]["cloprice_sbms_me"]["multiprocess_qps"]["16"]
        assert r["num_processes"] == 16 and r["mismatches"] == 0
        assert np.isclose(r["aggregate_qps"], r["total_requests"]/r["wall_sec"],rtol=1e-10)
    sb_16p = [float(p1[k]["cloprice_sbms_me"]["multiprocess_qps"]["16"]["aggregate_qps"]) / 1e6 for k, _ in ds_specs]

    ax_a.bar(x_a - w_a / 2, lg_p50, width=w_a, color="#94A3B8", alpha=0.85, edgecolor="white", lw=0.4, label="Legacy p50", zorder=3)
    ax_a.bar(x_a + w_a / 2, sb_p50, width=w_a, color="#1D5B50", alpha=0.92, edgecolor="white", lw=0.4, label="ME p50", zorder=3)
    # P99 whisker & diamond on SBMS-ME
    for xi, lo, hi in zip(x_a + w_a / 2, sb_p50, sb_p99):
        ax_a.plot([xi, xi], [lo, hi], color="#0F172A", lw=0.65, zorder=4)
    ax_a.plot(x_a + w_a / 2, sb_p99, linestyle="none", marker="D", color="#0F172A", ms=3.2, mew=0.4, label="ME p99", zorder=5)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_linewidth(0.65)
    ax_a2.plot(x_a, sb_16p, "-o", color="#1D4ED8", lw=1.05, ms=3.2, mec="white", mew=0.45, label="ME throughput", zorder=6)
    ax_a2.set_ylabel("16 processes (M requests/s)", color="#1D4ED8", fontsize=6.9, labelpad=2.5)
    ax_a2.tick_params(axis="y", colors=BLUE, labelsize=6.9)
    ax_a2.set_ylim(0.0, 4.35)

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl in ds_specs], fontsize=6.55)
    ax_a.set_ylim(0.0, 9.2)
    ax_a.tick_params(axis="both",pad=1.6)
    ax_a2.tick_params(axis="y",pad=1.6)
    ax_a.set_ylabel(r"1-thread latency ($\mu$s)")
    ax_a.set_title("(a) Online bundle pricing", y=1.22, pad=0)
    ax_a.grid(True, axis="y", linewidth=.5, color="#CBD5E1")

    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend([h1[1], h1[2], h1[0], h2[0]], [l1[1], l1[2], l1[0], l2[0]],
                loc="lower center", bbox_to_anchor=(.50, 1.007), ncol=2, fontsize=6.1,
                frameon=False, borderaxespad=0, borderpad=0, handletextpad=.38,
                handlelength=1.25, columnspacing=.85, labelspacing=.15)

    # -------------------------------------------------------------------------
    # Panels (b) and (c) pair the two measurements on each catalog.
    b, c = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 4])
    def panel(ax,title,labels,unit):
        x = np.arange(len(labels))
        ax.set_title(title,fontsize=8.0,y=1.22,pad=0)
        ax.set_xticks(x,labels,fontsize=6.9)
        ax.set_xlim(-.5,len(x)-.5)
        ax.tick_params(axis="both",pad=1.6)
        ax.set_ylabel(unit,fontsize=7.6,labelpad=2.0)
        ax.grid(axis="y", linewidth=.5, color="#CBD5E1")
        handles,names = ax.get_legend_handles_labels()
        ax.legend(handles, names,
                  loc="lower center",ncol=2,bbox_to_anchor=(.5,1.04),frameon=False,
                  borderaxespad=0,borderpad=0,fontsize=LEGEND_SIZE,handlelength=1.02,
                  handletextpad=.27,columnspacing=.73)

    query = e11["part2_duckdb_cq_e2e_breakdown"]
    rows = [query[g]["warm_30_2hop"] for g in ["UMLS","Kinship","FB15k-237"]]
    total = np.array([r["e2e_total_sbms"]["p50_ms"] for r in rows])
    score = np.array([r["c99_sbms_price_from_hit_words_only"]["p50_ms"] for r in rows])
    percent = 100*score/total
    assert np.allclose(percent,[r["sbms_c99_kernel_share_of_e2e_p50_pct"] for r in rows])
    x = np.arange(len(rows))
    b.set_yscale("log")
    b.set_ylim(.0045,25.)
    b.set_yticks([.01,.1,1,10],["10 µs","100 µs","1 ms","10 ms"])
    b.minorticks_off()
    b.vlines(x,score,total,color="#A3B7C6",lw=1.25)
    b.plot(x,score,"o",ms=3.8,color=GREEN,label="C99 scoring")
    b.plot(x,total,"s",ms=3.8,color="#B45309",label="End to end")
    for i,(k,t) in enumerate(zip(score,total)):
        b.annotate(f"{k*1000:.2f} µs",(i,k),xytext=(0,-3.0),textcoords="offset points",
                   va="top",ha="center",fontsize=6.5,color=GREEN,bbox=dict(fc="white",ec="none",pad=.04))
        b.annotate(f"{t:.2f} ms",(i,t),xytext=(0,3.2),textcoords="offset points",
                   va="bottom",ha="center",fontsize=6.5,color="#92400E",bbox=dict(fc="white",ec="none",pad=.04))
    panel(b,"(b) DuckDB two-hop queries",["UMLS","Kinship","FB15k"],
          "Median latency")

    # The update and rebuild estimates both add the measured incremental refit time.
    updates = e11["part3_dynamic_dred_ordercut_sbms"]
    initial,refitted = [],[]
    for g in ["UMLS","Kinship","FB15k-237","PrimeKG-Det-1M"]:
        r = updates[g]["delete_5"]
        assert r["bit_identical_to_full_rebuild"]
        inc = r["stage1_inc_ms_mean"]
        rebuild = r["stage1_full_lc_ms_mean"]
        fit = r["stage2_ordercut_sbms_recal_ms_mean"]
        initial.append(rebuild/inc)
        refitted.append((rebuild+fit)/(inc+fit))
        assert abs(initial[-1]-r["stage1_speedup_x"]) < 1e-9
        assert abs(refitted[-1]-r["e2e_speedup_x"]) < 1e-9
    x = np.arange(len(initial))
    c.set_ylim(.49,3.55)
    c.set_yticks([1,2,3],["1×","2×","3×"])
    c.axhline(1,color=MUTED,lw=.6,ls="--")
    c.vlines(x,refitted,initial,color="#A3B7C6",lw=1.25)
    c.plot(x,initial,"o",ms=3.8,color=GREEN,label="Initial index")
    c.plot(x,refitted,"s",ms=3.8,mfc="white",mec=BLUE,label="With refit (est.)")
    for i,(m,e) in enumerate(zip(initial,refitted)):
        c.annotate(f"{m:.2f}×",(i,m),xytext=(0,3.2),textcoords="offset points",
                   va="bottom",ha="center",fontsize=6.5,color=GREEN,bbox=dict(fc="white",ec="none",pad=.05))
        c.annotate(f"{e:.2f}×",(i,e),xytext=(0,-3.0),textcoords="offset points",
                   va="top",ha="center",fontsize=6.5,color=BLUE,bbox=dict(fc="white",ec="none",pad=.05))
    panel(c,"(c) DRed after five deletions",["UMLS","Kinship","FB15k","Prime"],
          "Speedup")
    fig.savefig(FIG_DIR / "fig4_systems_updates.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / "fig4_systems_updates.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    e10 = json.loads((RES_DIR / "exp10_qcsp_bridge_audit.json").read_text(encoding="utf-8"))
    e11 = json.loads((RES_DIR / "exp11_systems_1m_c99.json").read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig2_security_market(e10)
    plot_fig3_bridge_certification(e10)
    plot_fig4_systems_updates(e11)
    print(f"Generated publication figures 2-4 cleanly in {FIG_DIR}")


if __name__ == "__main__":
    main()
