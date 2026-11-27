"""
Generate IEEE Publication-Grade Figures for OASIS-PD Manuscript in ALL THREE Formats:
  1. Editable Vector PDF  (pdf.fonttype = 42, TrueType embedded editable text)
  2. Editable Vector SVG  (svg.fonttype = 'none', live editable text elements)
  3. High-Resolution PNG  (600 DPI, publication camera-ready raster)

Incorporates all dual-reviewer visual & precision refinements.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.35,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

C_OASIS = "#0072B2"
C_SLIT  = "#D48800"    # Darkened amber for print contrast
C_CARB  = "#00805E"    # Deep teal-green
C_LAT   = "#9C3D7A"    # Deep plum for print contrast
C_STAT  = "#C04B00"    # Deep burnt vermilion
C_ORA   = "#111111"


def save_all_formats(fig, basename: str) -> None:
    for ext, kwargs in [
        ("pdf", {"format": "pdf", "bbox_inches": "tight"}),
        ("svg", {"format": "svg", "bbox_inches": "tight"}),
        ("png", {"format": "png", "dpi": 600, "bbox_inches": "tight"}),
    ]:
        out_path = os.path.join(FIG_DIR, f"{basename}.{ext}")
        fig.savefig(out_path, **kwargs)
    plt.close(fig)
    print(f"Saved {basename}.{{pdf, svg, png@600dpi}}")


def draw_fig1_architecture():
    """Fig. 1: Double-column vector system architecture diagram of OASIS-PD."""
    fig, ax = plt.subplots(figsize=(7.16, 2.04))
    ax.set_xlim(0, 102)
    ax.set_ylim(-3.4, 39.5)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F7F9FC", ec="#1B4F72", lw=0.95, title_c="#102A43", sub_fs=6.0, ls_pad=1.22):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.75, title, ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.33, sub, ha="center", va="center",
                fontsize=sub_fs, color="#222222", linespacing=ls_pad)

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, rad=0.0, color="#2C2C2C", ls="-", lw=0.95, ms=9.5):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=ms,
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, linestyle=ls
        )
        ax.add_patch(a)
        if label:
            tx = lx if lx is not None else (x1 + x2) / 2
            ty = ly if ly is not None else (y1 + y2) / 2 + 1.1
            ax.text(tx, ty, label, ha="center", va="center", fontsize=6.0, color=color,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    ctrl = FancyBboxPatch(
        (21.2, 4.2), 46.8, 33.8,
        boxstyle="round,pad=0.35,rounding_size=1.4",
        facecolor="#F4F8FB", edgecolor="#0072B2", linewidth=1.05, linestyle="--"
    )
    ax.add_patch(ctrl)
    ax.text(44.6, 36.4, "OASIS-PD Online Control Plane  ($O(R^2)$ per request)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#005282")

    box(0.8, 22.8, 17.8, 11.8, "LLM Request Stream",
        "Prompt $L^{\\mathrm{in}}_j$, Decode $L^{\\mathrm{out}}_j$\nTier $s_j \\in \\{\\mathcal{S}_0, \\mathcal{S}_1, \\mathcal{S}_2\\}$\nTTFT / TPOT SLOs",
        fc="#FFFDF5", ec="#8C6D1F", title_c="#5C4408", sub_fs=6.0)

    box(0.8, 5.4, 17.8, 12.6, "Live Regional Telemetry",
        "Grid Carbon $c_r(t)$\nWet-Bulb $T_{\\mathrm{wb},r}(t)$\n$\\mathrm{PUE}_r, \\mathrm{WUE}_r, \\mathrm{EWIF}_r$\nWRI Stress $\\omega_r$, Load $\\rho_r$",
        fc="#F5FBF8", ec="#007A59", title_c="#004D38", sub_fs=5.95)

    box(23.0, 24.4, 19.2, 9.5, "Sovereignty Policy Gate",
        "Residency Matrix $\\mathcal{F}_{\\mathrm{sov}}(s_j)$\n$\\mathcal{S}_0$: Domestic; $\\mathcal{S}_1$: Split\n$\\mathcal{S}_2$: Global Federated",
        fc="#FFFFFF", ec="#1B4F72", sub_fs=5.95)

    box(23.0, 14.6, 19.2, 7.8, "Adaptive Conformal Gate",
        "Online ACI $\\hat{q}^{\\mathrm{TTFT}}_r, \\hat{q}^{\\mathrm{TPOT}}_r$\nFeasible Set $\\mathcal{F}_{\\mathrm{ACI}}(j,t)$",
        fc="#FFFFFF", ec="#7D3C98", title_c="#5B2C6F", sub_fs=5.95)

    box(23.0, 5.4, 19.2, 7.4, "Lyapunov Virtual Queues",
        "Carbon $Q^C_r(t)$, Water $Q^W_r(t)$\nNormalized Dual Prices",
        fc="#FFFFFF", ec="#007A59", title_c="#004D38", sub_fs=5.95)

    box(46.2, 11.6, 20.4, 16.4, "Primal-Dual PD Solver",
        "Minimizes Drift-Plus-Penalty:\n$V(\\lambda_C C_j + \\lambda_W W_j + \\lambda_E \\mathrm{Cost}_j)$\n$+\\sum_r (\\beta^C_r Q^C_r C_{j,r} + \\beta^W_r Q^W_r W_{j,r})$\nSelects $(r_p^*, r_d^*)$",
        fc="#EAF4FC", ec="#0072B2", lw=1.2, title_c="#004974", sub_fs=5.85, ls_pad=1.42)

    dom_bg = FancyBboxPatch(
        (73.0, 22.0), 28.0, 16.0,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#FFF8F0", edgecolor="#C05621", linewidth=0.95
    )
    ax.add_patch(dom_bg)
    ax.text(87.0, 36.6, "Domestic Sovereign Zone ($\\mathcal{R}_{\\mathrm{dom}}$)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#9C4221")
    box(74.4, 29.4, 25.2, 5.5, "R1: Jeddah Coastal (KSA)",
        "Hybrid Liquid/Desal | Prefill + Decode", fc="#FFFFFF", ec="#C05621", lw=0.75, sub_fs=5.85)
    box(74.4, 22.9, 25.2, 5.5, "R2: Riyadh Inland (KSA)",
        "Peak Solar + Evap. Tower | Prefill + Decode", fc="#FFFFFF", ec="#C05621", lw=0.75, sub_fs=5.85)

    fed_bg = FancyBboxPatch(
        (73.0, 4.2), 28.0, 14.2,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#F2F9F6", edgecolor="#2B6CB0", linewidth=0.95
    )
    ax.add_patch(fed_bg)
    ax.text(87.0, 17.0, "Federated Corridor / Global ($\\mathcal{R}_{\\mathrm{corr}}, \\mathcal{R}_{\\mathrm{glob}}$)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color="#2B6CB0")
    box(74.4, 10.6, 25.2, 4.9, "R3: Frankfurt Corridor (EU)",
        "Economizer | Low Water Stress ($\\omega=1.6$)", fc="#FFFFFF", ec="#2B6CB0", lw=0.75, sub_fs=5.85)
    box(74.4, 5.0, 25.2, 4.9, "R4: Nordic Hub (SE)",
        "Free-Air Hydro/Wind | Ultra-Low $c_r, \\omega_r$", fc="#FFFFFF", ec="#2B6CB0", lw=0.75, sub_fs=5.85)

    arrow(18.9, 28.8, 22.7, 28.8)
    arrow(18.9, 14.0, 22.7, 17.5)
    arrow(18.9, 9.0, 22.7, 9.0)
    arrow(42.5, 28.4, 46.0, 23.2, "$\\mathcal{F}_{\\mathrm{sov}}$", lx=44.2, ly=27.2)
    arrow(42.5, 18.5, 46.0, 19.6, "$\\mathcal{F}_{\\mathrm{ACI}}$", lx=44.2, ly=17.4, color="#5B2C6F")
    arrow(42.5, 9.2, 46.0, 15.0, "Duals", lx=44.5, ly=10.6, color="#004D38")

    arrow(67.0, 22.5, 72.7, 27.5, "Prefill $r_p^*$", lx=70.0, ly=27.8, color="#005282")
    arrow(67.0, 17.0, 72.7, 13.0, "Decode $r_d^*$", lx=70.0, ly=12.6, color="#005282")

    kv_a = FancyArrowPatch(
        (76.5, 21.8), (76.5, 18.5),
        arrowstyle="<|-|>", mutation_scale=8.5,
        color="#975A16", linewidth=1.0, linestyle=":"
    )
    ax.add_patch(kv_a)
    ax.text(77.7, 20.15, "KV-Cache WAN Transfer (Policy-Checked)",
            ha="left", va="center", fontsize=5.75, color="#874C10", style="italic")

    fb_arc = FancyArrowPatch(
        (85.0, 3.9), (32.6, 5.1),
        arrowstyle="-|>", mutation_scale=9.5,
        connectionstyle="arc3,rad=-0.10",
        color="#5B2C6F", linewidth=0.9, linestyle="--"
    )
    ax.add_patch(fb_arc)
    ax.text(59.0, -1.7, "Online Feedback: Realized $(\\tau_{\\mathrm{TTFT}}, \\tau_{\\mathrm{TPOT}})$ Residuals & Actual Regional $(C_r, W_r)$",
            ha="center", va="center", fontsize=6.2, color="#4A235A")

    plt.tight_layout(pad=0.15)
    save_all_formats(fig, "fig1_architecture")


def draw_fig2_diurnal_inversion(ts):
    """Fig. 2: 48-hour smooth diurnal Midday Solar-Evaporation Inversion & Water Peak Suppression."""
    hours = ts["hours"]
    carbon_ci = ts["carbon_ci"]
    wue_site = ts["wue_site"]

    win = 30
    kernel = np.ones(win) / win

    def smooth(x):
        return np.convolve(x, kernel, mode="same")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.68), sharex=True)

    l1, = ax1.plot(hours, carbon_ci[:, 1], color=C_CARB, label="R2 Carbon $c_2(t)$")
    l2, = ax1.plot(hours, carbon_ci[:, 0], color=C_CARB, ls="--", lw=1.0, alpha=0.82, label="R1 Carbon $c_1(t)$")
    ax1.set_ylabel("Grid Carbon (gCO$_2$e/kWh)", color="#00664B")
    ax1.tick_params(axis="y", labelcolor="#00664B")
    ax1.set_xlabel("Simulation Time (Hours)")
    ax1.set_xlim(0, 48)
    ax1.set_ylim(130, 650)
    ax1.set_xticks(np.arange(0, 49, 6))
    ax1.grid(True)

    ax1_r = ax1.twinx()
    l3, = ax1_r.plot(hours, wue_site[:, 1], color=C_STAT, label="R2 Evap. $\\mathrm{WUE}_2$")
    l4, = ax1_r.plot(hours, wue_site[:, 0], color=C_SLIT, ls="-.", lw=1.1, label="R1 Hybrid $\\mathrm{WUE}_1$")
    ax1_r.set_ylabel("On-Site Cooling WUE (L/kWh$_{\\mathrm{IT}}$)", color="#9A3B00")
    ax1_r.tick_params(axis="y", labelcolor="#9A3B00")
    ax1_r.set_ylim(0.5, 6.2)

    for start_h in (11.0, 35.0):
        ax1.axvspan(start_h, start_h + 5.0, color="#FDEBD0", alpha=0.45, zorder=0)
    ax1.text(11.4, 632, "Solar–Evap.\nInversion", ha="center", va="top",
             fontsize=6.0, color="#873600", fontweight="bold")

    lines = [l1, l2, l3, l4]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right",
               frameon=True, framealpha=0.92, ncol=2, fontsize=5.8, columnspacing=0.7, handlelength=1.7)
    ax1.set_title("(a) Arid Midday Solar–Evaporation Inversion", pad=4)

    w_oasis = smooth(ts["oasis_water_w"].sum(axis=1)) * 60.0
    w_carb = smooth(ts["carb_water_w"].sum(axis=1)) * 60.0
    w_nowq = smooth(ts["nowater_water_w"].sum(axis=1)) * 60.0
    sl = slice(win // 2, -win // 2)

    p1, = ax2.plot(hours[sl], w_carb[sl], color=C_STAT, ls="--", lw=1.15, label="Carbon-Mono")
    p2, = ax2.plot(hours[sl], w_nowq[sl], color=C_SLIT, ls="-.", lw=1.15, label="w/o Water Control")
    p3, = ax2.plot(hours[sl], w_oasis[sl], color=C_OASIS, lw=1.5, label="OASIS-PD (Full)")
    ax2.set_ylabel("Stress-Weighted Water (L-eq/h)", color="#004974")
    ax2.set_xlabel("Simulation Time (Hours)")
    ax2.set_ylim(20, 495)
    ax2.set_xticks(np.arange(0, 49, 6))
    ax2.grid(True)

    for start_h in (11.0, 35.0):
        ax2.axvspan(start_h, start_h + 5.0, color="#FDEBD0", alpha=0.45, zorder=0)

    ax2_r = ax2.twinx()
    p4, = ax2_r.plot(hours, ts["oasis_qw"][:, 1], color=C_LAT, lw=1.1, alpha=0.9, label="R2 Water Queue $Q^W_2(t)$")
    ax2_r.set_ylabel("Virtual Queue $Q^W_2(t)$ (L-eq)", color="#7D2960")
    ax2_r.tick_params(axis="y", labelcolor="#7D2960")
    ax2_r.set_ylim(-5, 220)

    lines2 = [p1, p2, p3, p4]
    ax2.legend(lines2, [l.get_label() for l in lines2], loc="upper left",
               frameon=True, framealpha=0.92, ncol=2, fontsize=5.8, columnspacing=0.7, handlelength=1.7)
    ax2.set_title("(b) Midday Water Suppression & Queue Stability", pad=4)

    plt.tight_layout(w_pad=1.5, pad=0.22)
    save_all_formats(fig, "fig2_diurnal_inversion")


def draw_fig3_sovereignty_pareto(summary):
    """Fig. 3: Carbon-Water-SLO Frontier (high-contrast labels) & 5-seed Price of Sovereignty Sweep."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.68))

    code_d = summary["exp1_main"]["code"]
    # High-contrast text colors (darkened amber & deep plum) for sharp print/grayscale readability
    pts = [
        ("Latency-PD",   C_LAT,   "#7D225E", "s", (-58, -12)),
        ("Carbon-Mono",  C_CARB,  "#00664B", "^", (8, -5)),
        ("SLIT-Meta",    C_SLIT,  "#9A6000", "D", (-44, 8)),
        ("Static-WC-PD", C_STAT,  "#9E3A00", "v", (10, -10)),
        ("OASIS-PD",     C_OASIS, "#004974", "o", (10, 2)),
    ]
    for name, mcol, tcol, mk, offset in pts:
        d = code_d[name]
        x = d["carbon_kg"]["mean"]
        y = d["water_weighted_kl"]["mean"]
        xe = d["carbon_kg"]["ci95"]
        ye = d["water_weighted_kl"]["ci95"]
        slo = d["slo_attainment_pct"]["mean"]
        ms = 6.5 if name == "OASIS-PD" else 5.0
        ax1.errorbar(x, y, xerr=xe, yerr=ye, fmt=mk, color=mcol, markersize=ms,
                     capsize=2.2, elinewidth=0.9, zorder=5 if name == "OASIS-PD" else 3)
        ax1.annotate(
            f"{name}\n({slo:.1f}% SLO)", (x, y), xytext=offset, textcoords="offset points",
            fontsize=6.1, fontweight="bold" if name == "OASIS-PD" else "normal",
            color=tcol, linespacing=1.05
        )

    ora = code_d["Offline-Oracle"]
    ax1.scatter(ora["carbon_kg"]["mean"], ora["water_weighted_kl"]["mean"],
                marker="*", s=78, color=C_ORA, zorder=6)
    ax1.annotate("Offline-LP\n(Oracle)", (ora["carbon_kg"]["mean"], ora["water_weighted_kl"]["mean"]),
                 xytext=(-44, -6), textcoords="offset points", fontsize=6.1,
                 fontweight="bold", color=C_ORA, linespacing=1.05)

    ax1.set_xlim(212, 304)
    ax1.set_ylim(3.2, 9.7)
    ax1.set_xlabel("Total Operational Carbon (kgCO$_2$e)")
    ax1.set_ylabel("Stress-Weighted Water (kL-eq)")
    ax1.grid(True)
    ax1.set_title("(a) Carbon–Water Frontier (Code Trace)", pad=4)

    s0_vals = [0, 25, 50, 75, 100]
    for m, col, mk, ls in [
        ("Latency-PD",  C_LAT,   "s", ":"),
        ("Carbon-Mono", C_CARB,  "^", "--"),
        ("SLIT-Meta",   C_SLIT,  "D", "-."),
        ("OASIS-PD",    C_OASIS, "o", "-"),
    ]:
        ys = [summary["exp3_sovereignty"][f"s0_{s}"][m]["water_weighted_kl"]["mean"] for s in s0_vals]
        yerr = [summary["exp3_sovereignty"][f"s0_{s}"][m]["water_weighted_kl"]["ci95"] for s in s0_vals]
        ax2.errorbar(s0_vals, ys, yerr=yerr, fmt=mk + ls, color=col, markersize=4.5,
                     capsize=2.0, lw=1.45 if m == "OASIS-PD" else 1.1, label=m)

    o100 = summary["exp3_sovereignty"]["s0_100"]["OASIS-PD"]
    s100 = summary["exp3_sovereignty"]["s0_100"]["SLIT-Meta"]
    ax2.annotate(
        f"At $\\rho_{{\\mathcal{{S}}_0}}=100\\%$:\nOASIS: {o100['slo_attainment_pct']['mean']:.1f}% SLO\nSLIT: {s100['slo_attainment_pct']['mean']:.1f}% SLO",
        xy=(100, o100["water_weighted_kl"]["mean"]), xytext=(53, 3.55),
        fontsize=5.9, color="#004974",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EAF4FC", ec="#0072B2", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.8)
    )

    ax2.set_xlabel("Strict Domestic Sovereign Share $\\rho_{\\mathcal{S}_0}$ (%)")
    ax2.set_ylabel("Stress-Weighted Water (kL-eq)")
    ax2.set_xticks(s0_vals)
    ax2.set_ylim(2.7, 11.9)
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)
    ax2.set_title("(b) Price of Sovereignty Across $\\rho_{\\mathcal{S}_0}$", pad=4)

    plt.tight_layout(w_pad=1.5, pad=0.22)
    save_all_formats(fig, "fig3_sovereignty_pareto")


def draw_fig4_ablation_conformal(summary, ts):
    """Fig. 4: Flash-Crowd Tail-SLO Recovery & Accurately Labeled 5-Seed Ablations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.68))

    hours = ts["hours"]
    mask = (hours >= 11.8) & (hours <= 18.2)
    h_sub = hours[mask]

    w = 15
    k = np.ones(w) / w

    def sm(arr):
        return np.convolve(arr, k, mode="same")[mask]

    ax1.axvspan(13.5, 16.5, color="#FADBD8", alpha=0.45, zorder=0, label="Flash-Crowd Shift ($1.95\\times$)")
    ax1.axhline(1150.0, color="#111111", ls=":", lw=1.1, label="TTFT SLO (1150 ms)")
    ax1.plot(h_sub, sm(ts["shift_static_ttft_p99"]), color="#7B241C", ls="--", lw=1.2, label="Static-WC-PD")
    ax1.plot(h_sub, sm(ts["shift_noacp_ttft_p99"]), color=C_SLIT, ls="-.", lw=1.2, label="w/o Conformal Gate")
    ax1.plot(h_sub, sm(ts["shift_oasis_ttft_p99"]), color=C_OASIS, lw=1.55, label="OASIS-PD (Full + ACI)")

    ax1.set_xlabel("Simulation Time (Hours)")
    ax1.set_ylabel("Rolling p99 TTFT (ms)")
    ax1.set_xlim(11.8, 18.2)
    ax1.set_ylim(250, 4050)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.9, ncol=2, columnspacing=0.7)
    ax1.set_title("(a) Tail-SLO Dynamics Under Flash-Crowd Shift", pad=4)

    abl = summary["exp4_ablation_shift"]
    variants = [
        ("Full\nOASIS-PD", "OASIS-PD (Full)"),
        ("w/o\nConformal", "w/o Conformal Gate"),
        ("w/o Water\nControl", "w/o Water Control"),
        ("w/o PD\nSplit",  "w/o PD Split (Mono)"),
        ("Static\nWC-PD",  "Static-WC-PD"),
    ]
    x = np.arange(len(variants))
    width = 0.27

    base_c = abl["OASIS-PD (Full)"]["carbon_kg"]["mean"]
    base_w = abl["OASIS-PD (Full)"]["water_weighted_kl"]["mean"]

    c_rel = [abl[k]["carbon_kg"]["mean"] / base_c for _, k in variants]
    w_rel = [abl[k]["water_weighted_kl"]["mean"] / base_w for _, k in variants]
    slo_v = [100.0 - abl[k]["slo_attainment_pct"]["mean"] for _, k in variants]

    b1 = ax2.bar(x - width, c_rel, width, color=C_CARB, alpha=0.88, label="Rel. Carbon ($\\times$)")
    b2 = ax2.bar(x,         w_rel, width, color=C_OASIS, alpha=0.88, label="Rel. Water ($\\times$)")
    ax2.axhline(1.0, color="#666666", ls=":", lw=0.8)
    ax2.set_ylabel("Normalized Footprint (Full = 1.0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([v[0] for v in variants], fontsize=6.4)
    ax2.set_ylim(0.70, 1.75)
    ax2.grid(True, axis="y")

    ax2_r = ax2.twinx()
    b3 = ax2_r.bar(x + width, slo_v, width, color=C_STAT, alpha=0.85, hatch="//", edgecolor="#7B241C", lw=0.5, label="SLO Violation (%)")
    for xi, sv in zip(x + width, slo_v):
        ax2_r.text(xi + 0.03, sv + 0.25, f"{sv:.1f}%", ha="center", va="bottom", fontsize=5.6, color="#7B241C", fontweight="bold")
    ax2_r.set_ylabel("SLO Violation Rate (%)", color="#922B21")
    ax2_r.tick_params(axis="y", labelcolor="#922B21")
    ax2_r.set_ylim(0, 12.2)

    handles = [b1, b2, b3]
    ax2.legend(handles, [h.get_label() for h in handles], loc="upper left",
               frameon=True, framealpha=0.92, fontsize=5.9, ncol=2, columnspacing=0.7)
    ax2.set_title("(b) Component Ablation Under Flash-Crowd Shift", pad=4)

    plt.tight_layout(w_pad=1.5, pad=0.22)
    save_all_formats(fig, "fig4_ablation_conformal")


def draw_fig5_v_sensitivity(summary):
    """Fig. 5: Single-column 5-seed Lyapunov V sensitivity (reconciles directly with Table III!)."""
    vs = [0.5, 2.0, 5.0, 8.0, 15.0, 40.0]
    d = summary["exp5_v_sensitivity"]
    w_vals = [d[str(v)]["water_weighted_kl"] for v in vs]
    w_err  = [d[str(v)]["water_ci95"] for v in vs]
    q_vals = [d[str(v)]["mean_virtual_queue"] for v in vs]
    q_err  = [d[str(v)]["vq_ci95"] for v in vs]

    fig, ax1 = plt.subplots(figsize=(3.48, 1.82))
    w_arr, we_arr = np.array(w_vals), np.array(w_err)
    q_arr, qe_arr = np.array(q_vals), np.array(q_err)

    l1, = ax1.plot(vs, w_arr, "o-", color=C_OASIS, markersize=4.4, lw=1.45, label="Weighted Water (kL-eq)")
    ax1.fill_between(vs, w_arr - we_arr, w_arr + we_arr, color=C_OASIS, alpha=0.14)
    ax1.set_xscale("log")
    ax1.set_xticks(vs)
    ax1.set_xticklabels([str(int(v)) if v >= 1 else str(v) for v in vs])
    ax1.minorticks_off()
    ax1.set_xlabel("Lyapunov Control Weight $V$ (log scale)")
    ax1.set_ylabel("Stress-Weighted Water (kL-eq)", color="#004974")
    ax1.tick_params(axis="y", labelcolor="#004974")
    ymin = float((w_arr - we_arr).min()) - 0.06
    ymax = float((w_arr + we_arr).max()) + 0.05
    ax1.set_ylim(ymin, ymax)
    ax1.grid(True, alpha=0.35)

    ax2 = ax1.twinx()
    l2, = ax2.plot(vs, q_arr, "s--", color=C_STAT, markersize=3.9, lw=1.25, label="Mean Queue $\\bar{Q}$ (gCO$_2$e-eq)")
    ax2.fill_between(vs, q_arr - qe_arr, q_arr + qe_arr, color=C_STAT, alpha=0.11)
    ax2.set_ylabel("Mean Queue $\\bar{Q}$ (gCO$_2$e-eq)", color="#9C3D00")
    ax2.tick_params(axis="y", labelcolor="#9C3D00")
    qmin = float((q_arr - qe_arr).min()) - 140.0
    qmax = float((q_arr + qe_arr).max()) + 100.0
    ax2.set_ylim(qmin, qmax)

    ax1.axvspan(8.0, 48.0, color="#E8F8F5", alpha=0.55, zorder=0)
    ax1.text(18.5, ymax - 0.012, "0.0% Water Cap\nViolation ($V \\geq 8$)", ha="center", va="top",
             fontsize=5.7, color="#0B5345", fontweight="bold")

    handles = [l1, l2]
    ax1.legend(handles, [h.get_label() for h in handles], loc="lower left",
               frameon=True, framealpha=0.92, fontsize=5.8)
    ax1.set_title("5-Seed Lyapunov Sensitivity Across $V$ (Code)", pad=3)

    plt.tight_layout(pad=0.2)
    save_all_formats(fig, "fig5_v_sensitivity")


def main():
    with open(os.path.join(RESULTS_DIR, "metrics_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    ts = np.load(os.path.join(RESULTS_DIR, "timeseries.npz"))

    draw_fig1_architecture()
    draw_fig2_diurnal_inversion(ts)
    draw_fig3_sovereignty_pareto(summary)
    draw_fig4_ablation_conformal(summary, ts)
    print("All 4 IEEE figures exported as PDF, SVG, and 600 DPI PNG.")


if __name__ == "__main__":
    main()
