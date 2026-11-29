"""UF-branded figures for the LA-CDM project talk.

All numbers are aggregate results copied from the repository (docs/RESULTS_STORY.md, docs/HYPOTHESIS_*.md,
final_paper/main.tex) or from the cited papers (Hager et al. 2024; LA-CDM arXiv v3; LDTL arXiv 2604.05116v2).
No patient data are read.  Run:  python make_figs.py  -> figs/*.png
"""
from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, DARK = "#0021A5", "#FA4616", "#002657"
GRAY, LIGHT, INK, MUTED = "#A7A9AC", "#E6E7E8", "#1F2A44", "#5B6475"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#C9CCD1", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 14,
    "axes.titlecolor": INK, "text.color": INK, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.transparent": False, "figure.facecolor": "white",
})


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#EEEFF1", lw=0.8)
    ax.set_axisbelow(True)


def wilson(p, n=240, z=1.96):
    p /= 100
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


# 1. MIMIC-CDM cohort --------------------------------------------------------------------------------------
def cohort():
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    clean(ax, "x")
    d = {"Appendicitis": 957, "Cholecystitis": 648, "Pancreatitis": 538, "Diverticulitis": 257}
    names = list(d)[::-1]
    vals = [d[n] for n in names]
    ax.barh(names, vals, color=BLUE, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 15, i, f"{v:,}", va="center", fontsize=13, color=INK)
    ax.set_xlim(0, 1120)
    ax.set_xlabel("Patients (total 2,400)")
    ax.tick_params(axis="y", labelsize=13, colors=INK)
    save(fig, "cohort")


# 2. Hager: full information vs autonomous ---------------------------------------------------------------------
def hager():
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    clean(ax, "x")
    models = ["Llama 2 Chat 70B", "WizardLM 70B", "OASST 70B"]
    fi = [58.8, 65.1, 67.8]
    au = [45.5, 53.9, 54.9]
    ax.axvspan(87.5, 92.5, color=ORANGE, alpha=0.12, lw=0)
    ax.text(90, 2.55, "Physicians\n87.5–92.5%", ha="center", va="center", fontsize=11, color="#B03010")
    for i, (m, a, b) in enumerate(zip(models, au, fi)):
        ax.plot([a, b], [i, i], color=GRAY, lw=3, zorder=1)
        ax.scatter([b], [i], s=110, color=BLUE, zorder=3)
        ax.scatter([a], [i], s=110, color="white", edgecolor=BLUE, linewidth=2.2, zorder=3)
        ax.text(b + 1.2, i, f"{b}", va="center", fontsize=12)
        ax.text(a - 1.2, i, f"{a}", va="center", ha="right", fontsize=12)
    ax.set_yticks(range(3), models, fontsize=12, color=INK)
    ax.set_xlim(35, 96)
    ax.set_ylim(-0.6, 3.0)
    ax.set_xlabel("Mean diagnostic accuracy (%)")
    ax.scatter([], [], s=90, color=BLUE, label="All information given")
    ax.scatter([], [], s=90, color="white", edgecolor=BLUE, linewidth=2, label="Must gather it (autonomous)")
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    save(fig, "hager")


# 3. LA-CDM results (their Table 1) ------------------------------------------------------------------------
def lacdm():
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    clean(ax, "both")
    pts = {"LA-CDM (zero-shot)": (1521.73, 64.5, GRAY), "ReAct (zero-shot)": (1480.32, 74.9, GRAY),
           "LA-CDM (trained)": (1295.61, 81.3, ORANGE), "SFT on all tests\n(upper reference)": (3792.79, 92.8, BLUE)}
    off = {"LA-CDM (zero-shot)": (40, -2.5), "ReAct (zero-shot)": (60, 1.5), "LA-CDM (trained)": (-70, 3.0),
           "SFT on all tests\n(upper reference)": (-150, -6.5)}
    for k, (x, y, c) in pts.items():
        ax.scatter(x, y, s=150, color=c, zorder=3, edgecolor="white", linewidth=1.5)
        dx, dy = off[k]
        ax.text(x + dx, y + dy, f"{k}\n{y}%", fontsize=11, ha="left" if dx > 0 else "right" if dx < -100 else "center")
    ax.annotate("", xy=(1295.61, 81.3), xytext=(1521.73, 64.5),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6, shrinkA=8, shrinkB=8))
    ax.set_xlim(1000, 4200)
    ax.set_ylim(58, 100)
    ax.set_xlabel("Average test cost per case (USD)")
    ax.set_ylabel("Mean per-class accuracy (%)")
    save(fig, "lacdm")


# 4. LDTL headline (their Table 1) -------------------------------------------------------------------------
def ldtl():
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    clean(ax, "x")
    rows = [("ReAct", 74.9, GRAY), ("LA-CDM", 81.3, GRAY), ("Random planner\n+ strong diagnoser", 84.8, BLUE),
            ("LDTL", 93.4, ORANGE), ("SFT on all tests", 94.2, LIGHT)]
    for i, (n, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.62, edgecolor="#C9CCD1" if c == LIGHT else c)
        ax.text(v + 0.6, i, f"{v}", va="center", fontsize=12)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12, color=INK)
    ax.set_xlim(60, 100)
    ax.set_xlabel("Accuracy (%) as reported by LDTL")
    save(fig, "ldtl")


# 5. Our reproduction vs paper ----------------------------------------------------------------------------
def repro():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    ax = axes[0]
    clean(ax)
    ax.bar([0], [81.3], color=GRAY, width=0.55)
    ax.bar([1], [84.3], color=BLUE, width=0.55)
    ax.errorbar([1], [84.3], yerr=[[84.3 - 79.3], [89.2 - 84.3]], color=INK, capsize=6, lw=1.5)
    ax.set_xticks([0, 1], ["LA-CDM paper\n(Qwen-2.5-7B)", "Ours\n(Llama-3-8B)"], fontsize=11)
    ax.set_ylim(60, 95)
    ax.set_title("Mean per-class accuracy (%)", fontsize=12)
    for x, v in ((0, 81.3), (1, 84.3)):
        ax.text(x + 0.33, v - 2, f"{v}", fontsize=12, ha="left")
    ax = axes[1]
    clean(ax)
    ax.bar([0, 1], [1296, 1259], color=[GRAY, BLUE], width=0.55)
    ax.set_xticks([0, 1], ["LA-CDM paper", "Ours"], fontsize=11)
    ax.set_title("Test cost per case (USD)", fontsize=12)
    for x, v in ((0, 1296), (1, 1259)):
        ax.text(x, v + 30, f"${v:,}", ha="center", fontsize=12)
    ax.set_ylim(0, 1500)
    fig.tight_layout(w_pad=2.5)
    save(fig, "repro")


# 6. H1: which tests ---------------------------------------------------------------------------------------
def h1():
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    clean(ax)
    lab = ["No tests", "Random tests\n(same number)", "DA's tests", "All 12 tests"]
    val = [62.9, 64.6, 87.1, 86.2]
    col = [GRAY, GRAY, ORANGE, BLUE]
    ax.bar(range(4), val, color=col, width=0.6)
    for i, v in enumerate(val):
        ax.text(i, v + 1, f"{v}%", ha="center", fontsize=13, fontweight="bold" if i == 2 else "normal")
    ax.text(3, 45, "3.2×\ncost", ha="center", color="white", fontsize=12, fontweight="bold")
    ax.plot([1, 1, 2, 2], [70, 100, 100, 93], color=INK, lw=1.2)
    ax.text(1.5, 102, "+22.5 pts, p < 0.001", fontsize=12, ha="center")
    ax.set_xticks(range(4), lab, fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("HA accuracy (%)")
    save(fig, "h1")


# 7. H2: separate HA vs shared HA -------------------------------------------------------------------------
def h2():
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    clean(ax)
    sets = ["History only", "Random tests", "DA's tests", "All tests"]
    base = [63.3, 64.6, 87.9, 87.9]
    sep = [78.3, 80.8, 88.8, 90.0]
    x = np.arange(4)
    w = 0.36
    ax.bar(x - w / 2 - 0.01, base, w, color=GRAY, label="Shared-adapter HA (LA-CDM)")
    ax.bar(x + w / 2 + 0.01, sep, w, color=ORANGE, label="Separately fine-tuned, frozen HA")
    for i in range(4):
        ax.text(x[i] - w / 2, base[i] + 1, f"{base[i]:.0f}", ha="center", fontsize=11, color=MUTED)
        ax.text(x[i] + w / 2, sep[i] + 1, f"{sep[i]:.0f}", ha="center", fontsize=11, fontweight="bold")
    for i, t in ((0, "+15.0*"), (1, "+16.2*"), (2, "+0.9"), (3, "+2.1")):
        ax.text(x[i], 99, t, ha="center", fontsize=11, color=INK if "*" in t else MUTED)
    ax.set_xticks(x, sets, fontsize=12)
    ax.set_ylim(40, 103)
    ax.set_ylabel("HA accuracy (%)")
    ax.legend(loc="upper center", frameon=False, fontsize=10.5, ncol=2, bbox_to_anchor=(0.5, 1.16))
    save(fig, "h2")


# 8. Accuracy vs cost, all systems --------------------------------------------------------------------------
SYS = {  # name: (DA acc, cost, defer acc)
    "Baseline": (85.4, 1259, 87.1), "Baseline DA\n+ sep. HA": (85.4, 1285, 89.2), "H3a": (85.8, 1025, 88.3),
    "H3b": (74.6, 536, 78.3), "H3c": (83.8, 1035, None), "H3d": (75.4, 467, None), "H4b": (82.9, 1235, 88.8),
    "H4c joint": (84.2, 1189, 87.5), "H4c frozen": (82.1, 1434, 88.8),
}


def acc_cost(defer=False, name="acc_cost"):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    clean(ax, "both")
    off = {"Baseline": (12, -12), "Baseline DA\n+ sep. HA": (16, 22), "H3a": (-14, 4), "H3b": (12, -4), "H3c": (-12, -8),
           "H3d": (-12, 0), "H4b": (-12, -8), "H4c joint": (-12, 6), "H4c frozen": (12, -6)}
    for n, (a, c, d) in SYS.items():
        col = ORANGE if n == "H3a" else BLUE if n == "Baseline" else GRAY
        ax.scatter(c, a, s=140 if col != GRAY else 90, color=col, zorder=3, edgecolor="white", linewidth=1.5)
        if defer and d is not None:
            ax.annotate("", xy=(c, d), xytext=(c, a), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3,
                        shrinkA=5, shrinkB=1), zorder=2)
            ax.scatter(c, d, s=60, marker="D", color="white", edgecolor=col, linewidth=1.8, zorder=4)
        dx, dy = off[n]
        ax.annotate(n, (c, a), xytext=(dx, dy), textcoords="offset points", fontsize=11,
                    ha="left" if dx > 0 else "right", va="center",
                    fontweight="bold" if col != GRAY else "normal", color=INK if col != GRAY else MUTED)
    if not defer:
        ax.annotate("", xy=(1040, 87.4), xytext=(1245, 87.4),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
        ax.text(1142, 88.1, "−$234 / case (−19%)\nHolm p = 0.003", ha="center", fontsize=11, color="#B03010")
    else:
        ax.scatter([], [], s=50, marker="D", color="white", edgecolor=MUTED, linewidth=1.6,
                   label="Same run, HA's final hypothesis (defer)")
        ax.legend(loc="lower right", frameon=False, fontsize=11)
    ax.set_xlim(300, 1600)
    ax.set_ylim(72, 91.5)
    ax.set_xlabel("Average test cost per case (USD)")
    ax.set_ylabel("Test accuracy (%)")
    save(fig, name)


# 9. Test mix heat map -------------------------------------------------------------------------------------
def testmix():
    tests = ["CT", "Ultrasound", "Radiograph", "Blood count", "Liver panel", "Basic metabolic"]
    cols = ["Baseline DA\n+ sep. HA", "H3a", "H3b\n(belief reward)", "H3d\n(cost × 0.5)"]
    m = np.array([[68.3, 66.7, 1.7, 0.0], [20.0, 3.8, 12.1, 0.8], [5.0, 2.1, 33.3, 36.7],
                  [8.3, 30.8, 74.2, 95.8], [15.0, 7.9, 18.3, 18.8], [0.8, 13.8, 6.7, 48.8]])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("ufb", ["#F4F6FC", "#9FB0E6", BLUE, DARK])
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.imshow(m, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, f"{v:.0f}%" if v >= 1 or v == 0 else f"{v:.1f}%", ha="center", va="center", fontsize=12,
                    color="white" if v > 45 else INK, fontweight="bold" if i == 0 else "normal")
    ax.set_xticks(range(4), cols, fontsize=11)
    ax.set_yticks(range(len(tests)), tests, fontsize=12)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 4, 1, fill=False, ec=ORANGE, lw=2.5))
    save(fig, "testmix")


# 10. Defer dumbbell ---------------------------------------------------------------------------------------
def defer():
    rows = [("Baseline", 85.4, 87.1, "11/7"), ("Baseline DA + sep. HA", 85.4, 89.2, "14/5"), ("H3a", 85.8, 88.3, "8/2"),
            ("H3b", 74.6, 78.3, "14/5"), ("H4b", 82.9, 88.8, "20/6"), ("H4c joint", 84.2, 87.5, "9/1"),
            ("H4c frozen", 82.1, 88.8, "18/2*")]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    clean(ax, "x")
    for i, (n, a, d, wl) in enumerate(rows[::-1]):
        ax.plot([a, d], [i, i], color=LIGHT, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(a, i, s=110, color=BLUE, zorder=3)
        ax.scatter(d, i, s=110, color=ORANGE, zorder=3)
        ax.text(d + 0.6, i, f"+{d - a:.1f}   ({wl})", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=12, color=INK)
    ax.set_xlim(72, 96)
    ax.set_xlabel("Test accuracy (%)")
    ax.scatter([], [], s=80, color=BLUE, label="DA's own diagnosis")
    ax.scatter([], [], s=80, color=ORANGE, label="HA's final hypothesis (defer)")
    ax.legend(loc="lower left", frameon=False, fontsize=11, bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, "defer")


# 11. Hidden-HA ablation ---------------------------------------------------------------------------------
def hidden():
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    clean(ax)
    groups = ["Baseline DA", "H3a DA"]
    shown = [85.4, 85.8]
    hid = [59.2, 73.3]
    ha = [89.6, 87.5]
    x = np.arange(2)
    w = 0.26
    b1 = ax.bar(x - w - 0.02, shown, w, color=BLUE, label="DA diagnosis, HA shown")
    b2 = ax.bar(x, hid, w, color=GRAY, label="DA diagnosis, HA hidden")
    b3 = ax.bar(x + w + 0.02, ha, w, color=ORANGE, label="HA's answer from the same tests")
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height()}", ha="center", fontsize=12)
    ax.text(0, 30, "−26.2", ha="center", color="white", fontsize=12, fontweight="bold")
    ax.text(1, 38, "−12.5", ha="center", color="white", fontsize=12, fontweight="bold")
    ax.set_xticks(x, groups, fontsize=12)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="upper center", frameon=False, fontsize=10.5, ncol=3, bbox_to_anchor=(0.5, 1.14))
    save(fig, "hidden")


# 12. Drift ------------------------------------------------------------------------------------------------
JOINT = {0: (4.6, 0.95), 100: (37.3, 1.71), 200: (58.8, 1.92), 300: (61.3, 1.89), 400: (66.4, 1.77),
         500: (67.7, 1.57), 600: (67.9, 1.66), 700: (64.3, 1.94), 800: (59.8, 1.80), 900: (66.6, 1.71),
         1000: (70.1, 1.49), 1100: (68.8, 1.26), 1200: (68.6, 0.17), 1300: (71.6, 0.15), 1400: (74.4, 0.06),
         1500: (75.1, 0.04), 1600: (74.5, 0.06), 1700: (73.1, 0.11), 1800: (75.3, 0.05), 1900: (72.9, 0.07)}


def drift():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    s = sorted(JOINT)
    for ax in axes:
        clean(ax, "y")
        ax.axvspan(1150, 1950, color=ORANGE, alpha=0.08, lw=0)
    axes[0].plot(s, [JOINT[k][0] for k in s], color=BLUE, lw=2.2, marker="o", ms=5)
    axes[0].set_title("Validation accuracy (%)", fontsize=13)
    axes[0].set_ylim(0, 85)
    axes[1].plot(s, [JOINT[k][1] for k in s], color=ORANGE, lw=2.2, marker="o", ms=5)
    axes[1].set_title("Tests ordered per patient", fontsize=13)
    axes[1].axhline(0.5, color=GRAY, ls="--", lw=1)
    axes[1].text(80, 0.58, "0.5-test guard", fontsize=10, color=MUTED)
    axes[1].set_ylim(0, 2.2)
    axes[1].text(1550, 1.0, "drift:\n≈ no tests", ha="center", fontsize=12, color="#B03010")
    for ax in axes:
        ax.set_xlabel("Training step (H4c joint arm, extended)")
    fig.tight_layout(w_pad=3)
    save(fig, "drift")


# 13. External validation ----------------------------------------------------------------------------------
def external():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    names = ["Baseline", "H3a", "H3a + defer", "H4b", "H4c joint"]
    acc = [86.8, 89.5, 92.1, 87.5, 78.9]
    cost = [1374, 1077, 1077, 1320, 1181]
    col = [BLUE, ORANGE, ORANGE, GRAY, GRAY]
    ax = axes[0]
    clean(ax, "x")
    y = np.arange(5)[::-1]
    ax.barh(y, acc, color=col, height=0.6)
    for yi, v in zip(y, acc):
        ax.text(v + 0.4, yi, f"{v}", va="center", fontsize=12)
    ax.set_yticks(y, names, fontsize=12)
    ax.set_xlim(70, 97)
    ax.set_title("Accuracy (%)", fontsize=13)
    ax = axes[1]
    clean(ax, "x")
    ax.barh(y, cost, color=col, height=0.6)
    for yi, v in zip(y, cost):
        ax.text(v + 20, yi, f"${v:,}", va="center", fontsize=12)
    ax.set_yticks(y, [""] * 5)
    ax.set_xlim(0, 1700)
    ax.set_title("Cost per case (USD)", fontsize=13)
    fig.tight_layout(w_pad=1)
    save(fig, "external")


if __name__ == "__main__":
    cohort(); hager(); lacdm(); ldtl(); repro(); h1(); h2(); acc_cost(); acc_cost(True, "acc_cost_defer")
    testmix(); defer(); hidden(); drift(); external()
    print(sorted(p.name for p in OUT.glob("*.png")))
