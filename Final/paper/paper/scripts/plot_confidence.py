"""The shared baseline HA's confidence over training (validation, every scored HA call).

Aggregate values from scripts/confidence_curve.py (job 53389327), as recorded in
final_project_presentation/make_figs.py. Writes figures/confidence.pdf. No patient data.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 1920]
ACC = [67.4, 68.3, 67.7, 67.1, 66.8, 70.2, 70.8, 65.9, 64.3, 58.6, 61.4, 70.0, 67.6, 66.5, 72.9, 71.5, 64.7, 66.9, 67.6, 69.1, 67.8]
CONF = [66.6, 68.3, 74.2, 71.8, 72.5, 72.7, 84.6, 84.4, 84.0, 71.9, 70.6, 81.7, 79.6, 80.5, 94.3, 82.8, 79.5, 84.0, 97.7, 95.4, 95.6]
AUROC = [0.694, 0.712, 0.704, 0.716, 0.712, 0.724, 0.720, 0.683, 0.674, 0.719, 0.742, 0.754, 0.715, 0.684,
         0.664, 0.731, 0.683, 0.653, 0.537, 0.586, 0.571]
BLUE, ORANGE, GRAY = "#0021A5", "#FA4616", "#8A8D8F"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})
fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.65))
a.fill_between(STEPS, ACC, CONF, where=[c >= x for c, x in zip(CONF, ACC)], color=ORANGE, alpha=0.15, lw=0,
               interpolate=True)
a.plot(STEPS, CONF, color=ORANGE, lw=1.4, label="mean confidence")
a.plot(STEPS, ACC, color=BLUE, lw=1.4, label="accuracy")
a.set_ylim(50, 100)
a.set_ylabel("%")
a.set_title("Overconfidence", fontsize=8, loc="left")
a.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.2)
b.axhspan(0.82, 0.86, color=GRAY, alpha=0.25, lw=0)
b.text(80, 0.875, "frozen HA (H3a)", fontsize=6.5, color="#4A4D50")
b.plot(STEPS, AUROC, color=BLUE, lw=1.4)
b.axhline(0.5, color=GRAY, ls=":", lw=0.8)
b.set_ylim(0.45, 0.92)
b.set_title("Right-vs-wrong AUROC", fontsize=8, loc="left")
for ax in (a, b):
    ax.set_xlabel("Training step", fontsize=7)
    ax.set_xticks([0, 600, 1200, 1800])
    ax.tick_params(labelsize=6.5, length=2)
    ax.axvline(600, color=GRAY, lw=0.6, ls="--")
fig.tight_layout(pad=0.3, w_pad=0.8)
out = Path(__file__).resolve().parents[1] / "figures" / "confidence.pdf"
fig.savefig(out, bbox_inches="tight")
print(out)
