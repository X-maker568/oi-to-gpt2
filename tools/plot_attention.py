"""Draw the two attention matrices printed by the A7 sample."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[1]
samples = root / "exercises" / "samples"
_, _, heads, _, length, _ = (samples / "A7.in").read_text().splitlines()[0].split()
rows = (samples / "A7.ans").read_text().splitlines()[1:]
assert (int(heads), int(length)) == (2, 3)

# Use a similar serif if Times New Roman isn't installed.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
ink = "#182939"
scale = LinearSegmentedColormap.from_list("weight", ["#f7f9fa", "#bed3e0", "#376384", "#173751"])
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.55))
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98, wspace=0.08)

for h, (panel, ax) in enumerate(zip(("(a)", "(b)"), axes)):
    ax.set(xlim=(-1.0, 3.16), ylim=(3.15, -1.54))
    ax.axis("off")
    ax.text(0.0, -1.08, panel, fontsize=16, style="italic", color="#974326", va="center")
    ax.text(0.36, -1.08, f"Head {h+1}", fontsize=18, weight="bold", color=ink, va="center")

    # Row i reads column j only when j <= i.
    for i in range(3):
        ax.text(i+0.5, -0.37, f"To {i+1}", ha="center", va="center", fontsize=14, color=ink)
        ax.text(-0.17, i+0.5, f"From {i+1}", ha="right", va="center", fontsize=14, color=ink)
        for j, p in enumerate(map(float, rows[3*h+i].split())):
            if j > i:
                label, color = "\u2014", "#667684"
            else:
                ax.add_patch(Rectangle((j+0.015, i+0.025), 0.97, 0.95, facecolor=scale(p)))
                label = f"{p:.1%}"
                color = "white" if p >= 0.6 else "#0a1925"
            ax.text(j+0.5, i+0.5, label, fontsize=16, color=color, ha="center", va="center")

    for x, tip in [(-0.05, 0.07), (3.05, 2.93)]:
        ax.plot([tip, x, x, tip], [-0.04, -0.04, 3.04, 3.04], color=ink, lw=1.1)

fig.savefig(root / "docs/attention.png", dpi=180, facecolor="white")
