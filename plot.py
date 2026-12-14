"""Regenerate the README figure from the saved mean cumulative regret."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).parent / "results"
curves = np.genfromtxt(folder / "curves.csv", delimiter=",", names=True)
mpl.rcParams.update({"svg.hashsalt": "campaign", "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(10, 4.4))
fig.subplots_adjust(left=.09, right=.76, top=.78, bottom=.17)
fig.text(.04, .895, "How much reward did each policy miss?", fontsize=18,
         color="#152c42", weight="bold")
fig.text(.04, .825, "Cumulative regret in points, averaged over five runs. Lower is better.",
         fontsize=11, color="#415770")
for key, label, color, style in [
    ("random", "Random", "#606d82", "--"),
    ("narrow_prior", "Prior SD 0.25", "#ac5212", "-."),
    ("unit_prior", "Prior SD 1.00", "#00766c", "-"),
]:
    y = curves[key]
    ax.plot(curves["decisions"], y, style, color=color, lw=2.5)
    ax.scatter(4000, y[-1], color=color, clip_on=False, zorder=5)
    ax.annotate(f"{label}   {y[-1]:,.0f}", (4000, y[-1]), xytext=(10, 0),
                textcoords="offset points", color=color, va="center", weight="bold")
ax.set(xlim=(0, 4000), ylim=(0, 7350), xticks=np.arange(0, 4001, 1000),
       yticks=np.arange(0, 7001, 2000))
ax.set_xlabel("Campaign decisions", labelpad=10, color="#415770")
ax.tick_params(length=0, pad=8, colors="#415770")
ax.spines[:].set_visible(False)
ax.grid(axis="y", color="#d9e2ed")
ax.set_axisbelow(True)
fig.savefig(folder / "regret.svg", metadata={"Date": None})
svg = folder / "regret.svg"
svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
