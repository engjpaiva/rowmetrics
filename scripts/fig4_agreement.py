"""Fig. 4: agreement of each metric with navigation (Kendall tau over models, 95% image-bootstrap
intervals), from results/nav_validity4.json."""
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "results", "nav_validity4.json")))["tau_difference_bootstrap"]
METRICS = ["Row-F1", "Pixel IoU (24-px reference)", "Pixel IoU (own width)", "CRDA", "Coverage"]
LABELS = ["Row-F1", "Pixel IoU,\n24-px reference", "Pixel IoU,\nown width", "CRDA", "Coverage"]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300, sharey=True)
for ax, (o, title) in zip(axes, [("strict_failure", "(a) Strict failure rate (primary outcome)"),
                                 ("heading", "(b) Mean heading error")]):
    for k, (s, mk, col, off) in enumerate([("7", "o", "#0072B2", -0.12), ("10", "s", "#D55E00", 0.12)]):
        for i, m in enumerate(METRICS):
            v = d[s][o]["tau"][m]
            ax.plot(v["ci95"], [i + off] * 2, color=col, lw=1.2)
            ax.plot(v["tau"], i + off, mk, color=col, ms=4.5, label=f"{s} models" if i == 0 else None)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set_xlim(-0.1, 1.0); ax.set_xlabel("Kendall τ with navigation quality")
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_yticks(range(len(METRICS))); ax.set_yticklabels(LABELS)
    ax.grid(axis="x", color="0.9", lw=0.5); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=7, loc="lower right")
plt.tight_layout()
out = os.path.join(HERE, "..", "figures", "fig4_agreement.png")
fig.savefig(out, dpi=300, facecolor="white"); print("saved", out)
