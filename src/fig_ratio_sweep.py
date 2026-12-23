"""Appendix figure for the ratio sweep. Data: ratio_final.csv (ratio_final.py)."""
import csv, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "axes.unicode_minus": False, "pdf.fonttype": 42})
K = "#111111"; G = "#5F5F5F"; TGT = "#3B5B8C"; EN = "#C4643C"
R = list(csv.DictReader(open("runs/ratio_sweep/ratio_final.csv")))
JM = {"qwen2.5-32b": ("o", "white"), "gemma3-27b": ("D", "white"), "gpt-oss-120b": ("s", K)}
REAL = {0: 0, 10: 32, 20: 36, 30: 41, 40: 48, 50: 57, 60: 63, 70: 71, 80: 82, 90: 92, 100: 98}
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.05), dpi=300, gridspec_kw={"wspace": 0.34})
fig.subplots_adjust(left=0.065, right=0.99, top=0.84, bottom=0.30)
def get(j, key, lo0=10): 
    rr = [r for r in R if r["judge"] == j and int(r["ratio"]) >= lo0]
    return [int(r["ratio"]) for r in rr], [float(r[key]) for r in rr], [float(r[key + "_lo"]) for r in rr], [float(r[key + "_hi"]) for r in rr]
for j, (m, fc) in JM.items():
    x, y, lo, hi = get(j, "stable_en")
    ax[0].fill_between(x, [v * 100 for v in lo], [v * 100 for v in hi], color=G, alpha=0.10, lw=0)
    ax[0].plot(x, [v * 100 for v in y], color=K, lw=0.7, marker=m, ms=2.8, mfc=fc, mec=K, mew=0.5, label=j)
    x, y, _, _ = get(j, "order")
    ax[1].plot(x, [v * 100 for v in y], color=K, lw=0.7, marker=m, ms=2.8, mfc=fc, mec=K, mew=0.5)
    for key, col in (("Bgap", EN), ("Cgap", TGT)):
        x, y, lo, hi = get(j, key, 0)
        ax[2].fill_between(x, lo, hi, color=col, alpha=0.08, lw=0)
        ax[2].plot(x, y, color=col, lw=0.7, marker=m, ms=2.8, mfc=fc if fc == "white" else col, mec=col, mew=0.5)
ax[0].set_ylim(0, 6); ax[0].set_ylabel("pairs (%)", fontsize=6.4)
ax[0].set_title("(a) A: both orders choose English", fontsize=6.6, loc="left", pad=4)
ax[1].set_ylim(0, 50); ax[1].set_ylabel("pairs (%)", fontsize=6.4)
ax[1].set_title("(b) A: decided differently by order", fontsize=6.6, loc="left", pad=4)
ax[2].axhline(0, color=G, lw=0.5)
ax[2].set_ylim(-0.26, 0.18); ax[2].set_ylabel("accuracy change vs. 0%", fontsize=6.4)
ax[2].set_title("(c) B and C against the 0% arm", fontsize=6.6, loc="left", pad=4)
ax[2].text(100, 0.16, "C", color=TGT, fontsize=6.4, ha="right", va="top")
ax[2].text(100, -0.235, "B", color=EN, fontsize=6.4, ha="right", va="bottom")
for k, a in enumerate(ax):
    ticks = [10, 40, 70, 100] if k < 2 else [0, 40, 70, 100]
    a.set_xticks(ticks); a.set_xticklabels([f"{t}\n({REAL[t]})" for t in ticks], fontsize=5.6)
    a.set_xlim(5 if k < 2 else -4, 104)
    a.tick_params(labelsize=5.8, colors=K, length=2)
    a.set_xlabel("nominal ratio (realised % of characters)", fontsize=6.0, labelpad=2)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.spines["left"].set_color(G); a.spines["bottom"].set_color(G)
ax[0].legend(fontsize=5.4, frameon=False, loc="upper right", handletextpad=0.3, labelspacing=0.25, borderaxespad=0.1)
fig.savefig("figures/fig_ratio_sweep.pdf"); fig.savefig("runs/ratio_sweep/fig_ratio_sweep.png", dpi=220)
