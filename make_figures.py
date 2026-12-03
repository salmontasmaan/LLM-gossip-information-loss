"""make_figures.py - the three figures used in the IEEE paper, drawn from the results CSV.

Fig. 1  fig1_loss_by_round.png      mean network-level loss by gossip round, one panel per protocol type
Fig. 2  fig2_final_loss_per_page.png final-round loss per page for every rule and protocol type (medians marked)
Fig. 3  fig3_consensus_vs_loss.png   final-round consensus between agents vs loss

Loss L = 1 - pool_anchor_recall (share of the page's details that no agent holds any more).
Seeds are averaged first, so every point is one page.

Usage:  python make_figures.py                      (reads results/test.csv, writes to results/figures/)
        python make_figures.py --csv results/gossip_results.csv --out results/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

RULES = ["lww", "llm_naive", "llm_anchor", "llm_repair", "claim_union"]
PROTOCOLS = ["push_pull", "push", "pull"]
COLORS = {"lww": "#257de0", "llm_naive": "#f47230", "llm_anchor": "#00b894",
          "llm_repair": "#f2a600", "claim_union": "#ee7fac"}       # one fixed colour per rule
MARKERS = {"lww": "o", "llm_naive": "s", "llm_anchor": "^", "llm_repair": "D", "claim_union": "v"}
PROTO_MARKERS = {"push_pull": "o", "push": "^", "pull": "s"}
PROTO_COLORS = {"push_pull": "#1b64be", "push": "#6aabf1", "pull": "#0e3d7e"}
COL_WIDTH_IN = 3.45                           # one IEEE column is about 3.5 in wide

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555", "axes.linewidth": 0.6,
    "xtick.color": "#333", "ytick.color": "#333", "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "legend.frameon": False,
})


def load(csv_path: str) -> pd.DataFrame:
    """One row per (page, protocol, rule, round), seeds averaged."""
    df = pd.read_csv(csv_path)
    if "protocol" not in df.columns:          # single-protocol file = baseline runs
        df["protocol"] = config.BASELINE_PROTOCOL
    df["loss"] = 1 - df["pool_anchor_recall"]
    return df.groupby(["doc_id", "protocol", "rule", "round"], as_index=False)[["loss", "consensus"]].mean()


def fig1_loss_by_round(pg: pd.DataFrame, out: Path):
    fig, axs = plt.subplots(3, 1, figsize=(COL_WIDTH_IN, 4.3), sharex=True)
    for ax, p in zip(axs, PROTOCOLS):
        for r in RULES:
            g = pg[(pg.protocol == p) & (pg.rule == r)].groupby("round")["loss"].mean()
            ax.plot(g.index, g.values, color=COLORS[r], marker=MARKERS[r], ms=3.2, lw=1.4, label=r)
        ax.set_title(p.replace("_", "-"), fontsize=8, loc="left", pad=2)
        ax.set_ylim(-0.03, 0.9)
        ax.set_ylabel("Mean loss L")
        ax.axhline(config.EPSILON, color="#777", lw=0.7, ls="--")          # tolerance line
        ax.text(config.N_ROUNDS + 0.05, config.EPSILON, "ε", va="center", fontsize=7, color="#555")
    axs[-1].set_xlabel("Gossip round")
    axs[0].legend(ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.55),
                  handlelength=1.6, columnspacing=0.8)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out / "fig1_loss_by_round.png", dpi=300)
    plt.close(fig)


def fig2_final_loss_per_page(last: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 2.3))
    rng = np.random.default_rng(1)            # small horizontal jitter so overlapping pages stay visible
    w = 0.25                                  # offset between the three protocol groups
    for i, r in enumerate(RULES):
        for k, p in enumerate(PROTOCOLS):
            v = last[(last.rule == r) & (last.protocol == p)]["loss"].values
            x = i + (k - 1) * w
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=7, marker=PROTO_MARKERS[p],
                       facecolor="none", edgecolor=PROTO_COLORS[p], lw=0.6,
                       label=p.replace("_", "-") if i == 0 else None)
            ax.plot([x - 0.09, x + 0.09], [np.median(v)] * 2, color="#111", lw=1.3)   # median bar
    ax.axhline(config.EPSILON, color="#777", lw=0.7, ls="--")
    ax.set_xticks(range(len(RULES)))
    ax.set_xticklabels([r.replace("_", "\n") for r in RULES], fontsize=7)
    ax.set_ylabel("Final-round loss L (per page)")
    ax.legend(fontsize=6.5, loc="upper right", handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(out / "fig2_final_loss_per_page.png", dpi=300)
    plt.close(fig)


def fig3_consensus_vs_loss(last: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 2.2))
    for r in RULES:
        g = last[last.rule == r]
        ax.scatter(g["consensus"], g["loss"], s=10, marker=MARKERS[r], color=COLORS[r],
                   edgecolor="white", lw=0.3, label=r)
    ax.axhline(config.EPSILON, color="#777", lw=0.7, ls="--")
    ax.set_xlabel("Consensus (mean pairwise cosine between agents)")
    ax.set_ylabel("Final-round loss L")
    ax.legend(fontsize=6.3, ncol=2, loc="center left")
    fig.tight_layout()
    fig.savefig(out / "fig3_consensus_vs_loss.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.RESULTS_DIR / "test.csv"))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pg = load(args.csv)
    last = pg[pg["round"] == pg["round"].max()]   # final round only
    fig1_loss_by_round(pg, out)
    fig2_final_loss_per_page(last, out)
    fig3_consensus_vs_loss(last, out)
    print(f"Saved 3 figures to {out}")


if __name__ == "__main__":
    main()
