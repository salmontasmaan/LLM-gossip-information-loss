"""make_figures.py - the four figures used in the IEEE paper.

Fig. 1  fig1_simulation_flow.png      flow of one gossip run (diagram; its numbers are read from config.py)
Fig. 2  fig2_loss_by_round.png        mean loss L by gossip round, one panel per protocol type
Fig. 3  fig3_final_loss_per_page.png  final-round loss L per page for every rule and protocol type (medians marked)
Fig. 4  fig4_consensus_vs_loss.png    final-round consensus between agents vs loss L

Loss L = 1 - pool_anchor_recall (share of the page's details that no agent holds any more).
Seeds are averaged first, so every point is one page.

Usage:  python make_figures.py                      (reads config.RESULTS_CSV, writes to results/figures/)
        python make_figures.py --csv results/other.csv --out results/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

import config

RULES = config.RULES
PROTOCOLS = config.PROTOCOLS
COLORS = {"lww": "#257de0", "llm_naive": "#f47230", "llm_anchor": "#00b894",
          "llm_repair": "#f2a600", "claim_union": "#ee7fac"}       # one fixed colour per rule
MARKERS = {"lww": "o", "llm_naive": "s", "llm_anchor": "^", "llm_repair": "D", "claim_union": "v"}
PROTO_MARKERS = {"push_pull": "o", "push": "^", "pull": "s"}
PROTO_COLORS = {"push_pull": "#1b64be", "push": "#6aabf1", "pull": "#0e3d7e"}
COL_WIDTH_IN = 3.45                           # one IEEE column is about 3.5 in wide

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 7.5,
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


def fig1_simulation_flow(out: Path):
    """Flow of one gossip run: page -> slices -> rounds of contacts and merges -> scores -> tests.
    Every number in the diagram is read from config.py."""
    n, rounds, seeds = config.N_AGENTS, config.N_ROUNDS, len(config.SEEDS)
    fig = plt.figure(figsize=(3.45, 4.78))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 139); ax.axis("off")
    EDGE, FILL, MERGE, END, LOOP, INNER = "#333333", "#eef4fc", "#fff1e6", "#f0f0f0", "#1b64be", "#5a9be8"
    X, W, CX = 15, 70, 50                       # every step box shares one x-position and width

    def box(y, h, title, lines=(), fill=FILL):
        ax.add_patch(FancyBboxPatch((X, y), W, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fill, ec=EDGE, lw=0.7))
        if not lines:
            ax.text(CX, y + h / 2, title, ha="center", va="center", fontsize=7.6, fontweight="bold")
            return
        ax.text(CX, y + h - 3.4, title, ha="center", va="center", fontsize=7.6, fontweight="bold")
        for k, s in enumerate(lines):
            ax.text(CX, y + h - 7.8 - 4.0 * k, s, ha="center", va="center", fontsize=6.7)

    def arrow(x1, y1, x2, y2, color=EDGE):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                     color=color, shrinkA=0, shrinkB=0))

    box(126.5, 11, "1. Source page (GOV.UK)", [f"≤ {config.MAX_DOC_WORDS} words, ≥ {config.MIN_SENTENCES} sentences, "
                                               f"≥ {config.MIN_ANCHORS} details"])
    arrow(CX, 126.5, CX, 122.5)
    box(111.5, 11, f"2. Split the page into {n} slices", [f"each agent starts with about 1/{n} of the page"])
    arrow(CX, 111.5, CX, 107.5)
    box(100, 7.5, "3. Score all notes (round 0)")
    arrow(CX, 100, CX, 95.5)

    # outer loop: rounds
    ax.add_patch(FancyBboxPatch((3, 30), 94, 65.5, boxstyle="round,pad=0,rounding_size=2", fc="none",
                                ec=LOOP, lw=0.9, ls=(0, (4, 2))))
    ax.text(6, 92, f"Repeat for rounds 1 to {rounds}", color=LOOP, fontsize=7, fontweight="bold", va="center")
    box(81, 7.5, "4. Shuffle the order of the agents")
    arrow(CX, 81, CX, 76.5)
    # inner loop: contacts
    ax.add_patch(FancyBboxPatch((9, 43), 82, 33.5, boxstyle="round,pad=0,rounding_size=2", fc="none",
                                ec=INNER, lw=0.8, ls=(0, (2, 2))))
    ax.text(12, 73.5, "For each agent i, in that order", color=LOOP, fontsize=6.8, style="italic", va="center")
    box(62, 7.5, "5. Pick one random peer j")
    arrow(CX, 62, CX, 59)
    box(45.5, 13.5, "6. Exchange and merge", ["push-pull: i and j both adopt the merged note",
                                               "push: only j merges    pull: only i merges"], fill=MERGE)
    ax.plot([X, 12, 12], [52, 52, 65.75], color=INNER, lw=0.8)          # next agent
    arrow(12, 65.75, X, 65.75, INNER)
    ax.text(10.4, 58.5, "next agent", color=INNER, fontsize=6, rotation=90, va="center", ha="center")
    arrow(CX, 45.5, CX, 40.5)
    box(33, 7.5, "7. Score all notes (end of round)")
    ax.plot([X + W, 92, 92], [36.75, 36.75, 84.75], color=LOOP, lw=0.8)   # next round
    arrow(92, 84.75, X + W, 84.75, LOOP)
    ax.text(94.4, 60, "next round", color=LOOP, fontsize=6.2, rotation=90, va="center", ha="center")

    arrow(CX, 30, CX, 26)
    box(11, 15, "8. Save final notes and metrics", ["loss L, per-agent loss, hallucination,",
                                                   "coverage, note length, consensus"])
    arrow(CX, 11, CX, 8.5)
    box(1, 7.5, f"9. Average {seeds} seeds → tests for RQ1–RQ3", fill=END)
    fig.savefig(out / "fig1_simulation_flow.png", dpi=300); plt.close(fig)


def fig2_loss_by_round(pg: pd.DataFrame, out: Path):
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
    fig.savefig(out / "fig2_loss_by_round.png", dpi=300)
    plt.close(fig)


def fig3_final_loss_per_page(last: pd.DataFrame, out: Path):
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
    fig.savefig(out / "fig3_final_loss_per_page.png", dpi=300)
    plt.close(fig)


def fig4_consensus_vs_loss(last: pd.DataFrame, out: Path):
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
    fig.savefig(out / "fig4_consensus_vs_loss.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.RESULTS_CSV))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pg = load(args.csv)
    last = pg[pg["round"] == pg["round"].max()]   # final round only
    fig1_simulation_flow(out)
    fig2_loss_by_round(pg, out)
    fig3_final_loss_per_page(last, out)
    fig4_consensus_vs_loss(last, out)
    print(f"Saved 4 figures to {out}")


if __name__ == "__main__":
    main()
