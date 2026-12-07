"""analyze.py - descriptive final-round summary tables for the results CSV, per protocol type and merge rule.
(The hypothesis tests are in hypothesis_tests.py.)

Tables written to results/:
  summary_final_round.csv   median [95% bootstrap CI] of every metric, per protocol type and rule
  loss_by_protocol.csv      median loss, rule x protocol type
  means_final_round.csv     MEANS per protocol type and rule (loss, per-agent loss, consensus, ...) and page counts
  final_round_per_page.csv  one row per page, protocol type and rule (seeds averaged)
  loss_by_round.csv         mean and max loss and mean consensus per round (the trajectories in the paper's figure)
  secondary_by_rule.csv     per rule: per-agent loss, hallucination raw and without prompt markers, coverage,
                            note length, share of runs over the word budget, repairs per merge, and the share of
                            notes containing each prompt marker ("CONFLICT", "NOTE")

per-agent loss = 1 - anchor_recall (the loss of one agent's own note, averaged over agents);
loss            = 1 - pool_anchor_recall (details that NO agent holds any more).
Usage:  python analyze.py [--csv path] [--notes path]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from metrics import extract_anchors

# words that come from the merge prompts, not from the source page; the acronym pattern in metrics.py counts them
# as hallucinated details, so hallucination is also reported without them:
#   CONFLICT - the llm_anchor prompt (SYS_ANCHOR in merge_rules.py, also used by llm_repair) asks the model to mark
#              contradictions with it
#   NOTE     - every LLM merge prompt labels its inputs "NOTE A:" and "NOTE B:" (_user_prompt in merge_rules.py),
#              and the model sometimes copies these labels into the merged note
PROMPT_MARKERS = {"CONFLICT", "NOTE"}

# loss is the primary outcome; the rest are secondary metrics reported without further testing
METRICS = ["loss", "hallucination", "anchor_recall", "coverage", "mean_best_sim", "consensus"]


def bootstrap_median_ci(x, n=5000, seed=0):
    """95% percentile-bootstrap confidence interval for the median."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    meds = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return np.percentile(meds, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.RESULTS_CSV))
    ap.add_argument("--notes", default=None, help="final notes file (default: config.notes_path_for(--csv))")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    if "variant" in df.columns:               # file from the earlier ring/fanout version
        raise SystemExit("This CSV has a 'variant' column from the earlier multi-protocol version. "
                         "Re-run into a fresh results file so protocol definitions are not mixed.")
    if "protocol" not in df.columns:          # single-protocol file = baseline runs
        df["protocol"] = config.BASELINE_PROTOCOL
    df["hallucination"] = 1 - df["anchor_precision"]       # share of anchors the note invented
    df["loss"] = 1 - df["pool_anchor_recall"]              # primary outcome: details lost from the whole network

    last = df[df["round"] == df["round"].max()]
    per_doc = last.groupby(["doc_id", "protocol", "rule"], as_index=False)[METRICS + ["merges"]].mean()   # seeds averaged
    protocols = [p for p in config.PROTOCOLS if p in set(per_doc.protocol)]
    rules = [r for r in config.RULES if r in set(per_doc.rule)]

    rows = []
    for p in protocols:
        for rule in rules:
            g = per_doc[(per_doc.protocol == p) & (per_doc.rule == rule)]
            if g.empty:
                continue
            row = {"protocol": p, "rule": rule, "n_docs": len(g), "merges": round(g["merges"].median())}
            for m in METRICS:
                lo, hi = bootstrap_median_ci(g[m])
                row[m] = f"{g[m].median():.3f} [{lo:.3f}, {hi:.3f}]"
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(config.RESULTS_DIR / "summary_final_round.csv", index=False)
    print("\nFinal-round summary (median [95% bootstrap CI], one value per page):\n")
    print(summary.to_string(index=False))

    # compact view for RQ3: median loss for every rule under every protocol type
    pivot = per_doc.pivot_table(index="rule", columns="protocol", values="loss", aggfunc="median")
    pivot = pivot.reindex(index=rules, columns=protocols)
    pivot.to_csv(config.RESULTS_DIR / "loss_by_protocol.csv")
    print("\nMedian loss by rule (rows) and protocol type (columns):\n")
    print(pivot.round(3).to_string())
    extra_descriptives(df, args)
    print(f"\nSaved tables to {config.RESULTS_DIR}")


def find_notes(csv_path: str, notes_arg):
    """Notes file saved by run_experiment.py for the results CSV (config.notes_path_for), or the one given."""
    p = Path(notes_arg) if notes_arg else config.notes_path_for(csv_path)
    return p if p.exists() else None


def extra_descriptives(df: pd.DataFrame, args):
    """Means, page counts, per-round trajectories and secondary measures (descriptive only, no tests)."""
    out = config.RESULTS_DIR
    eps = config.EPSILON
    df = df.copy()
    df["per_agent_loss"] = 1 - df["anchor_recall"]
    last = df[df["round"] == df["round"].max()].copy()
    cols = ["loss", "per_agent_loss", "consensus", "hallucination", "coverage", "n_words"]

    # ---- one row per page (seeds averaged), with the page title if data/docs.json is available
    per_page = last.groupby(["doc_id", "protocol", "rule"], as_index=False)[cols].mean()
    if config.DOCS_PATH.exists():
        titles = {d["id"]: d["title"] for d in json.loads(config.DOCS_PATH.read_text(encoding="utf-8"))}
        per_page.insert(1, "title", per_page["doc_id"].map(titles))
    per_page.to_csv(out / "final_round_per_page.csv", index=False)

    # ---- means and page counts per protocol type and rule
    rows = []
    for (p, r), g in per_page.groupby(["protocol", "rule"]):
        row = {"protocol": p, "rule": r, "n_pages": len(g)}
        row.update({f"mean_{c}": g[c].mean() for c in cols})
        row.update(pages_loss_above_eps=int((g["loss"] > eps).sum()), pages_loss_zero=int((g["loss"] == 0).sum()),
                   max_loss=g["loss"].max())
        rows.append(row)
    means = pd.DataFrame(rows)
    means["protocol"] = pd.Categorical(means["protocol"], config.PROTOCOLS)
    means["rule"] = pd.Categorical(means["rule"], config.RULES)
    means = means.sort_values(["rule", "protocol"])
    means.to_csv(out / "means_final_round.csv", index=False)
    print("\nFinal-round MEANS over pages (seeds averaged) and page counts:\n")
    print(means.round(3).to_string(index=False))

    # ---- loss and consensus by round (page means first, then mean / max over pages)
    by_page_round = df.groupby(["doc_id", "protocol", "rule", "round"], as_index=False)[["loss", "consensus"]].mean()
    by_round = by_page_round.groupby(["protocol", "rule", "round"]).agg(
        mean_loss=("loss", "mean"), max_loss=("loss", "max"), mean_consensus=("consensus", "mean")).reset_index()
    by_round.to_csv(out / "loss_by_round.csv", index=False)

    # ---- secondary measures per rule: mean over pages, protocol types and seeds (final round)
    last["over_budget"] = last["n_words"] > config.MAX_NOTE_WORDS        # mean final note longer than the word budget
    last["repairs_per_merge"] = last["repairs"] / last["merges"]
    notes_path = find_notes(args.csv, args.notes)
    if notes_path is not None:
        notes = pd.read_json(notes_path, lines=True)
        if "protocol" not in notes.columns:
            notes["protocol"] = config.BASELINE_PROTOCOL
        notes = notes.drop_duplicates(["doc_id", "protocol", "rule", "seed", "agent"], keep="last")

        def marker_share(note: str) -> float:
            a = extract_anchors(note)
            return len(a & PROMPT_MARKERS) / len(a) if a else 0.0

        notes["marker_share"] = notes["note"].apply(marker_share)
        for m in sorted(PROMPT_MARKERS):                  # share of notes in which the acronym pattern finds the marker
            notes[f"share_notes_with_{m}"] = notes["note"].apply(lambda s, m=m: m in extract_anchors(s))
        per_run = notes.groupby(["doc_id", "protocol", "rule", "seed"], as_index=False)["marker_share"].mean()
        last = last.merge(per_run, on=["doc_id", "protocol", "rule", "seed"], how="left")
        # hallucination is a mean over agents of (invented / all anchors); subtracting the mean marker share
        # leaves the mean share of invented anchors that are NOT prompt markers
        last["hallucination_wo_markers"] = last["hallucination"] - last["marker_share"]
        markers = notes.groupby("rule")[[f"share_notes_with_{m}" for m in sorted(PROMPT_MARKERS)]].mean()
    else:
        print("\n(no notes file found: hallucination without prompt markers is skipped)")
        last["hallucination_wo_markers"] = np.nan
        markers = pd.DataFrame(columns=[f"share_notes_with_{m}" for m in sorted(PROMPT_MARKERS)], dtype=float)
    sec = last.groupby("rule")[["per_agent_loss", "hallucination", "hallucination_wo_markers", "coverage",
                                "n_words", "over_budget", "repairs_per_merge"]].mean()
    sec = sec.join(markers).reindex([r for r in config.RULES if r in sec.index])
    sec.to_csv(out / "secondary_by_rule.csv")
    print("\nSecondary measures per rule (mean over pages, protocol types and seeds, final round):\n")
    print(sec.round(3).to_string())


if __name__ == "__main__":
    main()