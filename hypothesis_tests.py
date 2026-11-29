"""hypothesis_tests.py - hypothesis tests for RQ1, RQ2 and RQ3 across the three gossip protocol types.

Loss L = 1 - pool_anchor_recall at the final round: the share of the source's verifiable details
(numbers, months, acronyms) that NO agent holds any more. Unit of analysis = one GOV.UK page
(seeds are averaged first), so each test sees one independent value per page.

All tests are rank-based, so none needs normality. The Wilcoxon signed-rank test drops pages that tie exactly
with the tested value and assumes the values (or paired differences) are roughly symmetric around their median.

RQ1  one-sample, one-sided Wilcoxon on EVERY (rule, protocol) combination:
         H0: median L <= EPSILON   vs  H1: median L > EPSILON            (Holm across all combinations)
RQ2  paired, one-sided Wilcoxon, candidate rule vs llm_naive WITHIN each protocol type:
         H0: median(L_naive - L_rule) <= 0   vs  H1: > 0                  (Holm across all rule x protocol pairs)
RQ3  for EACH rule, which protocol type loses least:
         Friedman test across the protocol types (pages as blocks)        (Holm across the rules)
         H0: loss is the same under every protocol type   vs  H1: it differs under at least one
         if significant: pairwise two-sided Wilcoxon between protocol types (Holm across the pairs);
         best = lowest mean rank / median loss, 'clearly best' only if significantly lower than every other type.

Usage:  python hypothesis_tests.py [--csv path] [--round N]"""
import argparse
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

import config

NAIVE = "llm_naive"                                        # the unguarded LLM merge = reference condition
CANDIDATES = ["llm_anchor", "llm_repair", "claim_union"]   # rules claimed to reduce loss (lww is a floor, not a candidate)


def holm(pvals: dict) -> dict:
    """Holm step-down adjustment. NaN p-values (undefined tests) are left out of the family."""
    valid = {k: p for k, p in pvals.items() if not np.isnan(p)}
    adj, running = {k: np.nan for k in pvals}, 0.0
    m = len(valid)
    for i, (k, p) in enumerate(sorted(valid.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (m - i) * p))      # enforce monotonic adjusted p-values
        adj[k] = running
    return adj


def bootstrap_median_ci(x, n_boot=5000, seed=0):
    """95% percentile-bootstrap confidence interval for the median."""
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return np.percentile(meds, [2.5, 97.5])


def signed_rank(x, mu: float, alternative: str) -> dict:
    """One-sample Wilcoxon signed-rank test of the median of x against mu.
    For a paired comparison pass the per-page differences and mu=0.
    alternative: 'greater' (median > mu), 'less' (median < mu) or 'two-sided'."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    diff = x - mu
    n_used = int(np.count_nonzero(diff))                   # pages that differ from mu (exact ties are dropped)
    tail = 2 if alternative == "two-sided" else 1
    out = {"n": n, "n_used": n_used, "median": float(np.median(x)) if n else np.nan,
           "ci_lo": np.nan, "ci_hi": np.nan, "W": np.nan, "p": np.nan,
           "min_p": min(1.0, tail * 0.5 ** n_used) if n_used else np.nan,   # smallest p this many pages can ever give
           "note": ""}
    if n >= 2:
        out["ci_lo"], out["ci_hi"] = bootstrap_median_ci(x)
    if n_used == 0:
        out["note"] = "every page equals the tested value; test undefined"
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # SciPy warns about small samples / ties; handled in notes
        res = wilcoxon(diff, alternative=alternative, zero_method="wilcox", method="auto")
    out["W"], out["p"] = float(res.statistic), float(res.pvalue)
    if n_used < n:
        out["note"] = f"{n - n_used} page(s) tied with the tested value and were dropped"
    return out


def verdict(p: float, reject_text: str, keep_text: str) -> str:
    if np.isnan(p):
        return "n/a"
    return reject_text if p < config.ALPHA else keep_text


def warn_if_underpowered(results: dict, label: str):
    """Holm needs the smallest p <= alpha/m for ANY rejection; a signed-rank test with n pages cannot go below min_p."""
    m = sum(not np.isnan(r["p"]) for r in results.values())
    best = min((r["min_p"] for r in results.values() if not np.isnan(r["min_p"])), default=np.nan)
    if m and not np.isnan(best) and best > config.ALPHA / m:
        print(f"  ! {label}: with this many pages the smallest possible p ({best:.4f}) is above alpha/m "
              f"({config.ALPHA / m:.4f}); no test can be rejected after Holm correction. Add more pages.")


def load_loss(csv_path: str, rnd) -> tuple[pd.DataFrame, int]:
    """Return a pages x (protocol, rule) table of final-round loss, averaged over seeds."""
    df = pd.read_csv(csv_path)
    if "variant" in df.columns:                            # file from the earlier ring/fanout version
        raise SystemExit("This CSV has a 'variant' column from the earlier multi-protocol version. "
                         "Re-run into a fresh results file so protocol definitions are not mixed.")
    if "protocol" not in df.columns:                       # single-protocol file = baseline runs
        df["protocol"] = config.BASELINE_PROTOCOL
    rnd = int(df["round"].max()) if rnd is None else int(rnd)
    df = df[df["round"] == rnd].copy()
    df["loss"] = 1.0 - df["pool_anchor_recall"]
    return df.groupby(["doc_id", "protocol", "rule"])["loss"].mean().unstack(["protocol", "rule"]), rnd


def fmt_ci(r: dict) -> str:
    return "n/a" if np.isnan(r["ci_lo"]) else f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"


def report(rows: list, test: str, results: dict, adj: dict, label_median: str, reject_text: str, eps=np.nan):
    """Print one family of (protocol, rule) tests and append its rows for the CSV."""
    for (protocol, rule), r in results.items():
        print(f"  {protocol:9s} {rule:12s} {label_median}={r['median']:+.3f} 95%CI {fmt_ci(r)} n={r['n']} "
              f"(used {r['n_used']}) W={r['W']:.1f} p={r['p']:.4g} p_holm={adj[(protocol, rule)]:.4g} -> "
              f"{verdict(adj[(protocol, rule)], reject_text, 'fail to reject H0')} {r['note']}")
        rows.append({"test": test, "protocol": protocol, "rule": rule, "eps": eps, **r,
                     "p_holm": adj[(protocol, rule)],
                     "decision": verdict(adj[(protocol, rule)], "reject H0", "fail to reject H0")})


def friedman_across_protocols(mat: pd.DataFrame) -> dict:
    """Friedman test over the columns (protocol types) of a pages x protocols loss matrix."""
    vals = mat.to_numpy()
    protos = [c[0] for c in mat.columns]
    ranks = np.apply_along_axis(rankdata, 1, vals)         # per page: rank 1 = lowest loss; ties share the average rank
    out = {"n": len(mat), "chi2": np.nan, "p": np.nan, "note": "",
           "mean_ranks": {p: float(ranks[:, i].mean()) for i, p in enumerate(protos)},
           "medians": {p: float(np.median(vals[:, i])) for i, p in enumerate(protos)}}
    if vals.shape[1] < 3:                                  # SciPy's Friedman test needs at least 3 groups
        out["note"] = "Friedman test needs at least 3 protocol types"
        return out
    if len(mat) < 2 or np.all(vals == vals[:, [0]]):       # every page has the same loss under every protocol type
        out["note"] = "identical loss under every protocol type; test undefined"
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = friedmanchisquare(*[vals[:, i] for i in range(vals.shape[1])])
    out["chi2"], out["p"] = float(res.statistic), float(res.pvalue)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.RESULTS_CSV))
    ap.add_argument("--round", type=int, default=None, help="round to test (default: last)")
    args = ap.parse_args()

    loss, rnd = load_loss(args.csv, args.round)
    eps, alpha = config.EPSILON, config.ALPHA
    protocols = [p for p in config.PROTOCOLS if p in set(loss.columns.get_level_values("protocol"))]
    rules = [r for r in config.RULES if r in set(loss.columns.get_level_values("rule"))]
    if NAIVE not in rules:
        raise SystemExit(f"{NAIVE} not in results (needed as the reference for RQ2)")
    combos = [(p, r) for p in protocols for r in rules if (p, r) in loss.columns]
    rows = []
    print(f"\nRound {rnd} | {len(loss)} pages | protocols: {', '.join(protocols)} | tolerable loss eps={eps} | alpha={alpha}")
    print("Median loss (reference):  " + ", ".join(f"{p}/{r}={loss[(p, r)].median():.3f}" for p, r in combos))

    # ------------------------------------------------------------------ RQ1
    print("\n=== RQ1: is loss above the tolerable level, for each rule under each protocol type? ===")
    print(f"H0: median loss <= {eps}   |   H1: median loss > {eps}   (one-sample, one-sided Wilcoxon signed-rank, "
          f"Holm-adjusted across {len(combos)} combinations)")
    res = {(p, r): signed_rank(loss[(p, r)].dropna(), eps, "greater") for p, r in combos}
    adj = holm({k: v["p"] for k, v in res.items()})
    report(rows, "RQ1", res, adj, "median", "reject H0 (loss exceeds tolerance)", eps)
    warn_if_underpowered(res, "RQ1")

    # ------------------------------------------------------------------ RQ2
    cand = [(p, r) for p in protocols for r in CANDIDATES if (p, r) in loss.columns and (p, NAIVE) in loss.columns]
    print("\n=== RQ2: does each rule reduce loss relative to the unguarded LLM merge, within each protocol type? ===")
    print("H0: median(L_naive - L_rule) <= 0   |   H1: median(L_naive - L_rule) > 0   "
          f"(paired, one-sided Wilcoxon signed-rank, Holm-adjusted across {len(cand)} combinations)")
    res = {(p, r): signed_rank((loss[(p, NAIVE)] - loss[(p, r)]).dropna(), 0.0, "greater") for p, r in cand}
    adj = holm({k: v["p"] for k, v in res.items()})
    report(rows, "RQ2", res, adj, "median reduction", "reject H0 (reduces loss)")
    warn_if_underpowered(res, "RQ2")

    # ------------------------------------------------------------------ RQ3
    print("\n=== RQ3: which gossip protocol type results in the least loss, for each rule? ===")
    print("H0: loss is the same under every protocol type   |   H1: it differs under at least one   "
          "(Friedman, pages as blocks, Holm-adjusted across rules; then pairwise two-sided Wilcoxon, Holm across pairs)")
    mats, stats = {}, {}
    for rule in rules:
        cols = [(p, rule) for p in protocols if (p, rule) in loss.columns]
        if len(cols) < 2:
            continue
        mats[rule] = loss[cols].dropna()                   # pages measured under every protocol type
        stats[rule] = friedman_across_protocols(mats[rule])
    if not mats:
        print("  needs at least two protocol types in the results file.")
    omni_p = holm({r: st["p"] for r, st in stats.items() if len(mats[r].columns) >= 3})
    for rule, mat in mats.items():
        st, k = stats[rule], len(mat.columns)
        ranks = ", ".join(f"{p}={v:.2f}" for p, v in st["mean_ranks"].items())
        meds = ", ".join(f"{p}={v:.3f}" for p, v in st["medians"].items())
        best = min(st["mean_ranks"].items(), key=lambda kv: kv[1])[0]
        print(f"\n  {rule}  (n={len(mat)} pages)")
        print(f"    mean rank (1 = least loss): {ranks}")
        print(f"    median loss: {meds}")
        sig = True                                         # with fewer than 3 protocol types there is no omnibus gate
        if k >= 3:
            sig = not np.isnan(omni_p[rule]) and omni_p[rule] < alpha
            print(f"    Friedman chi2={st['chi2']:.2f} p={st['p']:.4g} p_holm={omni_p[rule]:.4g} -> "
                  f"{verdict(omni_p[rule], 'reject H0 (protocol type matters)', 'fail to reject H0')} {st['note']}")
            rows.append({"test": "RQ3 omnibus", "rule": rule, "n": st["n"], "chi2": st["chi2"], "p": st["p"],
                         "p_holm": omni_p[rule], "mean_ranks": ranks, "medians": meds, "best": best,
                         "decision": verdict(omni_p[rule], "reject H0", "fail to reject H0"), "note": st["note"]})
        else:
            print("    only two protocol types: the pairwise test is run directly (no Friedman test)")
        if not sig:
            tied = sorted(p for p, v in st["mean_ranks"].items() if abs(v - min(st["mean_ranks"].values())) < 1e-9)
            if st["note"]:
                print("    every protocol type gives the same loss on every page, so there is nothing to compare")
            elif len(tied) > 1:
                print(f"    no significant difference between protocol types; mean ranks tie between {', '.join(tied)}")
            else:
                print(f"    no significant difference between protocol types; least loss by mean rank: {best} (descriptive only)")
            continue
        pairs = {(a, b): signed_rank((mat[(a, rule)] - mat[(b, rule)]).to_numpy(), 0.0, "two-sided")
                 for a, b in itertools.combinations([c[0] for c in mat.columns], 2)}
        padj = holm({k_: v["p"] for k_, v in pairs.items()})
        warn_if_underpowered(pairs, f"RQ3 pairwise ({rule})")
        for (a, b), r in pairs.items():
            lower = a if r["median"] < 0 else b if r["median"] > 0 else "neither"
            print(f"    {a} vs {b}: median diff (a-b)={r['median']:+.3f} W={r['W']:.1f} p={r['p']:.4g} "
                  f"p_holm={padj[(a, b)]:.4g} -> {verdict(padj[(a, b)], 'differ (lower loss: ' + lower + ')', 'no significant difference')} {r['note']}")
            rows.append({"test": "RQ3 pairwise", "rule": rule, "protocol": a, "protocol_b": b, **r,
                         "p_holm": padj[(a, b)], "decision": verdict(padj[(a, b)], "reject H0", "fail to reject H0")})
        clear = all(
            not np.isnan(padj[pr]) and padj[pr] < alpha and (pairs[pr]["median"] < 0) == (pr[0] == best)
            for pr in pairs if best in pr)
        print(f"    best: {best} ({'clearly best: significantly lower than every other type' if clear else 'lowest mean rank, but not significantly lower than every other type'})")

    out = config.RESULTS_DIR / "hypothesis_tests.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()