"""run_experiment.py - run every (document x protocol x rule x seed) gossip simulation and append results
to a CSV (and the agents' final notes to a notes file). Resumable: finished combinations are skipped on re-run.
Usage:  python run_experiment.py                                   (all three protocol types, all rules)
        python run_experiment.py --protocols push pull --rules lww llm_naive --out results/subset.csv
        (without --out, results are appended to config.RESULTS_CSV and the notes to config.RESULTS_NOTES)"""
import argparse
import json
import os

import pandas as pd
from tqdm import tqdm

import config
from gossip import run_gossip
from llm import OllamaLLM
from metrics import build_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.RESULTS_CSV))
    ap.add_argument("--rules", nargs="+", default=config.RULES, help="subset of merge rules to run")
    ap.add_argument("--protocols", nargs="+", default=config.PROTOCOLS, help="subset of protocol types to run")
    args = ap.parse_args()
    bad = [p for p in args.protocols if p not in config.PROTOCOLS]
    if bad:
        raise SystemExit(f"Unknown protocols {bad}. Choose from {config.PROTOCOLS}")

    docs = json.loads(config.DOCS_PATH.read_text(encoding="utf-8"))   # output of scrape.py
    llm = OllamaLLM()

    done = set()                              # (doc_id, protocol, rule, seed) combos already in the CSV
    try:
        prev = pd.read_csv(args.out)
        if "variant" in prev.columns:         # file from the earlier ring/fanout version
            raise SystemExit(f"{args.out} has a 'variant' column from the earlier multi-protocol version. "
                             "Use a fresh --out file (or delete it) so protocol definitions are not mixed.")
        if "protocol" not in prev.columns:    # file from the single-protocol version = baseline runs
            prev["protocol"] = config.BASELINE_PROTOCOL
        done = set(zip(prev.doc_id, prev.protocol, prev.rule, prev.seed))
    except FileNotFoundError:
        pass

    jobs = [(d, p, rule, seed) for d in docs for p in args.protocols for rule in args.rules for seed in config.SEEDS
            if (d["id"], p, rule, seed) not in done]
    sources = {}                              # cache ground-truth objects per document
    for doc, protocol, rule, seed in tqdm(jobs, desc="gossip runs"):
        if doc["id"] not in sources:
            sources[doc["id"]] = build_source(doc["sentences"], llm)
        rows, final_notes = run_gossip(doc["id"], doc["sentences"], sources[doc["id"]], rule, seed, llm, protocol)
        with open(config.notes_path_for(args.out), "a", encoding="utf-8") as f:    # save notes BEFORE marking the run done
            for agent, note in enumerate(final_notes):
                f.write(json.dumps({"doc_id": doc["id"], "protocol": protocol, "rule": rule, "seed": seed,
                                    "agent": agent, "note": note}, ensure_ascii=False) + "\n")
        pd.DataFrame(rows).to_csv(args.out, mode="a", index=False,
                                  header=not os.path.exists(args.out))   # header only for a new file


if __name__ == "__main__":
    main()