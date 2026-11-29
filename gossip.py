"""gossip.py - gossip simulation over a fully connected network of LLM agents.
Three protocol types (exchange styles) are supported: push_pull (baseline), push and pull."""
import random
import numpy as np

import config
from merge_rules import RULES
from metrics import evaluate_state, extract_anchors, consensus, split_sentences


def make_shards(sentences: list[str], n: int) -> list[list[str]]:
    """Split the document into n contiguous, near-equal slices (one per agent)."""
    base, extra = divmod(len(sentences), n)   # base size, plus 1 extra sentence for the first `extra` shards
    shards, start = [], 0
    for i in range(n):
        size = base + (1 if i < extra else 0)
        shards.append(sentences[start:start + size])
        start += size
    return shards


def exchange(protocol: str, i: int, j: int, states: list[str], merge_fn, ctx: dict):
    """One contact where agent i initiates with agent j.
    merge_fn(own, incoming): the first argument is always the agent doing the merging."""
    if protocol == "push_pull":               # both sides reconcile once and adopt the result
        merged = merge_fn(states[i], states[j], ctx)
        states[i] = states[j] = merged
    elif protocol == "push":                  # i sends its note; only j updates
        states[j] = merge_fn(states[j], states[i], ctx)
    elif protocol == "pull":                  # i fetches j's note; only i updates
        states[i] = merge_fn(states[i], states[j], ctx)
    else:
        raise ValueError(f"unknown protocol {protocol!r}; choose from {config.PROTOCOLS}")
    ctx["merges"] += 1                        # one merge call per contact, whatever the protocol


def run_gossip(doc_id: str, sentences: list[str], source: dict, rule: str, seed: int, llm,
               protocol: str = config.BASELINE_PROTOCOL):
    """Run one full simulation. Returns (rows, final_notes): one metrics row per round (round 0 = before gossip)
    and each agent's final note (needed by check_sentences.py)."""
    if protocol not in config.PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; choose from {config.PROTOCOLS}")
    init_fn, merge_fn = RULES[rule]
    rng = random.Random(seed)                 # controls peer selection -> reproducible runs
    n = config.N_AGENTS
    ctx = {"llm": llm, "seed": seed, "max_words": config.MAX_NOTE_WORDS,
           "fallbacks": 0, "repairs": 0, "merges": 0}   # counters are filled in by the merge rules / exchange()
    states = [init_fn(shard, ctx) for shard in make_shards(sentences, n)]  # each agent knows 1/n of the doc
    rows = []

    def snapshot(r: int):
        """Score every agent, average, and also compute network-level metrics."""
        unique = list(dict.fromkeys(states))              # identical notes (common under push_pull) are scored once
        to_embed = list(unique)                           # whole notes (doc_cosine, consensus) ...
        for s in unique:
            to_embed += split_sentences(s)                # ... and every sentence (coverage), in ONE embed request
        llm.embed(to_embed)                               # warms the caches; later embed calls are lookups
        scores = {s: evaluate_state(s, source, llm, config.COVERAGE_THRESHOLD) for s in unique}
        per_agent = [scores[s] for s in states]
        row = {k: float(np.mean([m[k] for m in per_agent])) for k in per_agent[0]}  # mean over agents
        pooled = set().union(*(extract_anchors(s) for s in states))   # anchors alive anywhere in network
        row["pool_anchor_recall"] = len(pooled & source["anchors"]) / len(source["anchors"])
        row["consensus"] = consensus(states, llm)
        row.update(doc_id=doc_id, protocol=protocol, rule=rule, seed=seed, round=r,
                   fallbacks=ctx["fallbacks"], repairs=ctx["repairs"], merges=ctx["merges"])
        rows.append(row)

    snapshot(0)                               # baseline: what each agent knows before any gossip
    for r in range(1, config.N_ROUNDS + 1):
        order = list(range(n))
        rng.shuffle(order)                    # random initiator order each round
        for i in order:
            j = rng.choice([k for k in range(n) if k != i])   # one random peer (not self): fully connected, fanout 1
            exchange(protocol, i, j, states, merge_fn, ctx)
        snapshot(r)
    return rows, list(states)