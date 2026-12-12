# LLM-gossip-information-loss

Measures how many verifiable details (numbers, month names, acronyms) of a GOV.UK guidance page survive when
LLM agents repeatedly merge and relay it through a gossip network, under five merge rules
(`lww`, `llm_naive`, `llm_anchor`, `llm_repair`, `claim_union`) and three protocol types (`push_pull`, `push`, `pull`).
Every setting (pages, model, agents, rounds, seeds, word budget, tolerance ε, α) is in `config.py`.

## Requirements

- Python packages: `requests`, `beautifulsoup4`, `ollama`, `numpy`, `pandas`, `scipy`, `matplotlib`, `tqdm`
- [Ollama](https://ollama.com) running locally, with the models named in `config.py`:
  `ollama pull llama3.2:3b` (`CHAT_MODEL`, also `JUDGE_MODEL`) and `ollama pull nomic-embed-text` (`EMBED_MODEL`)

## Running, in order

| Step | Command | Reads | Writes |
|---|---|---|---|
| 1 | `python scrape.py` | `config.SEED_URLS` | `data/docs.json` |
| 2 | `python run_experiment.py` | `data/docs.json` | `config.RESULTS_CSV` (`results/test.csv`), `config.RESULTS_NOTES` (`results/gossip_results_notes.jsonl`) |
| 3 | `python analyze.py` | results CSV and notes | `results/summary_final_round.csv`, `loss_by_protocol.csv`, `means_final_round.csv`, `final_round_per_page.csv`, `loss_by_round.csv`, `secondary_by_rule.csv` |
| 4 | `python hypothesis_tests.py` | results CSV | `results/hypothesis_tests.csv` |
| 5 | `python check_sentences.py` | notes, `data/docs.json` | `results/sentence_check.csv`, `sentence_check_summary.csv`, `sentence_check_summary_by_protocol.csv` |
| 6 | `python make_figures.py` | results CSV | `results/figures/fig1_simulation_flow.png` … `fig4_consensus_vs_loss.png` |

Every script reads `config.RESULTS_CSV` by default; pass `--csv <file>` to use another results file
(its notes are then expected at `<file stem>_notes.jsonl`, see `config.notes_path_for`).
`run_experiment.py` is resumable: finished (page, protocol, rule, seed) runs are skipped, and model calls are cached in
`data/llm_cache.sqlite`.

## Files

- `config.py` – all settings. Pages to scrape, Ollama models, number of agents, rounds, seeds, word budget, merge rules, protocol types, ε and α; change settings here only.
- `scrape.py` – downloads and cleans the GOV.UK pages. Keeps the main content, splits it into sentences, drops short fragments and duplicates, truncates each page to 350 words and saves the pages that have enough sentences and details to `data/docs.json`.
- `llm.py` – Ollama chat and embedding wrapper with a disk cache. Sends chat and embedding requests to the local Ollama server and stores every answer in `data/llm_cache.sqlite`, so repeated requests are answered from the cache and interrupted runs can resume.
- `metrics.py` – sentence splitting, detail (anchor) extraction and the scoring of one note. Finds the numbers, month names and acronyms in a text and scores a note against the source page (anchor recall and precision, sentence coverage, length); also computes consensus between agents' notes.
- `merge_rules.py` – the five merge rules and their prompts. Defines how each agent's first note is made and how two notes are merged under `lww`, `llm_naive`, `llm_anchor`, `llm_repair` and `claim_union`.
- `gossip.py` – one gossip run over a fully connected network. Splits a page across the agents, runs the rounds of random contacts under the chosen protocol type, and scores every note after each round, including the network-level loss.
- `run_experiment.py` – every (page × protocol × rule × seed) run. Writes one row per round to the results CSV and the agents' final notes to the notes file; skips runs that are already finished.
- `analyze.py` – descriptive tables. Summarizes the final round and every round per protocol type and rule (medians with confidence intervals, means, per-page values, secondary measures) into CSV files in `results/`.
- `hypothesis_tests.py` – tests for RQ1–RQ3 (and the exploratory analyses). Runs the Wilcoxon and Friedman tests with Holm correction, effect sizes and bootstrap intervals, and saves every test to `results/hypothesis_tests.csv`.
- `check_sentences.py` – sentence-level fact check of a sample of final notes. Asks a judge model whether each sentence is supported by the source page, flags details that are not on the page, and saves per-sentence verdicts and summaries.
- `make_figures.py` – the paper's figures. Draws the simulation-flow diagram from `config.py` and the loss and consensus plots from the results CSV into `results/figures/`.
