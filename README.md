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

- `config.py` – all settings
- `scrape.py` – downloads and cleans the GOV.UK pages
- `llm.py` – Ollama chat and embedding wrapper with a disk cache
- `metrics.py` – sentence splitting, detail (anchor) extraction and the scoring of one note
- `merge_rules.py` – the five merge rules and their prompts
- `gossip.py` – one gossip run over a fully connected network
- `run_experiment.py` – every (page × protocol × rule × seed) run
- `analyze.py` – descriptive tables
- `hypothesis_tests.py` – tests for RQ1–RQ3 (and the secondary and exploratory analyses)
- `check_sentences.py` – sentence-level fact check of a sample of final notes
- `make_figures.py` – the paper's figures
