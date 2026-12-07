"""config.py - every tunable knob lives here so experiments are reproducible."""
from pathlib import Path                      # Path gives OS-independent file paths

ROOT = Path(__file__).parent                  # folder that contains this file
DATA_DIR = ROOT / "data"                      # where scraped docs + LLM cache live
RESULTS_DIR = ROOT / "results"                # where CSVs and figures are written
DATA_DIR.mkdir(exist_ok=True)                 # create the folders if they don't exist yet
RESULTS_DIR.mkdir(exist_ok=True)
DOCS_PATH = DATA_DIR / "docs.json"            # output of scrape.py, input of run_experiment.py
CACHE_PATH = DATA_DIR / "llm_cache.sqlite"    # disk cache so crashed runs can resume
RESULTS_CSV = RESULTS_DIR / "test.csv"       # one row per (doc, protocol, rule, seed, round); default input of every script
RESULTS_NOTES = RESULTS_DIR / "gossip_results_notes.jsonl"  # agents' final notes for the runs in RESULTS_CSV

# ---------------------------------------------------------------- scraping
SEED_URLS = [                                 # GOV.UK pages that are number/date heavy (easy to verify)
    "https://www.gov.uk/income-tax-rates",
    "https://www.gov.uk/national-minimum-wage-rates",
    "https://www.gov.uk/vat-rates",
    "https://www.gov.uk/child-benefit-rates",
    "https://www.gov.uk/new-state-pension/what-youll-get",
    "https://www.gov.uk/universal-credit/eligibility",
    "https://www.gov.uk/maternity-pay-leave/pay",
    "https://www.gov.uk/statutory-sick-pay",
    "https://www.gov.uk/council-tax-bands",
    "https://www.gov.uk/stamp-duty-land-tax/residential-property-rates",
    "https://www.gov.uk/capital-gains-tax/allowances",
    "https://www.gov.uk/marriage-allowance",
    "https://www.gov.uk/benefit-cap",
    "https://www.gov.uk/inheritance-tax",
    "https://www.gov.uk/carers-allowance",
    "https://www.gov.uk/pip/how-much-you-get",
    "https://www.gov.uk/attendance-allowance/how-much-you-get",
    "https://www.gov.uk/pension-credit/what-youll-get",
    "https://www.gov.uk/employment-allowance",
    "https://www.gov.uk/corporation-tax-rates",
    "https://www.gov.uk/national-insurance-rates-letters",
    "https://www.gov.uk/statutory-redundancy-pay",
]
USER_AGENT = "academic-gossip-llm-study/0.1 (contact: christian.tasmaan@binus.ac.id)"  # be identifiable + polite
REQUEST_DELAY_S = 1.5                         # pause between requests so we don't hammer the site
MAX_DOC_WORDS = 350                           # truncate docs so one note fits a small model's context
MIN_SENTENCES = 12                            # need enough sentences to split across agents
MIN_ANCHORS = 6                               # need enough numbers/dates/acronyms to measure loss
MIN_PAGES = 9                                 # fewest pages for RQ1 (one-sample Wilcoxon, Holm across 15 tests) to be able to reject
                                              # IF no page ties with the tested value (1/2^9 < 0.05/15); pages tied at zero are
                                              # dropped, so tests where many pages lose nothing need more (see hypothesis_tests.py)

# ------------------------------------------------------------------ ollama
OLLAMA_HOST = "http://localhost:11434"        # default Ollama server address
CHAT_MODEL = "llama3.2:3b"                    # any model you've `ollama pull`ed
EMBED_MODEL = "nomic-embed-text"              # embedding model for semantic metrics
TEMPERATURE = 0.3                             # low-but-nonzero: realistic yet fairly stable
MAX_NEW_TOKENS = 700                          # cap on generated tokens per call
KEEP_ALIVE = "60m"

# ------------------------------------------------------------------- gossip
N_AGENTS = 5                                  # number of nodes in the network
N_ROUNDS = 6                                  # gossip rounds (each agent initiates one exchange per round)
SEEDS = [0, 1]                                # independent repetitions (peer choice + LLM sampling)
MAX_NOTE_WORDS = 400                          # word budget stated in merge prompts
RULES = ["lww", "llm_naive", "llm_anchor", "llm_repair", "claim_union"]  # reconciliation rules to compare
COVERAGE_THRESHOLD = 0.80                     # cosine >= this => a source sentence counts as "covered"

# ------------------------------------------------------ gossip protocol types
# Three protocol types = three ways of exchanging notes when agent i contacts peer j (see gossip.py):
#   push_pull : both agents reconcile once and both adopt the merged note   (baseline)
#   push      : only the contacted peer j merges i's note
#   pull      : only the initiator i merges j's note
# All three run on a fully connected network with each agent contacting ONE random peer per round,
# so they make the same number of merges (model calls) per run.
PROTOCOLS = ["push_pull", "push", "pull"]
BASELINE_PROTOCOL = "push_pull"

# ------------------------------------------------------- hypothesis testing
EPSILON = 0.10                 # tolerable loss: up to 10% of the source's verifiable details may be lost
ALPHA = 0.05                   # significance level (Holm-adjusted where several tests are run together)

# ------------------------------------------------------ sentence-correctness check
JUDGE_MODEL = CHAT_MODEL    # fact-checking model; ideally larger than / different from CHAT_MODEL (`ollama pull` it first)
JUDGE_NOTES_PER_RULE = 6       # notes sampled per merge rule (6 x 5 rules = 30 notes)


def notes_path_for(csv_path) -> Path:
    """Notes file belonging to a results CSV. The default results file uses RESULTS_NOTES; any other CSV
    gets its notes saved next to it: results/other.csv -> results/other_notes.jsonl"""
    p = Path(csv_path)
    if p.resolve() == RESULTS_CSV.resolve():
        return RESULTS_NOTES
    return p.with_name(p.stem + "_notes.jsonl")