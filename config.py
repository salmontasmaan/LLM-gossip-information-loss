from pathlib import Path                      

ROOT = Path(__file__).parent                  
DATA_DIR = ROOT / "data"                      
RESULTS_DIR = ROOT / "results"                
DATA_DIR.mkdir(exist_ok=True)                 
RESULTS_DIR.mkdir(exist_ok=True)
DOCS_PATH = DATA_DIR / "docs.json"            
CACHE_PATH = DATA_DIR / "llm_cache.sqlite"    
RESULTS_CSV = RESULTS_DIR / "test.csv"       
RESULTS_NOTES = RESULTS_DIR / "gossip_results_notes.jsonl"  

# Scraping
SEED_URLS = [                                 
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
USER_AGENT = "academic-gossip-llm-study/0.1 (contact: christian.tasmaan@binus.ac.id)"  
REQUEST_DELAY_S = 1.5                         
MAX_DOC_WORDS = 350                           
MIN_SENTENCES = 12                            
MIN_ANCHORS = 6                               
MIN_PAGES = 9                                

# Ollama
OLLAMA_HOST = "http://localhost:11434"        
CHAT_MODEL = "llama3.2:3b"                    
EMBED_MODEL = "nomic-embed-text"              
TEMPERATURE = 0.3
MAX_NEW_TOKENS = 700                          
KEEP_ALIVE = "60m"

# Gossip simulation
N_AGENTS = 5                                  
N_ROUNDS = 6                                  
SEEDS = [0, 1]                                
MAX_NOTE_WORDS = 400                          
RULES = ["lww", "llm_naive", "llm_anchor", "llm_repair", "claim_union"]  
COVERAGE_THRESHOLD = 0.80                     

# Gossip protocol types
#   push_pull : both agents reconcile once and both adopt the merged note (baseline)
#   push      : only the contacted peer j merges i's note
#   pull      : only the initiator i merges j's note

PROTOCOLS = ["push_pull", "push", "pull"]
BASELINE_PROTOCOL = "push_pull"

# Hypothesis testing
EPSILON = 0.10 # tolerable loss up to 10%
ALPHA = 0.05 # significance level

# Sentence-correctness check
JUDGE_MODEL = CHAT_MODEL # fact-checking model
JUDGE_NOTES_PER_RULE = 6 # notes sampled per merge rule (6 x 5 rules = 30 notes)


def notes_path_for(csv_path) -> Path:
    p = Path(csv_path)
    if p.resolve() == RESULTS_CSV.resolve():
        return RESULTS_NOTES
    return p.with_name(p.stem + "_notes.jsonl")