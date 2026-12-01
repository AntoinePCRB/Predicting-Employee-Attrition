from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OOF = ROOT / "oof"
PREDS = ROOT / "preds"
SUBS = ROOT / "submissions"

ID = "id"
TARGET = "attrition"
SEED = 42
N_FOLDS = 5

CAT_COLS = [
    "gender", "marital_status", "education_level", "department",
    "job_role", "work_mode", "uses_ai_tools_at_work",
]
