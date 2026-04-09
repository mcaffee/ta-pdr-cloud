from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "snapshots"

DATA_FILE = DATA_DIR / "orders_simplified_sample.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

WORKSTEPS = [
    "calibration",
    "wheelmeasurement",
    "bodymeasurement",
    "dismounting",
    "bodyrepair",
    "assembly",
    "plasticrepair",
    "allTiresService",
    "cleaning",
    "paintingPreparation",
    "paintingSpraying",
    "paintingFinish",
    "hailrepair",
    "glas",
]

GENERIC_DEPARTMENTS = [
    "bodywork",
    "painting",
    "hail",
    "material",
    "paintmaterial",
    "others",
]

# Painting steps are highly correlated (0.87-0.97) and share a single
# classifier to decide whether painting is needed at all.
PAINTING_STEPS = ["paintingPreparation", "paintingSpraying", "paintingFinish"]

# Work steps that have fewer than this many positive samples in training
# will fall back to a median-based prediction instead of a learned regressor.
MIN_SAMPLES_FOR_REGRESSION = 25

# Rare car makes (fewer than this many orders) are grouped into "OTHER".
MIN_MAKE_COUNT = 10

TFIDF_MAX_FEATURES = 80
TFIDF_NGRAM_RANGE = (1, 2)

CLF_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 10,
    "random_state": RANDOM_STATE,
    "verbosity": -1,
}

REG_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 5,
    "random_state": RANDOM_STATE,
    "verbosity": -1,
}
