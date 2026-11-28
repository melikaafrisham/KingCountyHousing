"""Central settings. Everything other modules need to agree on lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "kc_house_data.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLES_DIR = OUT_DIR / "tables"
MODELS_DIR = OUT_DIR / "models"
ARTIFACTS_DIR = OUT_DIR / "artifacts"

# ---- experiment settings (from the spec) ----
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
# macro F1 gives every class equal weight, which is what we want when comparing
# how well each price group is handled (and it's safe if classes end up uneven)
SCORING = "f1_macro"

# ---- target ----
PRICE_COL = "price"
TARGET = "price_class"
QUANTILES = [0.25, 0.50, 0.75]
CLASS_NAMES = ["Low", "Lower-Mid", "Upper-Mid", "High"]

# ---- columns ----
ID_COL = "id"
DATE_COL = "date"
REFERENCE_YEAR = 2015          # data ends May 2015, used for house_age

# Plain numeric inputs (get scaled for KNN, left alone for trees)
NUMERIC_FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "sqft_above", "sqft_basement", "sqft_living15", "sqft_lot15",
    "house_age",
]
# Ordinal ratings: the order matters, so they stay as numbers
ORDINAL_FEATURES = ["view", "condition", "grade"]
# 0/1 flags
BINARY_FEATURES = ["waterfront", "was_renovated"]
# Geography. zipcode is a label, not a quantity -> one-hot
GEO_NUMERIC = ["lat", "long"]
GEO_CATEGORICAL = ["zipcode"]

# What is dropped on purpose (and why) - copied into the report's feature table
EXCLUDED = {
    "price": "used to build the target -> would be leakage",
    "id": "identifier, no meaning for prediction",
    "date": "sale date is not a property characteristic; month effect is tiny in a 1-year window",
    "yr_built": "replaced by house_age (same info, easier to read)",
    "yr_renovated": "replaced by was_renovated flag (0 means 'never', not year 0)",
}

# BEDROOMS typo check: one row has 33 bedrooms with a tiny living area
BEDROOM_TYPO_MIN = 30
BEDROOM_TYPO_MAX_SQFT = 4000


def feature_sets():
    """Column groups for the two feature sets (full, and without any geography)."""
    base = dict(
        numeric=NUMERIC_FEATURES + ORDINAL_FEATURES,
        binary=BINARY_FEATURES,
        categorical=[],
    )
    full = dict(
        numeric=base["numeric"] + GEO_NUMERIC,
        binary=BINARY_FEATURES,
        categorical=GEO_CATEGORICAL,
    )
    return {"full": full, "no_geo": base}


def make_dirs():
    for d in (FIG_DIR, TABLES_DIR, MODELS_DIR, ARTIFACTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
