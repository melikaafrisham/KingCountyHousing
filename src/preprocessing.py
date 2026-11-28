"""Stage 3: cleaning, target construction, split, and the sklearn preprocessor.

Order matters here:
  clean (no learning from data)  ->  split  ->  cutoffs from train only  ->  labels
Anything that *learns* (imputer, scaler, one-hot) is inside build_preprocessor()
so it gets fitted per CV fold by the pipeline.
"""
import logging
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

log = logging.getLogger(__name__)


def clean(raw):
    """Returns (clean_df, log_df). Only rule-based fixes, nothing fitted on the data."""
    df = raw.copy()
    steps = []

    def note(step, before, after, detail=""):
        steps.append({"step": step, "rows_before": before, "rows_after": after, "detail": detail})

    n = len(df)

    # 1. missing values (report per column, drop none unless there are some)
    miss = df.isna().sum()
    total_miss = int(miss.sum())
    note("missing values check", n, n,
         f"{total_miss} missing cells" if total_miss == 0 else miss[miss > 0].to_dict().__str__())
    if total_miss:
        # the pipeline imputes remaining gaps with the train median, so no rows dropped here
        log.warning("found missing values, they'll be imputed inside the pipeline")

    # 2. exact duplicate rows get removed
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    note("exact duplicate rows", before, len(df), f"{before - len(df)} removed")

    # 3. repeated ids are houses sold twice in the year - different dates/prices, so real sales
    rep = int(df[config.ID_COL].duplicated().sum())
    note("repeated ids", len(df), len(df), f"{rep} repeat sales kept (different sale, not a duplicate)")

    # 4. obvious typo: 33 bedrooms in a small house
    bad = (df["bedrooms"] >= config.BEDROOM_TYPO_MIN) & (df["sqft_living"] < config.BEDROOM_TYPO_MAX_SQFT)
    if bad.any():
        # most likely 3 bedrooms with an extra digit
        df.loc[bad, "bedrooms"] = (df.loc[bad, "bedrooms"] // 10).clip(lower=1)
    note("bedroom typo fix", len(df), len(df), f"{int(bad.sum())} row(s) corrected")

    # 5. zero bedrooms/bathrooms: rare but can be studios/odd records, so kept
    zero = int(((df["bedrooms"] == 0) | (df["bathrooms"] == 0)).sum())
    note("zero bed/bath rows", len(df), len(df), f"{zero} kept, flagged only")

    # 6. expensive houses are real -> price outliers are kept on purpose
    q1, q3 = df[config.PRICE_COL].quantile([0.25, 0.75])
    n_out = int((df[config.PRICE_COL] > q3 + 1.5 * (q3 - q1)).sum())
    note("price outliers (IQR rule)", len(df), len(df), f"{n_out} high-price rows kept (valid sales)")

    # 7. engineered columns (pure arithmetic on the row, no learning)
    df["house_age"] = (config.REFERENCE_YEAR - df["yr_built"]).clip(lower=0)
    df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)
    note("derived features", len(df), len(df), "house_age, was_renovated")

    return df, pd.DataFrame(steps)


def _make_labels(price, cutoffs):
    # right=True bins: price <= c1 -> 0, etc.
    return pd.Series(np.digitize(price, cutoffs, right=True), index=price.index)


def split_and_label(df):
    """Stratified 80/20 split, then price cutoffs from TRAIN only.

    Chicken-and-egg: to stratify we need classes, but classes need cutoffs from train.
    Way out: use whole-data quartiles *only* to decide which rows go where
    (a stratification helper, never a feature or a final label), split, and then
    recompute the real cutoffs on the training rows and relabel both sets with them.
    """
    helper_cuts = df[config.PRICE_COL].quantile(config.QUANTILES).values
    helper = _make_labels(df[config.PRICE_COL], helper_cuts)

    train_idx, test_idx = train_test_split(
        df.index, test_size=config.TEST_SIZE, stratify=helper,
        random_state=config.RANDOM_STATE,
    )
    train, test = df.loc[train_idx].copy(), df.loc[test_idx].copy()

    cutoffs = train[config.PRICE_COL].quantile(config.QUANTILES).values
    train[config.TARGET] = _make_labels(train[config.PRICE_COL], cutoffs)
    test[config.TARGET] = _make_labels(test[config.PRICE_COL], cutoffs)

    # class counts table for the report
    rows = []
    for name, part in (("train", train), ("test", test)):
        vc = part[config.TARGET].value_counts().sort_index()
        for k, c in vc.items():
            rows.append({"split": name, "class": config.CLASS_NAMES[k], "count": int(c),
                         "share": round(c / len(part), 4)})
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "split_class_counts.csv", index=False)
    pd.Series(cutoffs, index=["p25", "p50", "p75"], name="price_cutoff").to_csv(
        config.TABLES_DIR / "price_cutoffs.csv")
    return train, test, cutoffs


def feature_columns(feature_set="full"):
    fs = config.feature_sets()[feature_set]
    return fs["numeric"] + fs["binary"] + fs["categorical"]


def get_xy(part, feature_set="full"):
    return part[feature_columns(feature_set)], part[config.TARGET]


def build_preprocessor(scale, feature_set="full"):
    """ColumnTransformer to put at the front of a pipeline.

    scale=True  -> standardize numeric columns (KNN)
    scale=False -> leave them (trees / forest don't care)
    zipcode is one-hot encoded; unseen zipcodes in a fold are ignored, not an error.
    """
    fs = config.feature_sets()[feature_set]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    parts = [("num", Pipeline(num_steps), fs["numeric"]),
             ("bin", "passthrough", fs["binary"])]
    if fs["categorical"]:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), fs["categorical"]))
    return ColumnTransformer(parts, verbose_feature_names_out=False)
