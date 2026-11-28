import joblib
"""Stage 4: pipelines and hyperparameter search for the three required models.

Every model is a pipeline: preprocessor -> (optional SMOTE) -> classifier.
Because the searches run on the pipeline, imputing/scaling/encoding (and SMOTE)
are refitted inside every CV fold, so nothing leaks from the validation fold.
"""
import logging
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import build_preprocessor, get_xy

log = logging.getLogger(__name__)

MODEL_NAMES = ["Decision Tree", "KNN", "Random Forest"]

# Search spaces. "clf__" is the name of the classifier step in the pipeline.
GRIDS = {
    "Decision Tree": {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [5, 8, 10, 15, 20, None],
        "clf__min_samples_split": [2, 10, 30],
        "clf__min_samples_leaf": [1, 5, 10],
    },
    "KNN": {
        "clf__n_neighbors": [5, 11, 21, 31],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],               # manhattan vs euclidean
    },
    "Random Forest": {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [10, 20, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", 0.3, 0.5],
    },
}
# tiny versions, only for --fast smoke tests
FAST_GRIDS = {
    "Decision Tree": {"clf__max_depth": [5, 10], "clf__min_samples_leaf": [1, 5]},
    "KNN": {"clf__n_neighbors": [5, 15], "clf__weights": ["uniform", "distance"]},
    "Random Forest": {"clf__n_estimators": [30, 60], "clf__max_depth": [10, None]},
}
RF_ITER = 8        # random search budget for the forest (full grid would be 243 combos)
RF_ITER_LIGHT = 4  # used for the geo ablation re-tuning


def make_classifier(name):
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    if name == "KNN":
        # brute force is the fastest option on ~90 mixed features, and it avoids tree building
        return KNeighborsClassifier(algorithm="brute", n_jobs=1)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=1)
    raise ValueError(name)


def build_pipeline(name, feature_set="full", smote=False):
    steps = [("prep", build_preprocessor(scale=(name == "KNN"), feature_set=feature_set))]
    if smote:
        steps.append(("smote", SMOTE(random_state=config.RANDOM_STATE)))
    steps.append(("clf", make_classifier(name)))
    return Pipeline(steps)


def cv():
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def tune_model(name, train, feature_set="full", fast=False, light=False):
    """Grid search for DT/KNN, randomized search for the forest. 5-fold stratified CV, macro F1."""
    X, y = get_xy(train, feature_set)
    pipe = build_pipeline(name, feature_set)
    grid = (FAST_GRIDS if fast else GRIDS)[name]

    # verbose=1 prints one line per batch of fits so a long run shows it's still moving
    common = dict(scoring=config.SCORING, cv=cv(), n_jobs=-1, refit=True,
                  return_train_score=True, verbose=1)
    if name == "Random Forest":
        n_iter = 2 if fast else (RF_ITER_LIGHT if light else RF_ITER)
        search = RandomizedSearchCV(pipe, grid, n_iter=n_iter, random_state=config.RANDOM_STATE, **common)
    elif name == "KNN":
        # KNN train scores mean predicting every training row against the whole train set
        # for each of the 16 combos x 5 folds. That is what made this step crawl, so skip it.
        # evaluation.py still reads mean_train_score, so we fill that column with NaN below.
        common["return_train_score"] = False
        search = GridSearchCV(pipe, grid, **common)
    else:
        search = GridSearchCV(pipe, grid, **common)

    log.info("tuning %s on %d rows (%s)...", name, len(X), feature_set)
    search.fit(X, y)
    if name == "KNN":
        n = len(search.cv_results_["mean_test_score"])
        search.cv_results_["mean_train_score"] = np.full(n, np.nan)
    log.info("%s [%s]: best cv %s=%.4f  %s", name, feature_set, config.SCORING,
             search.best_score_, search.best_params_)
    return search


def tune_all(train, fast=False):
    """Tunes all three on the full feature set and writes the tuning tables."""
    searches = {}
    for n in MODEL_NAMES:
        searches[n] = tune_model(n, train, "full", fast)
        # save each tuned model right away, so a crash later doesn't lose it
        fname = n.replace(" ", "_").lower()
        joblib.dump(searches[n].best_estimator_, config.MODELS_DIR / f"{fname}.joblib")
        log.info("saved %s model to %s", n, config.MODELS_DIR / f"{fname}.joblib")

    space_rows, best_rows = [], []
    for n, s in searches.items():
        method = "RandomizedSearchCV" if n == "Random Forest" else "GridSearchCV"
        for p, vals in (FAST_GRIDS if fast else GRIDS)[n].items():
            space_rows.append({"model": n, "method": method, "parameter": p.replace("clf__", ""),
                               "values": str(vals)})
        for p, v in s.best_params_.items():
            best_rows.append({"model": n, "parameter": p.replace("clf__", ""), "selected": v,
                              "cv_macro_f1": round(s.best_score_, 4)})
        s.cv_results_df = pd.DataFrame(s.cv_results_)
        s.cv_results_df.to_csv(config.TABLES_DIR / f"cv_results_{n.replace(' ', '_')}.csv", index=False)

    pd.DataFrame(space_rows).to_csv(config.TABLES_DIR / "search_spaces.csv", index=False)
    pd.DataFrame(best_rows).to_csv(config.TABLES_DIR / "best_params.csv", index=False)
    return searches
