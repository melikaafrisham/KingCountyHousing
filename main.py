"""
King County house price classification - entry point.

Usage:
    python main.py                      # run everything, in order
    python main.py --stages eda         # just the EDA
    python main.py --stages train evaluate
    python main.py --fast               # tiny searches + 3000 rows, only to check nothing crashes

Stages (they match the six stages in the spec):
    prepare    clean data, build the 4 price classes, stratified 80/20 split   (stage 3)
    eda        tables + plots                                                   (stage 2)
    train      tune Decision Tree / KNN / Random Forest with 5-fold CV          (stage 4)
    evaluate   test metrics, confusion matrices, ROC/AUC, overfitting, imbalance (stage 5)
    interpret  feature importance, geo ablation, class profiles                 (stage 6)

Each stage saves what it makes into outputs/artifacts, so you can rerun one
stage without redoing the slow ones before it.
"""
import argparse
import logging
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import config
from src import data_loader, preprocessing, eda, models, evaluation, interpretation

log = logging.getLogger("main")

ALL_STAGES = ["prepare", "eda", "train", "evaluate", "interpret"]
ART = config.ARTIFACTS_DIR


# ---------- small helpers ----------

def save(obj, name):
    joblib.dump(obj, ART / f"{name}.joblib")


def load(name):
    path = ART / f"{name}.joblib"
    if not path.exists():
        sys.exit(f"Missing {path.name}. Run the earlier stage first (see --stages).")
    return joblib.load(path)


def record_environment():
    """Spec wants library versions + seed recorded, so just dump them to a text file."""
    lines = [
        f"python   {platform.python_version()}",
        f"pandas   {pd.__version__}",
        f"numpy    {np.__version__}",
        f"sklearn  {sklearn.__version__}",
        f"seed     {config.RANDOM_STATE}",
        f"test     {config.TEST_SIZE}",
        f"cv folds {config.CV_FOLDS}",
        f"scoring  {config.SCORING}",
    ]
    (config.TABLES_DIR / "environment.txt").write_text("\n".join(lines) + "\n")


# ---------- stages ----------

def stage_prepare(fast):
    raw = data_loader.load_raw()
    if fast:
        raw = raw.sample(3000, random_state=config.RANDOM_STATE).reset_index(drop=True)

    clean, cleaning_log = preprocessing.clean(raw)
    cleaning_log.to_csv(config.TABLES_DIR / "cleaning_log.csv", index=False)

    # the split also builds the target, using train prices only for the cutoffs
    train, test, cutoffs = preprocessing.split_and_label(clean)

    save({"raw": raw, "clean": clean, "train": train, "test": test, "cutoffs": cutoffs}, "data")
    log.info("train=%d test=%d cutoffs=%s", len(train), len(test), cutoffs)


def stage_eda():
    d = load("data")
    eda.run(d["raw"], d["clean"], d["train"], d["cutoffs"])


def stage_train(fast):
    d = load("data")
    fitted = models.tune_all(d["train"], fast=fast)
    save(fitted, "searches")


def stage_evaluate(fast):
    d, searches = load("data"), load("searches")
    results = evaluation.evaluate_all(searches, d["train"], d["test"])
    # imbalance check + before/after comparison (only really needed if classes are skewed)
    evaluation.imbalance_study(searches, d["train"], d["test"], fast=fast)
    save(results, "results")


def stage_interpret(fast):
    d, searches = load("data"), load("searches")
    interpretation.run(searches, d["train"], d["test"], fast=fast)


# ---------- cli ----------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", choices=ALL_STAGES + ["all"], default=["all"])
    p.add_argument("--fast", action="store_true", help="smoke-test mode (small sample, tiny grids)")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    stages = ALL_STAGES if "all" in args.stages else [s for s in ALL_STAGES if s in args.stages]
    config.make_dirs()
    record_environment()

    runners = {
        "prepare": lambda: stage_prepare(args.fast),
        "eda": stage_eda,
        "train": lambda: stage_train(args.fast),
        "evaluate": lambda: stage_evaluate(args.fast),
        "interpret": lambda: stage_interpret(args.fast),
    }
    for s in stages:
        t = time.time()
        log.info("=== %s ===", s)
        runners[s]()
        log.info("%s done in %.0fs", s, time.time() - t)


if __name__ == "__main__":
    main()
