"""Stage 6: feature importance, geography ablation, class profiles."""
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.tree import plot_tree

from . import config, models
from .preprocessing import feature_columns, get_xy

log = logging.getLogger(__name__)
TOP_N = 15


def _grouped_importance(model):
    """Impurity importance per encoded column; zipcode dummies summed back into one 'zipcode'."""
    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    imp.index = ["zipcode" if str(i).startswith("zipcode_") else i for i in imp.index]
    return imp.groupby(level=0).sum().sort_values(ascending=False)


def run(searches, train, test, fast=False):
    X_tr, y_tr = get_xy(train)
    X_te, y_te = get_xy(test)

    feature_importance(searches, X_te, y_te, fast)
    plot_tree_top(searches["Decision Tree"].best_estimator_)
    geo_ablation(searches, train, test, fast)
    class_profiles(train)


def feature_importance(searches, X_te, y_te, fast):
    imps = {}
    for name in ("Decision Tree", "Random Forest"):
        imp = _grouped_importance(searches[name].best_estimator_)
        imp.rename("importance").round(5).to_csv(config.TABLES_DIR / f"importance_{name.replace(' ', '_')}.csv")
        imps[name] = imp

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (name, imp) in zip(axes, imps.items()):
        imp.head(TOP_N)[::-1].plot.barh(ax=ax, color="steelblue")
        ax.set_title(f"{name} - impurity importance")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # impurity importance favours high-cardinality / continuous columns, so cross-check the
    # forest with permutation importance on the test set (works on the raw columns, zipcode included)
    rf = searches["Random Forest"].best_estimator_
    perm = permutation_importance(rf, X_te, y_te, scoring=config.SCORING,
                                  n_repeats=2 if fast else 5, random_state=config.RANDOM_STATE, n_jobs=-1)
    pi = pd.Series(perm.importances_mean, index=X_te.columns).sort_values(ascending=False)
    pi.rename("perm_importance_macro_f1").round(5).to_csv(config.TABLES_DIR / "importance_RF_permutation.csv")
    ax = pi.head(TOP_N)[::-1].plot.barh(figsize=(7, 5.5), color="darkorange")
    ax.set_title("Random Forest - permutation importance (test set)")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "feature_importance_permutation.png", dpi=150)
    plt.close()


def plot_tree_top(dt_model, depth=3):
    names = dt_model.named_steps["prep"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(dt_model.named_steps["clf"], max_depth=depth, feature_names=names,
              class_names=config.CLASS_NAMES, filled=True, fontsize=8, ax=ax, proportion=True)
    fig.savefig(config.FIG_DIR / "decision_tree_top.png", dpi=130)
    plt.close(fig)


def geo_ablation(searches, train, test, fast):
    """Re-tune each model without lat/long/zipcode and compare test macro-F1 to the full model."""
    X_te_full, y_te = get_xy(test, "full")
    X_te_ng, _ = get_xy(test, "no_geo")
    rows = []
    for name in models.MODEL_NAMES:
        full_f1 = f1_score(y_te, searches[name].best_estimator_.predict(X_te_full), average="macro")
        s = models.tune_model(name, train, "no_geo", fast=fast, light=True)
        ng_f1 = f1_score(y_te, s.best_estimator_.predict(X_te_ng), average="macro")
        rows.append({"model": name, "full_macro_f1": full_f1, "no_geo_macro_f1": ng_f1,
                     "drop": full_f1 - ng_f1, "no_geo_cv_macro_f1": s.best_score_})
    df = pd.DataFrame(rows).round(4)
    df.to_csv(config.TABLES_DIR / "geo_ablation.csv", index=False)
    ax = df.set_index("model")[["full_macro_f1", "no_geo_macro_f1"]].plot.bar(figsize=(7, 4.5), rot=0)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Effect of removing geographic variables")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "geo_ablation.png", dpi=150)
    plt.close()


def class_profiles(train):
    """Median of the main characteristics per price class (descriptive patterns, not causes)."""
    cols = ["sqft_living", "sqft_lot", "bedrooms", "bathrooms", "grade", "condition", "view",
            "house_age", "sqft_living15"]
    prof = train.groupby(config.TARGET)[cols].median()
    prof["waterfront_share"] = train.groupby(config.TARGET)["waterfront"].mean()
    prof["renovated_share"] = train.groupby(config.TARGET)["was_renovated"].mean()
    prof.index = config.CLASS_NAMES
    prof.round(3).to_csv(config.TABLES_DIR / "class_profiles.csv")
