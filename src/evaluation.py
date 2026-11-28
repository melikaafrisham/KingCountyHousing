"""Stage 5: test-set metrics, confusion matrices, ROC/AUC, overfitting check, imbalance study."""
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import label_binarize

from . import config, models
from .preprocessing import get_xy

log = logging.getLogger(__name__)
LABELS = list(range(4))


def metric_row(y_true, y_pred):
    row = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        row.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    return row


def auc_values(y_true, proba):
    """One-vs-rest AUC. All three models give predict_proba, so ROC is valid for each."""
    y_bin = label_binarize(y_true, classes=LABELS)
    per_class = [roc_auc_score(y_bin[:, k], proba[:, k]) for k in LABELS]
    macro = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    weighted = roc_auc_score(y_true, proba, multi_class="ovr", average="weighted")
    return per_class, macro, weighted


def evaluate_all(searches, train, test):
    X_tr, y_tr = get_xy(train)
    X_te, y_te = get_xy(test)

    test_rows, gap_rows, cv_rows, auc_rows, class_rows = [], [], [], [], []
    roc_data = {}

    for name, s in searches.items():
        model = s.best_estimator_
        pred_te, pred_tr = model.predict(X_te), model.predict(X_tr)
        proba = model.predict_proba(X_te)

        m_te, m_tr = metric_row(y_te, pred_te), metric_row(y_tr, pred_tr)
        per_class_auc, auc_macro, auc_weighted = auc_values(y_te, proba)
        test_rows.append({"model": name, **m_te, "auc_macro_ovr": auc_macro, "auc_weighted_ovr": auc_weighted})

        # overfitting: train vs CV vs test
        i = s.best_index_
        gap_rows.append({
            "model": name,
            "train_macro_f1": m_tr["macro_f1"],
            "cv_train_fold_macro_f1": s.cv_results_["mean_train_score"][i],
            "cv_val_macro_f1": s.best_score_,
            "test_macro_f1": m_te["macro_f1"],
            "train_minus_test": m_tr["macro_f1"] - m_te["macro_f1"],
            "train_acc": m_tr["accuracy"], "test_acc": m_te["accuracy"],
        })
        cv_rows.append({"model": name, "cv_mean_macro_f1": s.best_score_,
                        "cv_std": s.cv_results_["std_test_score"][i]})
        auc_rows.append({"model": name, **{config.CLASS_NAMES[k]: per_class_auc[k] for k in LABELS},
                         "macro": auc_macro, "weighted": auc_weighted})

        # per-class precision/recall/f1: which price group is hardest?
        p, r, f, sup = precision_recall_fscore_support(y_te, pred_te, labels=LABELS, zero_division=0)
        for k in LABELS:
            class_rows.append({"model": name, "class": config.CLASS_NAMES[k], "precision": p[k],
                               "recall": r[k], "f1": f[k], "support": int(sup[k])})

        _plot_confusion(name, y_te, pred_te)
        roc_data[name] = proba

    _plot_roc(roc_data, y_te)

    out = config.TABLES_DIR
    results = pd.DataFrame(test_rows).round(4)
    results.to_csv(out / "test_metrics.csv", index=False)
    pd.DataFrame(gap_rows).round(4).to_csv(out / "train_vs_test.csv", index=False)
    pd.DataFrame(cv_rows).round(4).to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame(auc_rows).round(4).to_csv(out / "auc_per_class.csv", index=False)
    pd.DataFrame(class_rows).round(4).to_csv(out / "per_class_metrics.csv", index=False)
    _plot_model_comparison(results)
    log.info("\n%s", results.to_string(index=False))
    return results


def _plot_confusion(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    pd.DataFrame(cm, index=config.CLASS_NAMES, columns=config.CLASS_NAMES).to_csv(
        config.TABLES_DIR / f"confusion_{name.replace(' ', '_')}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, norm, title in zip(axes, [None, "true"], ["counts", "row-normalised (recall)"]):
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=LABELS, display_labels=config.CLASS_NAMES,
            normalize=norm, cmap="Blues", ax=ax, colorbar=False,
            values_format="d" if norm is None else ".2f")
        ax.set_title(f"{name} - {title}")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"confusion_{name.replace(' ', '_')}.png", dpi=150)
    plt.close(fig)


def _plot_roc(roc_data, y_true):
    y_bin = label_binarize(y_true, classes=LABELS)
    fig, axes = plt.subplots(1, len(roc_data), figsize=(5 * len(roc_data), 4.5), sharey=True)
    for ax, (name, proba) in zip(np.atleast_1d(axes), roc_data.items()):
        for k in LABELS:
            fpr, tpr, _ = roc_curve(y_bin[:, k], proba[:, k])
            ax.plot(fpr, tpr, label=f"{config.CLASS_NAMES[k]} (AUC {roc_auc_score(y_bin[:, k], proba[:, k]):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(f"{name} (one-vs-rest)")
        ax.set_xlabel("False positive rate")
        ax.legend(loc="lower right", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("True positive rate")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


def _plot_model_comparison(results):
    cols = ["accuracy", "macro_f1", "weighted_f1", "auc_macro_ovr"]
    ax = results.set_index("model")[cols].plot.bar(figsize=(8, 4.5), rot=0)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Test-set comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "model_comparison.png", dpi=150)
    plt.close()


# ---------------- class imbalance ----------------

def imbalance_study(searches, train, test, fast=False):
    """Baseline vs class_weight='balanced' vs SMOTE (inside the pipeline, so only on training folds).

    Reuses each model's already-tuned hyperparameters (no re-tuning), so differences come
    from the imbalance method only. KNN has no class_weight, so that row is skipped for it.
    Also writes the class distribution so the report can say whether imbalance is meaningful.
    """
    X_tr, y_tr = get_xy(train)
    X_te, y_te = get_xy(test)

    dist = y_tr.value_counts().sort_index()
    ratio = dist.max() / dist.min()
    pd.DataFrame({"class": config.CLASS_NAMES, "train_count": dist.values,
                  "share": (dist / dist.sum()).round(4).values}).to_csv(
        config.TABLES_DIR / "class_distribution_train.csv", index=False)
    log.info("majority/minority ratio = %.3f (close to 1 -> little real imbalance)", ratio)

    rows = []
    for name, s in searches.items():
        variants = {"baseline": dict(smote=False, weight=False),
                    "SMOTE": dict(smote=True, weight=False)}
        if name != "KNN":
            variants["class_weight"] = dict(smote=False, weight=True)

        for vname, v in variants.items():
            pipe = models.build_pipeline(name, "full", smote=v["smote"])
            pipe.set_params(**s.best_params_)
            if v["weight"]:
                pipe.set_params(clf__class_weight="balanced")

            cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=models.cv(), scoring=config.SCORING, n_jobs=-1).mean()
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            _, r, f, _ = precision_recall_fscore_support(y_te, pred, labels=LABELS, zero_division=0)
            row = {"model": name, "method": vname, "cv_macro_f1": cv_f1,
                   **metric_row(y_te, pred)}
            for k in LABELS:
                row[f"recall_{config.CLASS_NAMES[k]}"] = r[k]
            rows.append(row)
            log.info("%s / %s: macro-F1 %.4f", name, vname, row["macro_f1"])

    pd.DataFrame(rows).round(4).to_csv(config.TABLES_DIR / "imbalance_comparison.csv", index=False)
