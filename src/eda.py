"""Stage 2: structure, descriptive stats, distributions, relationships, outliers, class balance."""
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config

log = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")

KEY_NUMERIC = ["sqft_living", "sqft_lot", "bedrooms", "bathrooms", "floors", "grade",
               "condition", "view", "house_age", "sqft_living15"]


def _save(name):
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / name, dpi=150)
    plt.close()


def run(raw, clean, train, cutoffs):
    T = config.TABLES_DIR
    structure(raw)
    descriptive(raw, clean, T)
    price_distribution(raw)
    outliers(clean, T)
    class_balance(train, cutoffs)
    relationships(clean, train, T)
    geography(clean, train, T)


def structure(raw):
    """Type of every column as pandas sees it, plus what it really is."""
    kind = {"id": "identifier", "date": "date", "price": "numeric (target source)", "zipcode": "categorical (nominal)",
            "waterfront": "binary", "view": "ordinal (0-4)", "condition": "ordinal (1-5)",
            "grade": "ordinal (1-13)", "lat": "numeric (coordinate)", "long": "numeric (coordinate)",
            "yr_built": "numeric (year)", "yr_renovated": "numeric (year, 0 = never)"}
    df = pd.DataFrame({"pandas_dtype": raw.dtypes.astype(str),
                       "role": [kind.get(c, "numeric") for c in raw.columns],
                       "n_unique": raw.nunique(), "n_missing": raw.isna().sum()})
    df.to_csv(config.TABLES_DIR / "variable_types.csv")
    log.info("raw shape %s", raw.shape)


def descriptive(raw, clean, T):
    num = clean.select_dtypes("number")
    d = num.describe().T
    d["median"] = num.median()
    d.round(3).to_csv(T / "descriptive_stats.csv")

    # frequency tables for the categorical / ordinal columns
    rows = []
    for c in ["waterfront", "view", "condition", "grade", "was_renovated"]:
        vc = clean[c].value_counts().sort_index()
        for k, v in vc.items():
            rows.append({"variable": c, "value": k, "count": int(v), "share": round(v / len(clean), 4)})
    pd.DataFrame(rows).to_csv(T / "categorical_frequencies.csv", index=False)

    zc = clean["zipcode"].value_counts()
    zc.head(10).rename("count").to_csv(T / "zipcode_top10.csv")
    log.info("%d distinct zipcodes", zc.size)


def price_distribution(raw):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(raw["price"], bins=80, color="steelblue")
    axes[0].set_title("Sale price (heavily right-skewed)")
    axes[0].set_xlabel("price ($)")
    axes[1].hist(np.log10(raw["price"]), bins=80, color="seagreen")
    axes[1].set_title("log10(price)")
    _save("price_distribution.png")


def outliers(clean, T):
    cols = ["price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "sqft_basement",
            "sqft_living15", "sqft_lot15", "house_age"]
    rows = []
    for c in cols:
        q1, q3 = clean[c].quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((clean[c] < lo) | (clean[c] > hi)).sum())
        rows.append({"variable": c, "lower_fence": round(lo, 2), "upper_fence": round(hi, 2),
                     "n_outliers": n, "share": round(n / len(clean), 4), "max": clean[c].max()})
    pd.DataFrame(rows).to_csv(T / "outliers_iqr.csv", index=False)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), ["price", "sqft_living", "sqft_lot", "bedrooms",
                                    "bathrooms", "sqft_basement", "sqft_living15", "house_age"]):
        sns.boxplot(y=clean[c], ax=ax, color="lightsteelblue")
        ax.set_title(c)
        ax.set_ylabel("")
    _save("boxplots_outliers.png")


def class_balance(train, cutoffs):
    vc = train[config.TARGET].value_counts().sort_index()
    labels = [f"{n}\n{lo}" for n, lo in zip(config.CLASS_NAMES, [
        f"<= ${cutoffs[0]:,.0f}", f"<= ${cutoffs[1]:,.0f}", f"<= ${cutoffs[2]:,.0f}", f"> ${cutoffs[2]:,.0f}"])]
    ax = plt.figure(figsize=(8, 4.5)).gca()
    ax.bar(labels, vc.values, color=sns.color_palette("viridis", 4))
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v} ({v / vc.sum():.1%})", ha="center", va="bottom")
    ax.set_title("Training-set class distribution")
    _save("class_distribution.png")


def relationships(clean, train, T):
    # correlation with price + heatmap (numeric only, ids and zipcode not included)
    cols = [c for c in KEY_NUMERIC + ["sqft_above", "sqft_basement", "sqft_lot15", "lat", "long",
                                      "waterfront", "price"] if c in clean.columns]
    corr = clean[cols].corr()
    corr["price"].drop("price").sort_values(ascending=False).round(3).rename("corr_with_price").to_csv(
        T / "corr_with_price.csv")
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
    plt.title("Correlation matrix")
    _save("correlation_heatmap.png")

    # key features by price class (train only)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, c in zip(axes.ravel(), ["sqft_living", "grade", "bathrooms", "sqft_living15",
                                    "house_age", "bedrooms", "view", "condition"]):
        sns.boxplot(x=train[config.TARGET].map(dict(enumerate(config.CLASS_NAMES))), y=train[c],
                    order=config.CLASS_NAMES, ax=ax, showfliers=False, palette="viridis", hue=None)
        ax.set_xlabel("")
        ax.set_title(c)
        ax.tick_params(axis="x", rotation=25)
    _save("features_by_class.png")

    # living area vs price on a log scale
    plt.figure(figsize=(7, 5))
    plt.scatter(clean["sqft_living"], clean["price"], s=3, alpha=0.3)
    plt.yscale("log")
    plt.xlabel("sqft_living")
    plt.ylabel("price (log scale)")
    plt.title("Living area vs price")
    _save("sqft_vs_price.png")


def geography(clean, train, T):
    zmed = clean.groupby("zipcode")["price"].agg(["median", "count"]).sort_values("median", ascending=False)
    zmed.round(0).to_csv(T / "zipcode_median_price.csv")

    # map-like scatter: coordinates coloured by price class
    plt.figure(figsize=(8, 7))
    sc = plt.scatter(train["long"], train["lat"], c=train[config.TARGET], cmap="viridis", s=3, alpha=0.6)
    plt.colorbar(sc, ticks=range(4)).ax.set_yticklabels(config.CLASS_NAMES)
    plt.xlabel("longitude")
    plt.ylabel("latitude")
    plt.title("Training sales by price class")
    _save("geo_scatter.png")

    top = zmed.head(15)["median"][::-1]
    ax = top.plot.barh(figsize=(7, 5.5), color="indianred")
    ax.set_xlabel("median price ($)")
    ax.set_title("15 most expensive zipcodes (median)")
    _save("zipcode_median_price.png")
