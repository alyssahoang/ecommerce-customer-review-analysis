"""Recompute the figures quoted in the README.

    python scripts/check_readme_figures.py
    python scripts/check_readme_figures.py --orders path/to/olist_orders_dataset.csv
    python scripts/check_readme_figures.py --embeddings path/to/embeddings_folder

--orders      adds the check against delivery records (file from the Olist dataset on Kaggle)
--embeddings  adds the k and seed checks (cached *_n36567_*_l2.npy files, a few minutes)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "phase3_multi"
MODELS = {"bertimbau": 768, "multilingual_minilm": 384, "openclip_text": 512}

args = argparse.ArgumentParser()
args.add_argument("--orders", type=Path)
args.add_argument("--embeddings", type=Path)
args = args.parse_args()

reviews = pd.read_csv(ROOT / "data" / "olist_order_reviews_dataset.csv").drop_duplicates("review_id")
has_text = reviews.review_comment_message.fillna("").str.strip() != ""
low = reviews.review_score <= 2
high = reviews.review_score >= 4
print(f"{len(reviews):,} reviews, {has_text.sum():,} with text")
print(f"negative share: all {low.mean():.1%}, with text {low[has_text].mean():.1%}, without text {low[~has_text].mean():.1%}")
print(f"share leaving text: negative {has_text[low].mean():.0%}, positive {has_text[high].mean():.0%}")

base = pd.read_parquet(LABELS / "multilingual_minilm" / "label_index.parquet")
neg = (base.sentiment_label == "negative").to_numpy()
print(f"\nmodelled {len(base):,} reviews, {neg.sum():,} negative ({neg.mean():.1%}), largest class {base.sentiment_label.value_counts(normalize=True).max():.1%}")


def two_most_negative(labels):
    t = pd.DataFrame({"c": labels, "n": neg}).groupby("c").n.agg(["size", "sum", "mean"]).sort_values("mean", ascending=False)
    return t["sum"][:2].sum() / neg.sum(), t["size"][:2].sum() / len(labels), t


for m in MODELS:
    labels = np.load(LABELS / m / "labels_kmeans.npy")
    a, b, t = two_most_negative(labels)
    s = adjusted_mutual_info_score(base.sentiment_label, labels)
    p = adjusted_mutual_info_score(base.topic_proxy, labels)
    print(f"{m}: two most negative clusters hold {a:.0%} of negatives in {b:.0%} of reviews (lift {a / b:.1f}); adjusted MI sentiment {s:.3f}, topic {p:.3f}")
    if m == "multilingual_minilm":
        print(t.assign(share_of_negatives=t["sum"] / neg.sum(), share_of_reviews=t["size"] / len(labels)).round(3).to_string())

if args.orders:
    cols = ["order_id", "order_delivered_customer_date", "order_estimated_delivery_date"]
    orders = pd.read_csv(args.orders, usecols=cols, parse_dates=cols[1:])
    d = base.merge(reviews, on="review_id").merge(orders, on="order_id", how="left")
    delivered = d.order_delivered_customer_date.dt.normalize()
    undelivered = delivered.isna() | (delivered > pd.to_datetime(d.review_creation_date))
    late = ~undelivered & (delivered > d.order_estimated_delivery_date)
    d["status"] = np.select([undelivered, late], ["not delivered", "late"], "on time")
    d["cluster"] = np.load(LABELS / "multilingual_minilm" / "labels_kmeans.npy")
    d["negative"] = d.sentiment_label == "negative"
    print("\ndelivery status on the day the review was requested")
    print("negative rate by status:", d.groupby("status").negative.mean().round(3).to_dict(), d.status.value_counts().to_dict())
    print("status of negative reviews:", d[d.negative].status.value_counts(normalize=True).round(3).to_dict())
    print(pd.crosstab(d.cluster, d.status, normalize="index").round(3).to_string())
    print("negative reviews only:")
    print(pd.crosstab(d[d.negative].cluster, d[d.negative].status, normalize="index").round(3).to_string())
    print("share of all undelivered orders by cluster:", d[d.status == "not delivered"].cluster.value_counts(normalize=True).round(3).to_dict())

if args.embeddings:
    print("\nMiniLM, two most negative clusters: share of negatives / share of reviews")
    X = np.load(args.embeddings / "multilingual_minilm_n36567_d384_l2.npy")
    seeds = [two_most_negative(KMeans(7, n_init=10, random_state=s).fit_predict(X))[0] for s in range(20)]
    print("k=7, 20 seeds:", sorted(round(float(v), 3) for v in seeds))
    for k in (4, 5, 6, 7, 8, 10):
        a, b, t = two_most_negative(KMeans(k, n_init=10, random_state=42).fit_predict(X))
        major = t[t["mean"] > 0.5]
        print(f"k={k}: two clusters {a:.0%} / {b:.0%}; majority-negative clusters {len(major)}, {major['sum'].sum() / neg.sum():.0%} / {major['size'].sum() / len(X):.0%}")
