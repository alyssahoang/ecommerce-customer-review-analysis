"""Draw the README chart (light and dark versions) as SVG.

    python scripts/make_charts.py                                      redraw from the saved counts
    python scripts/make_charts.py --orders path/to/olist_orders_dataset.csv   recompute the counts first
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
COUNTS = ROOT / "artifacts" / "readme" / "negative_reviews_by_group.csv"

# Short names written after reading each group's most common words and example reviews
NAMES = {
    2: "Not arrived or still unresolved",
    3: "Wrong, incomplete, damaged or poor",
    0: "Comments on delivery time",
    4: "Comments on the store",
    6: "Praise for arriving early",
    5: "General praise",
    1: "Praise for product quality",
}
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e6e6e6", a="#257de0", b="#f47230"),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#30363d", a="#338ced", b="#e76624"),
}
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def compute(orders_path):
    import numpy as np

    base = pd.read_parquet(ROOT / "data" / "phase3_multi" / "multilingual_minilm" / "label_index.parquet")
    base["group"] = np.load(ROOT / "data" / "phase3_multi" / "multilingual_minilm" / "labels_kmeans.npy")
    reviews = pd.read_csv(ROOT / "data" / "olist_order_reviews_dataset.csv").drop_duplicates("review_id")
    orders = pd.read_csv(orders_path, usecols=["order_id", "order_delivered_customer_date"], parse_dates=["order_delivered_customer_date"])
    d = base.merge(reviews, on="review_id").merge(orders, on="order_id", how="left")
    d = d[d.sentiment_label == "negative"]
    day = d.order_delivered_customer_date.dt.normalize()
    d["status"] = np.where(day.isna() | (day > pd.to_datetime(d.review_creation_date)), "not_delivered", "delivered")
    out = pd.crosstab(d.group, d.status)[["not_delivered", "delivered"]].reset_index()
    out.insert(1, "name", out.group.map(NAMES))
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(COUNTS, index=False, lineterminator="\n")


def draw(t, c):
    W, left, right, top, row, bar = 960, 290, 130, 128, 40, 22
    c = c.assign(total=c.not_delivered + c.delivered).sort_values("total", ascending=False).reset_index(drop=True)
    everyone, ticks = c.total.sum(), range(0, 6001, 1000)
    x = lambda v: left + v / 6000 * (W - left - right)
    H = top + row * len(c) + 46
    share = c.total[:2].sum() / everyone
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" role="img">',
         f'<title>Two of seven groups contain {share:.0%} of negative reviews</title>',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
         f'<text x="24" y="38" font-size="22" font-weight="600" fill="{t["ink"]}">Two of seven groups contain {share:.0%} of negative reviews</text>',
         f'<text x="24" y="62" font-size="15" fill="{t["soft"]}">Negative reviews in each group, by delivery status on the day the review was requested</text>']
    for px, key, label in ((24, "a", "Order not delivered yet"), (236, "b", "Order delivered")):
        o += [f'<rect x="{px}" y="83" width="13" height="13" rx="3" fill="{t[key]}"/>',
              f'<text x="{px + 21}" y="95" font-size="14" fill="{t["ink"]}">{label}</text>']
    base = top + row * len(c)
    for v in ticks:
        o += [f'<line x1="{x(v):.1f}" y1="{top - 6}" x2="{x(v):.1f}" y2="{base}" stroke="{t["grid"]}"/>',
              f'<text x="{x(v):.1f}" y="{base + 22}" font-size="13" text-anchor="middle" fill="{t["soft"]}">{v:,}</text>']
    for i, r in c.iterrows():
        y, hero = top + i * row + (row - bar) / 2, i < 2
        o.append(f'<text x="{left - 14}" y="{y + 16:.1f}" font-size="15" text-anchor="end" font-weight="{600 if hero else 400}" fill="{t["ink"] if hero else t["soft"]}">{r["name"]}</text>')
        m, e = x(r.not_delivered), x(r.total)
        o.append(f'<rect x="{left}" y="{y}" width="{max(m - left - 1, 0):.1f}" height="{bar}" fill="{t["a"]}"/>')
        s, q = m + 1, min(4, max(e - m - 1, 0))
        o.append(f'<path d="M{s:.1f},{y} H{e - q:.1f} Q{e:.1f},{y} {e:.1f},{y + q} V{y + bar - q} Q{e:.1f},{y + bar} {e - q:.1f},{y + bar} H{s:.1f} Z" fill="{t["b"]}"/>')
        o.append(f'<text x="{e + 10:.1f}" y="{y + 16:.1f}" font-size="15" stroke="{t["bg"]}" stroke-width="5" paint-order="stroke" font-weight="{600 if hero else 400}" fill="{t["ink"] if hero else t["soft"]}">{r.total:,} ({r.total / everyone:.0%})</text>')
    o.append(f'<line x1="{left}" y1="{top - 6}" x2="{left}" y2="{base}" stroke="{t["soft"]}"/></svg>')
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--orders", type=Path)
    a = p.parse_args()
    if a.orders:
        compute(a.orders)
    counts = pd.read_csv(COUNTS)
    for name, theme in THEMES.items():
        (ROOT / "assets" / f"negative-reviews-by-group-{name}.svg").write_text(draw(theme, counts), encoding="utf8", newline="\n")
    print(counts.to_string(index=False))
