"""
prepare_real_data.py  -  turns REAL public datasets you downloaded into the small files SYNERA's real-data hooks expect (data/real/).
Nothing is downloaded here: you pick and download the datasets (check each licence!), then:

  python prepare_real_data.py delivery  --csv food_delivery.csv --column "Time_taken(min)"
      -> data/real/delivery_times.csv   (generate_data.py then copies the SPREAD of real delivery times)
  python prepare_real_data.py complaints --csv reviews.csv --text-col text --label-col issue --map "late:late_delivery,spoiled:spoilage,missing:missing_item"
      -> data/real/complaints_real.csv  (python -m engine.nlp then reports accuracy on this REAL text, separately)
  python prepare_real_data.py products --csv products.csv --name-col title --category-col category --price-col price
      -> data/real/products.csv         (generate_data.py then uses real product names / prices for the SKU catalogue)

SYNERA categories for complaints: spoilage, late_delivery, missing_item, wrong_item, payment_issue, damaged_packaging, rider_behaviour
"""
import argparse
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "data", "real")
CATS = {"spoilage", "late_delivery", "missing_item", "wrong_item", "payment_issue", "damaged_packaging", "rider_behaviour"}


def delivery(a):
    df = pd.read_csv(a.csv)
    s = pd.to_numeric(df[a.column].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce").dropna()
    s = s[(s > 0) & (s < 240)]
    if len(s) < 500:
        sys.exit("only %d usable rows, need at least 500" % len(s))
    os.makedirs(REAL, exist_ok=True)
    pd.DataFrame({"minutes": s}).to_csv(os.path.join(REAL, "delivery_times.csv"), index=False)
    print("wrote %d rows, mean %.1f min, cv %.3f" % (len(s), s.mean(), s.std() / s.mean()))


def complaints(a):
    df = pd.read_csv(a.csv)
    mp = dict(x.split(":", 1) for x in a.map.split(","))
    bad = set(mp.values()) - CATS
    if bad:
        sys.exit("unknown SYNERA categories in --map: %s (allowed: %s)" % (sorted(bad), sorted(CATS)))
    out = pd.DataFrame({"text": df[a.text_col].astype(str), "label": df[a.label_col].astype(str).map(mp)}).dropna()
    out = out[out.text.str.len().between(3, 500)]
    if len(out) < 50:
        sys.exit("only %d rows survive the label mapping, need at least 50" % len(out))
    os.makedirs(REAL, exist_ok=True)
    out.to_csv(os.path.join(REAL, "complaints_real.csv"), index=False)
    print("wrote %d rows; label counts:\n%s" % (len(out), out.label.value_counts().to_string()))


def products(a):
    df = pd.read_csv(a.csv)
    cat = df[a.category_col].astype(str).str.lower().map(lambda c: next((k for k in ("frozen", "dairy", "bakery", "beverages", "snacks", "fruits_veg", "staples", "personal_care", "household") if k.split("_")[0] in re.sub(r"[^a-z]", " ", c)), "staples"))
    out = pd.DataFrame({"name": df[a.name_col].astype(str), "category": cat, "price_inr": pd.to_numeric(df[a.price_col], errors="coerce")}).dropna()
    if len(out) < 50:
        sys.exit("only %d usable rows" % len(out))
    os.makedirs(REAL, exist_ok=True)
    out.to_csv(os.path.join(REAL, "products.csv"), index=False)
    print("wrote %d products" % len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("delivery"); p.add_argument("--csv", required=True); p.add_argument("--column", required=True); p.set_defaults(fn=delivery)
    p = sub.add_parser("complaints"); p.add_argument("--csv", required=True); p.add_argument("--text-col", required=True); p.add_argument("--label-col", required=True); p.add_argument("--map", required=True); p.set_defaults(fn=complaints)
    p = sub.add_parser("products"); p.add_argument("--csv", required=True); p.add_argument("--name-col", required=True); p.add_argument("--category-col", required=True); p.add_argument("--price-col", required=True); p.set_defaults(fn=products)
    a = ap.parse_args()
    a.fn(a)
