import os
import ast
import argparse
import sys
import pandas as pd
from collections import Counter, defaultdict
from itertools import combinations

from config import (
    DATA_DIR, DEFAULT_DATASET, UPLOADED_DATASET_CSV,
    CHUNK_SIZE, MIN_PAIR_COUNT, TOP_N_RULES_PRODUCT,
    EXCLUDE_PRODUCTS, AISLE_MAP, COMPLEMENTARY_AISLES,
    PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV, AISLE_MAP_CSV,
    COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV,
)
_PRODUCT_ALIASES  = {"product","products","items","item","basket",
                     "transaction","purchased_items","product_list"}
_STORE_ALIASES    = {"store_type","store","store_name","shop_type","shop","retail_type"}
_SEASON_ALIASES   = {"season","quarter","period"}
_CUSTOMER_ALIASES = {"customer_category","customer_type","customer",
                     "segment","customer_segment"}


def detect_columns(df: pd.DataFrame) -> dict:
    cols_lower = {c.strip().lower(): c for c in df.columns}
    def match(aliases):
        for a in aliases:
            if a in cols_lower:
                return cols_lower[a]
        return None
    return {
        "product":           match(_PRODUCT_ALIASES),
        "store_type":        match(_STORE_ALIASES),
        "season":            match(_SEASON_ALIASES),
        "customer_category": match(_CUSTOMER_ALIASES),
    }


def validate_csv(df: pd.DataFrame):
    col_map = detect_columns(df)
    if col_map["product"] is None:
        return False, (
            "No product column found. "
            f"Detected columns: {list(df.columns)}. "
            "Rename your product column to 'Product' or 'Items'."
        ), col_map
    return True, "OK", col_map


def parse_product_cell(raw) -> list:
    if pd.isna(raw):
        return []
    raw = str(raw).strip()
    if raw.startswith("["):
        try:
            items = ast.literal_eval(raw)
            if isinstance(items, list):
                return [str(i).strip() for i in items
                        if str(i).strip() and str(i).strip() not in EXCLUDE_PRODUCTS]
        except Exception:
            pass
    parts = [p.strip().strip("\"'") for p in raw.split(",")]
    return list({p for p in parts if p and p not in EXCLUDE_PRODUCTS})

def mine_transactions(filepath: str, col_map: dict, progress_cb=None):
    prod_counts = Counter()
    pair_counts = Counter()
    total = 0

    prod_col  = col_map["product"]
    usecols   = [c for c in [prod_col] if c]

    for chunk in pd.read_csv(filepath, chunksize=CHUNK_SIZE, usecols=usecols,
                             low_memory=False):
        for raw in chunk[prod_col]:
            items = parse_product_cell(raw)
            if not items:
                continue
            total += 1
            items_sorted = sorted(set(items))
            for item in items_sorted:
                prod_counts[item] += 1
            for a, b in combinations(items_sorted, 2):
                pair_counts[(a, b)] += 1

        if progress_cb:
            progress_cb(total)

    return prod_counts, pair_counts, total



def build_and_save(prod_counts, pair_counts, total,
                   aisle_map=None, complementary=None):

    if aisle_map    is None: aisle_map    = AISLE_MAP
    if complementary is None: complementary = COMPLEMENTARY_AISLES
    os.makedirs(DATA_DIR, exist_ok=True)

    freq_rows = [{"product": p, "count": c,
                  "aisle": aisle_map.get(p, "General"),
                  "pct_transactions": round(c / total * 100, 4)}
                 for p, c in prod_counts.most_common()
                 if p not in EXCLUDE_PRODUCTS]
    freq_df = pd.DataFrame(freq_rows)
    freq_df.to_csv(_p(PRODUCT_FREQ_CSV), index=False)

    rule_rows = []
    for (p1, p2), count in pair_counts.items():
        if count < MIN_PAIR_COUNT:
            continue
        sup   = count / total
        c12   = sup / (prod_counts[p1] / total)
        c21   = sup / (prod_counts[p2] / total)
        lift  = sup / ((prod_counts[p1] / total) * (prod_counts[p2] / total))
        rule_rows.append({"antecedent": p1, "consequent": p2, "count": count,
                          "support": round(sup, 8), "confidence": round(c12, 6),
                          "lift": round(lift, 4)})
        rule_rows.append({"antecedent": p2, "consequent": p1, "count": count,
                          "support": round(sup, 8), "confidence": round(c21, 6),
                          "lift": round(lift, 4)})

    rules_df = (pd.DataFrame(rule_rows)
                .sort_values("lift", ascending=False)
                .groupby("antecedent")
                .head(TOP_N_RULES_PRODUCT)
                .reset_index(drop=True))
    rules_df.to_csv(_p(GLOBAL_RULES_CSV), index=False)

    pd.DataFrame([{"product": p, "aisle": a}
                  for p, a in aisle_map.items()
                  if p not in EXCLUDE_PRODUCTS]).to_csv(_p(AISLE_MAP_CSV), index=False)

    pd.DataFrame([{"aisle": a, "complementary_aisle": c}
                  for a, cs in complementary.items()
                  for c in cs]).to_csv(_p(COMPLEMENTARY_CSV), index=False)

    summary = {
        "total_transactions": total,
        "unique_products":    len(freq_rows),
        "total_rules":        len(rules_df),
        "aisles":             len(set(aisle_map.values())),
    }
    pd.DataFrame([{"metric": k, "value": v}
                  for k, v in summary.items()]).to_csv(_p(DATASET_SUMMARY_CSV), index=False)

    print(f"  [preprocess] Saved {len(freq_rows)} products, "
          f"{len(rules_df)} rules, {total:,} transactions")
    return summary


def save_uploaded_csv(raw_bytes: bytes):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(_p(UPLOADED_DATASET_CSV), "wb") as f:
        f.write(raw_bytes)


def _p(name): return os.path.join(DATA_DIR, name)

def run(dataset_path=None, verbose=True):
    dataset = dataset_path or DEFAULT_DATASET
    if not os.path.exists(dataset):
        raise FileNotFoundError(f"Dataset not found: {dataset}")

    if verbose:
        print(f"[preprocess] Dataset : {dataset}")
        print(f"[preprocess] Mining transactions in {CHUNK_SIZE:,}-row chunks...")

    sample = pd.read_csv(dataset, nrows=5)
    _, _, col_map = validate_csv(sample)
    if col_map["product"] is None:
        raise ValueError("No product column detected in dataset.")

    last = [0]
    def prog(n):
        if n - last[0] >= 100_000:
            if verbose: print(f"  {n:,} transactions processed...")
            last[0] = n

    prod_counts, pair_counts, total = mine_transactions(dataset, col_map, prog)
    if verbose:
        print(f"[preprocess] Total: {total:,} transactions, "
              f"{len(prod_counts)} products, {len(pair_counts):,} pairs")

    summary = build_and_save(prod_counts, pair_counts, total)
    if verbose:
        print(f"[preprocess] Done. Summary: {summary}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Preprocess retail transaction CSV")
    ap.add_argument("--dataset", default=None, help="Path to raw CSV")
    args = ap.parse_args()
    run(dataset_path=args.dataset, verbose=True)
