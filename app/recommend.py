from collections import defaultdict
import pandas as pd

from config import AISLE_MAP, COMPLEMENTARY_AISLES, W_GLOBAL, W_COMPLEMENT, DEFAULT_TOP_N


def build_aisle_products(aisle_map: dict) -> dict:
    ap = defaultdict(list)
    for product, aisle in aisle_map.items():
        ap[aisle].append(product)
    return dict(ap)


def build_comp_dict(comp_df: pd.DataFrame) -> dict:
    d = defaultdict(list)
    for _, row in comp_df.iterrows():
        d[row["aisle"]].append(row["complementary_aisle"])
    return dict(d)


def get_recommendations(cart_items, rules_df, aisle_map,
                        comp_dict, aisle_products, top_n=DEFAULT_TOP_N):
    cart_set = set(cart_items)
    scores   = defaultdict(float)
    signals  = defaultdict(set)

    if not rules_df.empty:
        sub = rules_df[rules_df["antecedent"].isin(cart_items)]
        for _, row in sub.iterrows():
            cand = row["consequent"]
            if cand not in cart_set:
                scores[cand]  += row["confidence"] * W_GLOBAL
                signals[cand].add("co-purchase")

    for item in cart_items:
        item_aisle = aisle_map.get(item)
        if item_aisle:
            for comp in comp_dict.get(item_aisle, []):
                for prod in aisle_products.get(comp, []):
                    if prod not in cart_set:
                        scores[prod]  += W_COMPLEMENT
                        signals[prod].add("complementary-aisle")

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
    return [
        {
            "product": p,
            "score":   round(s, 4),
            "aisle":   aisle_map.get(p, "General"),
            "signals": ", ".join(sorted(signals[p])),
        }
        for p, s in ranked
        if p not in cart_set
    ]


def analyse_basket(cart_items, aisle_map):
    breakdown = defaultdict(list)
    for item in cart_items:
        breakdown[aisle_map.get(item, "Unknown")].append(item)
    return {
        "total_items":     len(cart_items),
        "aisles":          len(breakdown),
        "aisle_breakdown": dict(breakdown),
    }
