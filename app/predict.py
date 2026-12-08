import os
import sys
import argparse
import numpy as np
import pandas as pd

from config import AISLE_MAP


def predict_aisle(product, clf, encoders, aisle_map=None):
    if aisle_map is None:
        aisle_map = AISLE_MAP

    if product in aisle_map:
        return aisle_map[product], 1.0, "lookup"

    X = encoders.transform_single(product)
    if X is None:
        return "Unknown", 0.0, "unknown"

    proba      = clf.predict_proba(X)[0]
    idx        = int(np.argmax(proba))
    confidence = float(proba[idx])
    aisle      = encoders.decode_aisle(idx)
    return aisle, round(confidence, 4), "model"


def batch_predict(products, clf, encoders, aisle_map=None):
    rows = []
    for product in products:
        aisle, conf, method = predict_aisle(
            product, clf, encoders, aisle_map
        )
        rows.append({"product": product, "aisle": aisle,
                     "confidence": conf, "method": method})
    return pd.DataFrame(rows)



if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    from train import load_model

    ap = argparse.ArgumentParser(description="Predict product aisle(s)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--product",  type=str, help="Single product name")
    grp.add_argument("--products", type=str, help="Comma-separated list of products")
    args = ap.parse_args()

    clf, encoders, _ = load_model()
    products = ([args.product] if args.product
                else [p.strip() for p in args.products.split(",")])

    df = batch_predict(products, clf, encoders, AISLE_MAP)
    print(df.to_string(index=False))