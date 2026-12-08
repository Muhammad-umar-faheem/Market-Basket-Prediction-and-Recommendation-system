import os
import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import accuracy_score

from config import (
    DATA_DIR, MODELS_DIR, DEFAULT_DATASET,
    AISLE_MAP, EXCLUDE_PRODUCTS,
    RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_RANDOM_STATE, TEST_SIZE,
    TRAIN_SAMPLE_ROWS, CLASSIFIER_PKL,
)
from preprocess import parse_product_cell, detect_columns


class RetailEncoders:
    def __init__(self):
        self.le_product = LabelEncoder()
        self.le_aisle   = LabelEncoder()

    def fit_transform(self, df: pd.DataFrame):
        X = self.le_product.fit_transform(df["product"]).reshape(-1, 1)
        y = self.le_aisle.fit_transform(df["aisle"])
        return X, y

    def transform_single(self, product):
        try:
            pe = self.le_product.transform([product])[0]
        except ValueError:
            return None
        return np.array([[pe]])

    def decode_aisle(self, idx: int) -> str:
        return self.le_aisle.inverse_transform([idx])[0]

    @property
    def aisle_classes(self):
        return list(self.le_aisle.classes_)


def build_feature_dataframe(filepath, aisle_map=None, max_rows=TRAIN_SAMPLE_ROWS,
                             col_map=None):
   
    if aisle_map is None:
        aisle_map = AISLE_MAP

    df_raw = pd.read_csv(filepath, nrows=max_rows)
    if col_map is None:
        col_map = detect_columns(df_raw)

    prod_col = col_map.get("product")

    rows = []
    for _, row in df_raw.iterrows():
        items = parse_product_cell(row[prod_col]) if prod_col else []
        for item in set(items):
            if item in aisle_map and item not in EXCLUDE_PRODUCTS:
                rows.append({
                    "product": item,
                    "aisle":   aisle_map[item],
                })
    return pd.DataFrame(rows)


def train(clf_df: pd.DataFrame, verbose=True, progress_cb=None):
  
    if clf_df.empty or len(clf_df) < 10:
        raise ValueError("Not enough labelled rows to train a classifier.")
    if clf_df["aisle"].nunique() < 2:
        raise ValueError("Only one aisle class — cannot train classifier.")

    encoders = RetailEncoders()
    X, y     = encoders.fit_transform(clf_df)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RF_RANDOM_STATE, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)

    if progress_cb: progress_cb(0.7)

    y_pred    = clf.predict(X_te)
    acc       = accuracy_score(y_te, y_pred)
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy", n_jobs=-1)

    feat_imp = {"product": float(clf.feature_importances_[0])}

    report = {
        "accuracy":            round(float(acc), 4),
        "cv_mean":             round(float(cv_scores.mean()), 4),
        "cv_std":              round(float(cv_scores.std()),  4),
        "cv_scores":           [round(float(s), 4) for s in cv_scores],
        "feature_importances": feat_imp,
        "aisle_classes":       encoders.aisle_classes,
        "n_classes":           len(encoders.aisle_classes),
        "train_samples":       int(len(X_tr)),
        "test_samples":        int(len(X_te)),
    }

    if verbose:
        print(f"  [train] Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
        print(f"  [train] CV mean  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    if progress_cb: progress_cb(1.0)
    return clf, encoders, report


def save_model(clf, encoders, report):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, CLASSIFIER_PKL)
    with open(path, "wb") as f:
        pickle.dump({"clf": clf, "encoders": encoders, "report": report}, f)
    print(f"  [train] Model saved → {path}")
    return path


def load_model():
    path = os.path.join(MODELS_DIR, CLASSIFIER_PKL)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No trained model found at {path}. Run train.py first.")
    with open(path, "rb") as f:
        b = pickle.load(f)
    return b["clf"], b["encoders"], b["report"]


def model_exists():
    return os.path.exists(os.path.join(MODELS_DIR, CLASSIFIER_PKL))


def run(dataset_path=None, max_rows=TRAIN_SAMPLE_ROWS, verbose=True):
    dataset = dataset_path or DEFAULT_DATASET

    if verbose:
        print(f"[train] Dataset  : {dataset}")
        print(f"[train] Max rows : {max_rows:,}")
        print("[train] Building feature matrix...")

    clf_df = build_feature_dataframe(dataset, max_rows=max_rows)
    if verbose:
        print(f"  {len(clf_df):,} rows | {clf_df['aisle'].nunique()} aisle classes")

    clf, encoders, report = train(clf_df, verbose=verbose)
    save_model(clf, encoders, report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train aisle classifier")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--rows",    default=TRAIN_SAMPLE_ROWS, type=int)
    args = ap.parse_args()
    run(dataset_path=args.dataset, max_rows=args.rows, verbose=True)