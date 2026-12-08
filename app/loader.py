# loader.py Loads all processed CSVs + trained model into one dict.

import os
import pandas as pd

from config import (
    DATA_DIR, MODELS_DIR,
    PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV, AISLE_MAP_CSV,
    COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV, CLASSIFIER_PKL,
)
from train   import load_model, model_exists
from recommend import build_aisle_products, build_comp_dict


def _p(name):
    return os.path.join(DATA_DIR, name)


def data_ready() -> bool:
    required_csvs = [
        PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV, AISLE_MAP_CSV,
        COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV,
    ]
    return all(os.path.exists(_p(f)) for f in required_csvs) and model_exists()


def load_all() -> dict:
    d = {}

    d["freq_df"]    = pd.read_csv(_p(PRODUCT_FREQ_CSV))
    d["rules_df"]   = pd.read_csv(_p(GLOBAL_RULES_CSV))
    d["aisle_df"]   = pd.read_csv(_p(AISLE_MAP_CSV))
    d["comp_df"]    = pd.read_csv(_p(COMPLEMENTARY_CSV))
    d["summary_df"] = pd.read_csv(_p(DATASET_SUMMARY_CSV))

    d["aisle_map"]      = dict(zip(d["aisle_df"]["product"], d["aisle_df"]["aisle"]))
    d["prod_freq"]      = dict(zip(d["freq_df"]["product"],  d["freq_df"]["count"]))
    d["all_products"]   = sorted(d["freq_df"]["product"].tolist())

    summary_idx    = d["summary_df"].set_index("metric")["value"]
    d["total"]     = int(summary_idx.get("total_transactions", 0))

    d["comp_dict"]      = build_comp_dict(d["comp_df"])
    d["aisle_products"] = build_aisle_products(d["aisle_map"])

    d["clf"], d["encoders"], d["report"] = load_model()
    return d
