import os
import sys
import time
import argparse
import subprocess

APP_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)


W = 68

def banner():
    print("═" * W)
    print("  🛒 Universal Market Basket & Aisle Predictor")
    print("  Master Pipeline Runner")
    print("═" * W)

def section(title):
    print(f"\n{'─'*W}")
    print(f"  {title}")
    print(f"{'─'*W}")

def ok(msg):  print(f"  ✅  {msg}")
def info(msg): print(f"  ℹ️   {msg}")
def err(msg):  print(f"  ❌  {msg}")



def run_preprocess(dataset_path=None):
    section("STEP 1 / 3 — Preprocessing & Rule Mining")
    from config import DEFAULT_DATASET, DATA_DIR

    dataset = dataset_path or DEFAULT_DATASET

    if not os.path.exists(dataset):
        err(f"Dataset not found: {dataset}")
        sys.exit(1)

    info(f"Dataset  : {dataset}")
    info(f"Output   : {DATA_DIR}")

    import preprocess as pp
    t0 = time.time()
    pp.run(dataset_path=dataset, verbose=True)
    ok(f"Preprocessing done in {time.time()-t0:.1f}s")


def run_train(dataset_path=None):
    section("STEP 2 / 3 — Training Aisle Classifier")
    from config import MODELS_DIR

    info(f"Output   : {MODELS_DIR}")

    import train as tr
    t0 = time.time()
    report = tr.run(dataset_path=dataset_path, verbose=True)
    ok(f"Training done in {time.time()-t0:.1f}s  "
       f"| Accuracy: {report['accuracy']:.4f}  "
       f"| CV: {report['cv_mean']:.4f} ± {report['cv_std']:.4f}")


def run_app(port=8501):
    section("STEP 3 / 3 — Launching Streamlit App")
    app_path = os.path.join(APP_DIR, "app.py")
    info(f"App      : {app_path}")
    info(f"URL      : http://localhost:{port}")
    print()

    cmd = [
        sys.executable, "-m", "streamlit", "run", app_path,
        "--server.port", str(port),
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
    ]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\n  App stopped by user.")
    except subprocess.CalledProcessError as e:
        err(f"Streamlit exited with code {e.returncode}")


def csvs_exist() -> bool:
    """Return True only when every required CSV is present in data/."""
    from config import (DATA_DIR, PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV,
                        AISLE_MAP_CSV, COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV)
    required = [PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV, AISLE_MAP_CSV,
                COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV]
    return all(os.path.exists(os.path.join(DATA_DIR, f)) for f in required)


def model_exists() -> bool:
    """Return True when classifier.pkl is present in models/."""
    from config import MODELS_DIR, CLASSIFIER_PKL
    return os.path.exists(os.path.join(MODELS_DIR, CLASSIFIER_PKL))


def main():
    ap = argparse.ArgumentParser(
        description="pipeline + Streamlit app",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("--dataset",          default=None,
                    help="Path to custom CSV dataset")
    ap.add_argument("--force-preprocess", action="store_true",
                    help="Force rule mining even if CSVs already exist in data/")
    ap.add_argument("--force-train",      action="store_true",
                    help="Force classifier training even if model already exists in models/")
    ap.add_argument("--no-app",           action="store_true",
                    help="Run pipeline only, do not launch the app")
    ap.add_argument("--port",             default=8501, type=int,
                    help="Streamlit server port (default: 8501)")
    args = ap.parse_args()

    banner()
    total_t0 = time.time()

    
    should_preprocess = args.force_preprocess or not csvs_exist()

    if not should_preprocess:
        section("STEP 1 / 3 — Preprocessing  [SKIPPED — files already exist]")
        info("All required CSV files found in data/  → skipping rule mining.")
        _list_csvs()
    else:
        if args.force_preprocess and csvs_exist():
            section("STEP 1 / 3 — Preprocessing  [FORCED — --force-preprocess]")
        else:
            section("STEP 1 / 3 — Preprocessing & Rule Mining")
        run_preprocess(dataset_path=args.dataset)

    should_train = args.force_train or not model_exists()

    if not should_train:
        section("STEP 2 / 3 — Training  [SKIPPED — model already exists]")
        from config import MODELS_DIR, CLASSIFIER_PKL
        pkl = os.path.join(MODELS_DIR, CLASSIFIER_PKL)
        info(f"classifier.pkl found  ({os.path.getsize(pkl)//1024} KB)  → skipping training.")
    else:
        if args.force_train and model_exists():
            section("STEP 2 / 3 — Training  [FORCED — --force-train]")
        else:
            section("STEP 2 / 3 — Training Aisle Classifier")
        run_train(dataset_path=args.dataset)

    section("Pipeline summary")
    _print_file_status()
    ok(f"Total time : {time.time()-total_t0:.1f}s")

    if args.no_app:
        section("App launch skipped (--no-app)")
        info("Run manually:  streamlit run app/app.py")
    else:
        run_app(port=args.port)



def _list_csvs():
    from config import (DATA_DIR, PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV,
                        AISLE_MAP_CSV, COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV)
    for f in [PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV, AISLE_MAP_CSV,
              COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV]:
        full = os.path.join(DATA_DIR, f)
        size = os.path.getsize(full) // 1024
        ok(f"data/{f}  ({size} KB)")


def _print_file_status():
    from config import (DATA_DIR, MODELS_DIR,
                        PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV, AISLE_MAP_CSV,
                        COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV, CLASSIFIER_PKL)
    files = [
        (DATA_DIR,   PRODUCT_FREQ_CSV,    "Product frequency table"),
        (DATA_DIR,   GLOBAL_RULES_CSV,    "Association rules"),
        (DATA_DIR,   AISLE_MAP_CSV,       "Aisle map"),
        (DATA_DIR,   COMPLEMENTARY_CSV,   "Complementary aisles"),
        (DATA_DIR,   DATASET_SUMMARY_CSV, "Dataset summary"),
        (MODELS_DIR, CLASSIFIER_PKL,      "Trained RF classifier"),
    ]
    for folder, name, desc in files:
        full = os.path.join(folder, name)
        if os.path.exists(full):
            ok(f"{name:<35} {desc}  ({os.path.getsize(full)//1024} KB)")
        else:
            err(f"{name:<35} {desc}  MISSING")


if __name__ == "__main__":
    main()