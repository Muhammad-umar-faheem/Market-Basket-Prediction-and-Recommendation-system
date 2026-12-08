import os
import sys
import pandas as pd
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config    import (DATA_DIR, MODELS_DIR, DEFAULT_DATASET,
                       UPLOADED_DATASET_CSV, TRAIN_SAMPLE_ROWS, AISLE_MAP)
from preprocess import validate_csv, detect_columns, mine_transactions, build_and_save
from train      import build_feature_dataframe, train, save_model, model_exists
from predict    import predict_aisle, batch_predict
from recommend  import get_recommendations, analyse_basket
from loader     import data_ready, load_all


st.set_page_config(
    page_title="Market basket predictor",
    page_icon="🛒",
    layout="wide",
)

st.markdown("""
<style>
/* ── Global font ── */
html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

/* ── Banner ── */
.banner {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 55%, #2c5364 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem 1.6rem;
    margin-bottom: 1.5rem;
    color: white;
}
.banner h1 { font-size: 2rem; font-weight: 800; margin: 0 0 .3rem; }
.banner p  { color: #a0aec0; margin: 0; font-size: .93rem; }
.pill {
    display: inline-block;
    background: rgba(255,255,255,.1);
    border: 1px solid rgba(255,255,255,.18);
    border-radius: 20px;
    padding: .22rem .85rem;
    font-size: .8rem;
    color: #e2e8f0;
    margin: .4rem .25rem 0 0;
}

/* ── Cards ── */
.card {
    background: #fff;
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    box-shadow: 0 2px 12px rgba(0,0,0,.07);
    margin-bottom: 1rem;
}

/* ── Recommendation row ── */
.rec-row {
    display: flex;
    align-items: center;
    background: #f8faff;
    border-left: 4px solid #4361ee;
    border-radius: 8px;
    padding: .5rem .9rem;
    margin: .3rem 0;
    gap: .75rem;
}
.rec-rank  { font-size: 1rem; font-weight: 800; color: #4361ee; min-width: 26px; }
.rec-name  { font-weight: 600; color: #1a202c; flex: 1; }
.rec-aisle { font-size: .75rem; color: #fff; background: #4361ee;
             border-radius: 12px; padding: .12rem .55rem; white-space: nowrap; }
.rec-score { font-size: .75rem; color: #718096; }

/* ── Progress bars ── */
.bar-wrap { background: #edf2f7; border-radius: 6px; height: 8px; margin-top: 4px; }
.bar-fill { border-radius: 6px; height: 8px; }

/* ── Cart chips ── */
.chip {
    display: inline-block;
    background: #ebf8ff;
    border: 1px solid #bee3f8;
    border-radius: 20px;
    padding: .18rem .7rem;
    font-size: .8rem;
    margin: .18rem;
    color: #2c5282;
    font-weight: 500;
}

/* ── Pipeline log ── */
.log-box {
    background: #1a202c;
    color: #a0aec0;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-family: monospace;
    font-size: .82rem;
    line-height: 1.7;
    max-height: 340px;
    overflow-y: auto;
}

/* ── Alert boxes ── */
.ok-box   { background:#f0fff4; border:1px solid #9ae6b4; border-radius:10px;
            padding:.9rem 1.2rem; color:#276749; margin:.5rem 0; }
.err-box  { background:#fff5f5; border:1px solid #feb2b2; border-radius:10px;
            padding:.9rem 1.2rem; color:#9b2c2c; margin:.5rem 0; }
.warn-box { background:#fffbeb; border:1px solid #fbd38d; border-radius:10px;
            padding:.9rem 1.2rem; color:#7b341e; margin:.5rem 0; }
.step     { background:#f7fafc; border-left:4px solid #4361ee; border-radius:8px;
            padding:.7rem 1rem; margin:.35rem 0; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)

for k, v in {"pipeline_run": 0, "log_lines": []}.items():
    if k not in st.session_state:
        st.session_state[k] = v

@st.cache_resource(show_spinner=False)
def _cached_load(run_id):
    return load_all()


def get_data():
    return _cached_load(st.session_state["pipeline_run"])

def run_pipeline(filepath, col_map, status_ph, log_ph):
    lines = []

    def log(msg, icon="⏳"):
        lines.append(f"{icon}  {msg}")
        log_ph.markdown(
            "<div class='log-box'>" +
            "<br>".join(lines) +
            "</div>",
            unsafe_allow_html=True,
        )

    try:
        status_ph.info("**Step 1 / 3** — Mining association rules…")
        log("Starting co-occurrence scan…")

        last = [0]
        def prog(n):
            if n - last[0] >= 100_000:
                log(f"  {n:,} transactions scanned…")
                last[0] = n

        prod_counts, pair_counts, total = mine_transactions(filepath, col_map, prog)
        log(f"Scan complete — {total:,} transactions | "
            f"{len(prod_counts)} products | {len(pair_counts):,} pairs", "✅")


        status_ph.info("**Step 2 / 3** — Saving processed CSV files…")
        log("Writing CSV files to data/ folder…")
        summary = build_and_save(prod_counts, pair_counts, total)
        log(f"product_freq.csv  — {summary['unique_products']} products", "✅")
        log(f"global_rules.csv  — {summary['total_rules']} rules", "✅")
        log("aisle_map.csv, complementary_aisles.csv, dataset_summary.csv", "✅")

        status_ph.info("**Step 3 / 3** — Training aisle classifier…")
        log("Building feature matrix…")
        clf_df = build_feature_dataframe(
            filepath, max_rows=TRAIN_SAMPLE_ROWS, col_map=col_map
        )
        log(f"  {len(clf_df):,} rows | {clf_df['aisle'].nunique()} aisle classes")

        log("Fitting Random Forest (100 trees, depth 15)…")
        clf, encoders, report = train(clf_df, verbose=False)
        acc = report["accuracy"]
        log(f"  Accuracy : {acc:.4f}  ({acc*100:.2f}%)", "✅")
        log(f"  CV mean  : {report['cv_mean']:.4f} ± {report['cv_std']:.4f}", "✅")

        save_model(clf, encoders, report)
        log("Model saved to models/classifier.pkl", "✅")

        log("─" * 48)
        log("PIPELINE COMPLETE", "🎉")
        status_ph.success("✅ Pipeline complete! Switch to any tab to use the new data.")

        # Invalidate cache
        st.session_state["pipeline_run"] += 1
        st.cache_resource.clear()

    except Exception as e:
        status_ph.error(f"Pipeline failed: {e}")
        log(f"ERROR: {e}", "❌")

ready = data_ready()

if ready:
    D     = get_data()
    total = D["total"]
    n_p   = len(D["all_products"])
    pills = (
        f'<span class="pill">  {n_p} Products</span>'
        f'<span class="pill">  14 Aisles</span>'
        f'<span class="pill">  {total:,} Transactions</span>'
    )
else:
    pills = '<span class="pill"> No data — run the pipeline in the Upload tab first</span>'

st.markdown(f"""
<div class="banner">
  <h1>🛒 Market Basket & Aisle Predictor</h1>
  <p>Association rule mining + Random Forest classification on retail transaction data</p>
  {pills}
</div>
""", unsafe_allow_html=True)

tab_up, tab_rec, tab_aisle, tab_stats = st.tabs([
    "📂  Upload Data",
    "🛍️  Recommendations",
    "📍  Aisle Predictor",
    "📊  Analytics",
])

with tab_up:
    st.markdown("### 📂 Upload Your Transaction Dataset")
    st.markdown(
        "Upload any CSV with transaction data. The system detects columns automatically, "
        "mines association rules, and retrains the classifier. "
    )

    with st.expander("📋 Expected CSV format", expanded=not ready):
        st.markdown("""
**Required column** (any of these names, case-insensitive):
`Product` · `Products` · `Items` · `Item` · `Basket` · `Purchased_Items`

**Optional columns** (improve classifier quality):
`Season` · `Customer_Category`

**Product column formats accepted:**
```
Python list string  →  "['Milk', 'Bread', 'Eggs']"
Comma-separated     →  "Milk, Bread, Eggs"
Single product      →  "Milk"
```
**Minimal example:**
```csv
Transaction_ID,Product,Season,Customer_Category
1,"['Milk', 'Bread', 'Eggs']",Winter,Homemaker
2,"['Shampoo', 'Soap', 'Deodorant']",Summer,Young Adult
```
        """)

    uploaded = st.file_uploader(
        "Drop your CSV here or click to browse",
        type=["csv"],
        help="Any size — processed in 50 k-row chunks. Raw file saved to data/.",
    )

    if uploaded:
        try:
            preview_df = pd.read_csv(uploaded, nrows=500)
            uploaded.seek(0)

            valid, msg, col_map = validate_csv(preview_df)

            if not valid:
                st.markdown(f'<div class="err-box">❌ {msg}</div>', unsafe_allow_html=True)
            else:
                pc = col_map["product"]
                sc = col_map.get("season")        or "not detected"
                cc = col_map.get("customer_category") or "not detected"
                st.markdown(
                    f'<div class="ok-box">✅ Valid CSV &nbsp;|&nbsp; '
                    f'Product col: <b>{pc}</b> &nbsp;|&nbsp; '
                    ,
                    unsafe_allow_html=True,
                )

                st.markdown(f"**Preview** — first 8 rows of {len(preview_df)} sampled:")
                st.dataframe(preview_df.head(8), use_container_width=True)

                st.markdown("---")
                st.markdown("### ▶️ Run the ML Pipeline")
                st.markdown("""

                """, unsafe_allow_html=True)

                if st.button("🚀  Run Pipeline on Uploaded Data",
                             type="primary", use_container_width=True):
                    os.makedirs(DATA_DIR, exist_ok=True)
                    save_path = os.path.join(DATA_DIR, UPLOADED_DATASET_CSV)
                    with open(save_path, "wb") as f:
                        f.write(uploaded.getvalue())

                    status_ph = st.empty()
                    log_ph    = st.empty()
                    run_pipeline(save_path, col_map, status_ph, log_ph)

        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    st.markdown("---")
    st.markdown("#### Or use the built-in dataset")
    st.caption(f"`{DEFAULT_DATASET}`")
    if st.button("🔄  Run Pipeline on Built-in Dataset", use_container_width=True):
        if not os.path.exists(DEFAULT_DATASET):
            st.error("Built-in dataset not found.")
        else:
            sample      = pd.read_csv(DEFAULT_DATASET, nrows=5)
            _, _, cm    = validate_csv(sample)
            status_ph   = st.empty()
            log_ph      = st.empty()
            run_pipeline(DEFAULT_DATASET, cm, status_ph, log_ph)

    st.markdown("---")
    st.markdown("#### 📁 Current File Status")
    from config import (PRODUCT_FREQ_CSV, GLOBAL_RULES_CSV, AISLE_MAP_CSV,
                        COMPLEMENTARY_CSV, DATASET_SUMMARY_CSV, CLASSIFIER_PKL)
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_rows = []
    for rel, desc in [
        (f"data/{PRODUCT_FREQ_CSV}",    "Product frequency table"),
        (f"data/{GLOBAL_RULES_CSV}",    "Global association rules"),
        (f"data/{AISLE_MAP_CSV}",       "Product → aisle mapping"),
        (f"data/{COMPLEMENTARY_CSV}",   "Complementary aisle pairs"),
        (f"data/{DATASET_SUMMARY_CSV}", "Dataset summary stats"),
        (f"models/{CLASSIFIER_PKL}",    "Trained RF classifier"),
    ]:
        full   = os.path.join(BASE, rel)
        exists = os.path.exists(full)
        size   = f"{os.path.getsize(full)/1024:.1f} KB" if exists else "—"
        file_rows.append({"File": rel, "Description": desc,
                          "Status": "✅ Ready" if exists else "❌ Missing",
                          "Size": size})
    st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)

if not ready:
    for tab in [tab_rec, tab_aisle, tab_stats]:
        with tab:
            st.markdown(
                '<div class="warn-box">⚠️ No data loaded yet. '
                'Go to <b>📂 Upload Data</b> and run the pipeline first.</div>',
                unsafe_allow_html=True,
            )
    st.stop()

D = get_data()

with tab_rec:
    st.markdown("### 🛍️ Market Basket Recommendations")

    col_l, col_r = st.columns([1, 1], gap="large")

    with col_l:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**🧺 Select items already in the cart**")
        default_cart = D["all_products"][:1] if len(D["all_products"]) >= 2 else D["all_products"]
        cart = st.multiselect(
            "Products", D["all_products"], default=default_cart,
            label_visibility="collapsed",
        )
        top_n = st.slider("Recommendations to show", 3, 15, 8)
        run   = st.button("🔍  Get Recommendations", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if cart:
            chips = "".join(f'<span class="chip">{c}</span>' for c in cart)
            st.markdown(f"**Cart ({len(cart)}):** {chips}", unsafe_allow_html=True)

    with col_r:
        if run and cart:
            recs = get_recommendations(
                cart, D["rules_df"], D["aisle_map"],
                D["comp_dict"], D["aisle_products"], top_n
            )
            st.markdown(f"**✅ Top {len(recs)} Recommendations**")
            if recs:
                max_s = recs[0]["score"] or 1
                for i, r in enumerate(recs, 1):
                    pct   = int(r["score"] / max_s * 100)
                    color = "#4361ee" if pct > 60 else "#7209b7" if pct > 30 else "#a0aec0"
                    st.markdown(f"""
                    <div class="rec-row">
                      <span class="rec-rank">#{i}</span>
                      <span class="rec-name">{r['product']}</span>
                      <span class="rec-aisle">{r['aisle']}</span>
                      <span class="rec-score">{r['score']:.3f}</span>
                    </div>
                    <div class="bar-wrap">
                      <div class="bar-fill" style="width:{pct}%;background:{color}"></div>
                    </div>""", unsafe_allow_html=True)
            else:
                st.info("No strong associations found. Try different cart items.")
        elif not run:
            st.info("👈 Select products and click **Get Recommendations**.")
        else:
            st.warning("Please select at least one product.")

with tab_aisle:
    st.markdown("### 📍 Aisle / Category Predictor")

    col_a, col_b = st.columns([1, 1], gap="large")

    with col_a:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        product_sel = st.selectbox("Select a product", D["all_products"])
        pred_btn    = st.button("🎯  Predict Aisle", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        if pred_btn:
            aisle, conf, method = predict_aisle(
                product_sel, D["clf"], D["encoders"], D["aisle_map"]
            )
            color = "#38a169" if conf > 0.85 else "#dd6b20" if conf > 0.5 else "#e53e3e"
            pct   = int(conf * 100)
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#f7fafc,#ebf8ff);
                        border-radius:14px;padding:1.8rem 2rem;
                        border-left:6px solid {color}">
              <div style="font-size:1.9rem;font-weight:800;color:{color}">{aisle}</div>
              <div style="color:#4a5568;margin:.4rem 0 1rem">
                Predicted for <strong>{product_sel}</strong>
                &nbsp;<span style="font-size:.78rem;color:#a0aec0">({method})</span>
              </div>
              <div class="bar-wrap">
                <div class="bar-fill" style="width:{pct}%;background:{color}"></div>
              </div>
              <div style="color:{color};font-weight:700;margin-top:.4rem">
                {pct}% confidence
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📦 Batch Prediction")
    batch_sel = st.multiselect(
        "Select multiple products for batch prediction",
        D["all_products"],
        default=D["all_products"][:6],
    )
    if batch_sel:
        res = batch_predict(batch_sel, D["clf"], D["encoders"], D["aisle_map"])
        res["confidence"] = res["confidence"].map(lambda x: f"{x:.1%}")
        st.dataframe(res, use_container_width=True, hide_index=True)
with tab_stats:
    st.markdown("### 📊 Product & Model Analytics")

    k1, k2, k3, k4 = st.columns(4)
    top_row = D["freq_df"].iloc[0]
    k1.metric("Total Transactions", f"{D['total']:,}")
    k2.metric("Unique Products",    len(D["all_products"]))
    k3.metric("Most Bought",        top_row["product"])
    

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 🔝 Top 20 Products by Frequency")
        top20 = D["freq_df"].head(20).copy()
        top20["% of Transactions"] = (top20["count"] / D["total"] * 100).round(2)
        st.dataframe(top20[["product","aisle","count","% of Transactions"]],
                     use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### 🗂️ Purchases by Aisle")
        ag = (D["freq_df"].groupby("aisle")["count"].sum()
              .reset_index().sort_values("count", ascending=False))
        ag["% Share"] = (ag["count"] / ag["count"].sum() * 100).round(1)
        st.dataframe(ag, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### 🔗 Association Rules Explorer")
    prods_with_rules = sorted(D["rules_df"]["antecedent"].unique().tolist())
    if prods_with_rules:
        sel = st.selectbox("Explore rules for:", prods_with_rules)
        sub = (D["rules_df"][D["rules_df"]["antecedent"] == sel]
               .sort_values("lift", ascending=False).head(10).copy())
        sub["consequent_aisle"] = sub["consequent"].map(D["aisle_map"])
        st.dataframe(sub, use_container_width=True, hide_index=True)
    else:
        st.info("No rules found. Run the pipeline first.")