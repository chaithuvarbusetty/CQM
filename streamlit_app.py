"""
Streamlit Frontend — Classical & Quantum Model Dashboard
"""

import os
import time
import json
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ─── Configuration ───────────────────────────────────────────────────────────
FLASK_API = "http://localhost:5002"

st.set_page_config(
    page_title="CQM Dashboard — Classical & Quantum Models",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: rgba(255, 255, 255, 0.85);
        font-size: 1.05rem;
        margin: 0.5rem 0 0 0;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(102, 126, 234, 0.2);
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.15);
    }
    .metric-card .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-card .metric-label {
        font-size: 0.85rem;
        color: #8892b0;
        margin-top: 0.3rem;
    }

    .model-badge-classical {
        background: linear-gradient(135deg, #00b894, #00cec9);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .model-badge-quantum {
        background: linear-gradient(135deg, #6c5ce7, #a29bfe);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .success-box {
        background: linear-gradient(135deg, #00b894, #00cec9);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        font-weight: 500;
        margin: 1rem 0;
    }
    .error-box {
        background: linear-gradient(135deg, #e74c3c, #fd79a8);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        font-weight: 500;
        margin: 1rem 0;
    }

    .stSidebar [data-testid="stSidebarContent"] {
        background: linear-gradient(180deg, #0a0a1a, #1a1a2e);
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid rgba(102, 126, 234, 0.15);
    }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ────────────────────────────────────────────────────────
def api_call(endpoint, method="GET", data=None):
    """Make an API call to Flask backend."""
    try:
        url = f"{FLASK_API}{endpoint}"
        if method == "GET":
            resp = requests.get(url, timeout=30)
        elif method == "POST":
            resp = requests.post(url, json=data, timeout=120)
        elif method == "DELETE":
            resp = requests.delete(url, timeout=30)
        else:
            return None

        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to Flask backend. Make sure `python app.py` is running on port 5002.")
        return None
    except Exception as e:
        st.error(f"API Error: {str(e)}")
        return None


def render_header():
    st.markdown("""
    <div class="main-header">
        <h1>⚛️ CQM Dashboard</h1>
        <p>Classical & Quantum Model Training, Prediction & Comparison Platform</p>
    </div>
    """, unsafe_allow_html=True)


# ─── Sidebar Navigation ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚛️ Navigation")
    st.markdown("---")
    page = st.radio(
        "Go to",
        ["🏠 Home", "🔧 Train Model", "🔮 Predict", "📊 Model Comparison", "📁 Saved Models"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### 🔗 Quick Info")
    st.caption(f"Flask API: `{FLASK_API}`")

    # Check API health
    health = api_call("/")
    if health:
        st.success("✅ Backend Connected")
    else:
        st.error("❌ Backend Offline")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Home
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    render_header()

    # Fetch models for dashboard stats
    models_resp = api_call("/models")
    algos_resp = api_call("/algorithms")

    col1, col2, col3, col4, col5 = st.columns(5)

    total_models = 0
    classical_count = 0
    quantum_count = 0
    fraud_count = 0
    best_accuracy = 0.0

    if models_resp and "models" in models_resp:
        models = models_resp["models"]
        total_models = len(models)
        classical_count = sum(1 for m in models if m.get("model_type") == "classical")
        quantum_count = sum(1 for m in models if m.get("model_type") == "quantum")
        fraud_count = sum(1 for m in models if m.get("model_type") == "fraud_detection")
        for m in models:
            acc = m.get("metrics", {}).get("accuracy", 0)
            if acc > best_accuracy:
                best_accuracy = acc

    with col1:
        st.metric("Total Models", total_models)
    with col2:
        st.metric("Classical Models", classical_count)
    with col3:
        st.metric("Quantum Models", quantum_count)
    with col4:
        st.metric("Fraud Models", fraud_count)
    with col5:
        st.metric("Best Accuracy", f"{best_accuracy:.2%}" if best_accuracy > 0 else "N/A")

    st.markdown("---")

    # Algorithm cards
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("### 🧮 Classical Algorithms")
        if algos_resp:
            for key, info in algos_resp.get("classical", {}).items():
                with st.expander(f"**{info['name']}** — _{info['type']}_"):
                    st.write(info["description"])

    with col_b:
        st.markdown("### ⚛️ Quantum Algorithms")
        if algos_resp:
            for key, info in algos_resp.get("quantum", {}).items():
                with st.expander(f"**{info['name']}** — _{info['type']}_"):
                    st.write(info["description"])

    with col_c:
        st.markdown("### 💳 Fraud Algorithms")
        if algos_resp:
            for key, info in algos_resp.get("fraud_detection", {}).items():
                with st.expander(f"**{info['name']}** — _{info['type']}_"):
                    st.write(info["description"])

    # Recent models table
    if models_resp and models_resp.get("models"):
        st.markdown("### 📋 Recent Trained Models")
        df = pd.DataFrame(models_resp["models"])
        display_cols = [c for c in ["filename", "model_name", "model_type", "algorithm", "training_time", "n_train_samples"] if c in df.columns]
        if display_cols:
            st.dataframe(df[display_cols], use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Train Model
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔧 Train Model":
    render_header()
    st.markdown("## 🔧 Train a New Model")
    classic_tab, fraud_tab = st.tabs(["Classical / Quantum", "Fraud Detection"])

    with classic_tab:
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("### Configuration")

            model_type = st.selectbox("Model Category", ["classical", "quantum"], format_func=lambda x: "🧮 Classical" if x == "classical" else "⚛️ Quantum")

            algos_resp = api_call("/algorithms")
            algo_options = {}
            if algos_resp:
                algo_dict = algos_resp.get(model_type, {})
                algo_options = {k: v["name"] for k, v in algo_dict.items()}

            algorithm = st.selectbox(
                "Algorithm",
                list(algo_options.keys()),
                format_func=lambda x: algo_options.get(x, x),
            )

            st.markdown("### Data Settings")
            n_samples = st.slider("Number of Samples", min_value=1000, max_value=3000, value=1500, step=100)
            n_features = st.slider("Number of Features", min_value=2, max_value=30, value=10, step=1)
            n_classes = st.slider("Number of Classes", min_value=2, max_value=5, value=2, step=1)

            custom_name = st.text_input("Custom Model Name (optional)", placeholder="e.g., my_rf_model")
            train_btn = st.button("🚀 Train Model", type="primary", use_container_width=True)

        with col_right:
            st.markdown("### Data Preview")
            preview_resp = api_call("/generate-data", method="POST", data={
                "task_type": "classification",
                "n_samples": n_samples,
                "n_features": n_features,
                "n_classes": n_classes,
            })

            if preview_resp:
                summary = preview_resp.get("summary", {})
                st.markdown(f"**Samples:** {summary.get('n_samples', 'N/A')} &nbsp;|&nbsp; **Features:** {summary.get('n_features', 'N/A')}")

                preview_df = pd.DataFrame(preview_resp.get("preview", []))
                if not preview_df.empty:
                    st.dataframe(preview_df.head(5), use_container_width=True)

                if preview_resp.get("summary", {}).get("feature_stats"):
                    stats = summary["feature_stats"]
                    means = list(stats["mean"].values())[:10]
                    names = list(stats["mean"].keys())[:10]
                    fig = px.bar(
                        x=names, y=means,
                        labels={"x": "Feature", "y": "Mean Value"},
                        title="Feature Means (first 10)",
                        color_discrete_sequence=["#667eea"],
                    )
                    fig.update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font_color="#8892b0",
                        height=300,
                    )
                    st.plotly_chart(fig, use_container_width=True)

        if train_btn:
            with st.spinner("🔄 Training model... Please wait."):
                payload = {
                    "model_type": model_type,
                    "algorithm": algorithm,
                    "n_samples": n_samples,
                    "n_features": n_features,
                    "n_classes": n_classes,
                }
                if custom_name.strip():
                    payload["filename"] = custom_name.strip()

                result = api_call("/train", method="POST", data=payload)

            if result and result.get("success"):
                st.markdown(f'<div class="success-box">✅ Model trained successfully! Saved as <b>{result["model_file"]}</b></div>', unsafe_allow_html=True)
                st.markdown("### 📊 Training Results")
                r1, r2, r3 = st.columns(3)
                with r1:
                    st.metric("Training Time", f"{result['training_time']:.4f}s")
                with r2:
                    st.metric("Train Samples", result["n_train_samples"])
                with r3:
                    st.metric("Test Samples", result["n_test_samples"])

                st.markdown("### 📈 Metrics")
                metrics = result.get("metrics", {})
                mcols = st.columns(len(metrics))
                for i, (key, val) in enumerate(metrics.items()):
                    with mcols[i]:
                        display_val = f"{val:.4f}" if isinstance(val, float) else str(val)
                        st.metric(key.replace("_", " ").title(), display_val)
            elif result:
                st.markdown(f'<div class="error-box">❌ Error: {result.get("error", "Unknown error")}</div>', unsafe_allow_html=True)

    with fraud_tab:
        st.markdown("### 💳 Train Fraud Model (Real CSV)")
        algos_resp = api_call("/algorithms") or {}
        fraud_algos = algos_resp.get("fraud_detection", {})
        fraud_algo_options = {k: v.get("name", k) for k, v in fraud_algos.items()}

        csv_path = st.text_input("Dataset CSV Path", value="data/creditcard.csv", key="fraud_csv_path")
        target_column = st.text_input("Target Column", value="Class", key="fraud_target")
        default_algo_idx = 0 if fraud_algo_options else None
        algorithm = st.selectbox(
            "Fraud Algorithm",
            list(fraud_algo_options.keys()),
            index=default_algo_idx,
            format_func=lambda x: fraud_algo_options.get(x, x),
            key="fraud_algorithm",
        ) if fraud_algo_options else None

        c1, c2, c3 = st.columns(3)
        with c1:
            cv_folds = st.slider("CV Folds", min_value=3, max_value=10, value=5, key="fraud_cv_folds")
        with c2:
            run_comparison = st.checkbox("Run Model Comparison", value=True, key="fraud_run_comparison")
        with c3:
            auto_select_best = st.checkbox("Auto-select Best Algorithm", value=False, key="fraud_auto_select")

        fraud_name = st.text_input("Custom Fraud Model Name (optional)", placeholder="e.g., fraud_rf_prod", key="fraud_name")
        train_fraud_btn = st.button("🚀 Train Fraud Model", type="primary", use_container_width=True)

        if train_fraud_btn:
            if not algorithm:
                st.error("No fraud algorithms available from backend.")
            else:
                with st.spinner("Training fraud model and generating CV report..."):
                    payload = {
                        "csv_path": csv_path,
                        "target_column": target_column,
                        "algorithm": algorithm,
                        "cv_folds": cv_folds,
                        "run_comparison": run_comparison,
                        "auto_select_best": auto_select_best,
                    }
                    if fraud_name.strip():
                        payload["filename"] = fraud_name.strip()
                    result = api_call("/train-fraud", method="POST", data=payload)

                if result and result.get("success"):
                    st.success(f"Fraud model saved as {result['model_file']}")
                    metrics = result.get("metrics", {})
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("PR-AUC", metrics.get("pr_auc", "N/A"))
                    m2.metric("Recall", metrics.get("recall", "N/A"))
                    m3.metric("Precision", metrics.get("precision", "N/A"))
                    m4.metric("F1 Score", metrics.get("f1_score", "N/A"))

                    fi = result.get("feature_importance", [])
                    if fi:
                        st.markdown("#### 🔍 Global Feature Importance")
                        fi_df = pd.DataFrame(fi)
                        st.dataframe(fi_df, use_container_width=True)
                        fig_fi = px.bar(fi_df.head(15), x="importance", y="feature", orientation="h", title="Top Features")
                        fig_fi.update_layout(yaxis={"categoryorder": "total ascending"})
                        st.plotly_chart(fig_fi, use_container_width=True)

                    comparison = result.get("comparison_report")
                    if comparison and comparison.get("rows"):
                        st.markdown("#### 🧪 Cross-Validation Model Comparison")
                        rows = []
                        for row in comparison["rows"]:
                            summary = row.get("summary", {})
                            rows.append({
                                "Algorithm": row.get("algorithm"),
                                "Model": row.get("model_name"),
                                "PR-AUC Mean": summary.get("pr_auc_mean"),
                                "PR-AUC Std": summary.get("pr_auc_std"),
                                "Recall Mean": summary.get("recall_mean"),
                                "F1 Mean": summary.get("f1_score_mean"),
                            })
                        comp_df = pd.DataFrame(rows)
                        st.dataframe(comp_df, use_container_width=True)
                        st.info(f"Best model by {comparison.get('metric')}: {comparison.get('best_model_name')}")
                elif result:
                    st.error(result.get("error", "Training failed"))


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Predict
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict":
    render_header()
    st.markdown("## 🔮 Make Predictions")

    models_resp = api_call("/models")
    if not models_resp or not models_resp.get("models"):
        st.warning("No trained models found. Train a model first!")
    else:
        models = models_resp["models"]
        model_names = {m["filename"]: f"{m.get('model_name', 'Unknown')} ({m['filename']})" for m in models}
        selected_model = st.selectbox("Select Model", list(model_names.keys()), format_func=lambda x: model_names[x])

        model_meta = next((m for m in models if m["filename"] == selected_model), {})
        model_type = model_meta.get("model_type", "N/A")
        n_features = model_meta.get("n_features", 10)
        st.markdown(f"**Model:** {model_meta.get('model_name', 'N/A')} &nbsp;|&nbsp; **Type:** {model_type} &nbsp;|&nbsp; **Features:** {n_features}")
        st.markdown("---")

        if model_type == "fraud_detection":
            info = api_call(f"/model-info/{selected_model}") or {}
            feature_order = info.get("feature_order", [])
            default_record = {feature: 0.0 for feature in feature_order}
            json_seed = json.dumps(default_record, indent=2) if feature_order else "{}"
            record_text = st.text_area("Fraud Record JSON", value=json_seed, height=280)

            if st.button("🔮 Predict Fraud", type="primary", use_container_width=True):
                try:
                    record = json.loads(record_text)
                    if not isinstance(record, dict):
                        raise ValueError("Input JSON must be a single object")
                except Exception as parse_error:
                    st.error(f"Invalid JSON input: {parse_error}")
                    record = None

                if record is not None:
                    with st.spinner("Scoring fraud risk..."):
                        result = api_call("/predict-fraud", method="POST", data={
                            "model_file": selected_model,
                            "records": [record],
                        })

                    if result and result.get("success"):
                        pred = result["predictions"][0]
                        prob = result.get("probabilities", [None])[0]
                        verdict = "Fraud" if pred == 1 else "Legit"
                        st.success(f"Prediction: {verdict} | Probability: {prob} | Threshold: {result.get('threshold')}")

                        contributors = (result.get("top_risk_contributors") or [[]])[0]
                        if contributors:
                            st.markdown("#### 🔍 Top Risk Contributors")
                            cdf = pd.DataFrame(contributors)
                            st.dataframe(cdf, use_container_width=True)
                            fig = px.bar(cdf, x="contribution", y="transformed_feature", orientation="h")
                            fig.update_layout(yaxis={"categoryorder": "total ascending"})
                            st.plotly_chart(fig, use_container_width=True)
                    elif result:
                        st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
        else:
            input_method = st.radio("Input Method", ["Manual Input", "Random Sample"], horizontal=True)

            if input_method == "Manual Input":
                st.markdown("#### Enter Feature Values")
                cols_per_row = 5
                input_values = []
                for row_start in range(0, n_features, cols_per_row):
                    cols = st.columns(min(cols_per_row, n_features - row_start))
                    for j, col in enumerate(cols):
                        idx = row_start + j
                        with col:
                            val = st.number_input(f"Feature {idx+1}", value=0.0, key=f"feat_{idx}")
                            input_values.append(val)
            else:
                np.random.seed(int(time.time()))
                input_values = np.random.randn(n_features).tolist()
                st.markdown("#### Generated Random Input")
                input_df = pd.DataFrame([input_values], columns=[f"Feature {i+1}" for i in range(n_features)])
                st.dataframe(input_df, use_container_width=True)

            if st.button("🔮 Predict", type="primary", use_container_width=True):
                with st.spinner("Making prediction..."):
                    result = api_call("/predict", method="POST", data={
                        "model_file": selected_model,
                        "input_data": [input_values],
                    })

                if result and result.get("success"):
                    pred = result["predictions"][0]
                    st.markdown(f"""
                    <div class="success-box">
                        🎯 <b>Prediction:</b> {pred} &nbsp;&nbsp;|&nbsp;&nbsp;
                        <b>Model:</b> {result.get('model_name', 'N/A')} &nbsp;&nbsp;|&nbsp;&nbsp;
                        <b>Type:</b> {result.get('model_type', 'N/A')}
                    </div>
                    """, unsafe_allow_html=True)
                elif result:
                    st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Comparison
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Comparison":
    render_header()
    st.markdown("## 📊 Model Comparison")

    models_resp = api_call("/models")
    if not models_resp or not models_resp.get("models"):
        st.warning("No models to compare. Train some models first!")
    else:
        models = models_resp["models"]

        # Filter out models with errors
        valid_models = [m for m in models if "error" not in m]

        if not valid_models:
            st.warning("No valid models found.")
        else:
            # Accuracy comparison bar chart
            classification_models = [
                m for m in valid_models 
                if m.get("metrics", {}).get("accuracy") is not None 
                and isinstance(m.get("metrics", {}).get("accuracy"), (int, float))
            ]

            if classification_models:
                st.markdown("### 🎯 Accuracy Comparison")
                fig = go.Figure()

                names = [m.get("model_name", m["filename"]) for m in classification_models]
                accuracies = [m["metrics"]["accuracy"] for m in classification_models]
                colors = ["#00b894" if m.get("model_type") == "classical" else "#6c5ce7" for m in classification_models]
                types = [m.get("model_type", "unknown") for m in classification_models]

                fig.add_trace(go.Bar(
                    x=names, y=accuracies,
                    marker_color=colors,
                    text=[f"{a:.2%}" for a in accuracies],
                    textposition="outside",
                    hovertext=[f"{n}<br>Type: {t}<br>Accuracy: {a:.4f}" for n, t, a in zip(names, types, accuracies)],
                ))
                fig.update_layout(
                    yaxis_title="Accuracy",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#8892b0",
                    height=400,
                    yaxis=dict(range=[0, 1.1]),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

            # Full metrics table
            st.markdown("### 📋 All Metrics")
            rows = []
            for m in valid_models:
                row = {
                    "Model": m.get("model_name", m["filename"]),
                    "Type": m.get("model_type", ""),
                    "Algorithm": m.get("algorithm", ""),
                    "Train Samples": m.get("n_train_samples", ""),
                    "Features": m.get("n_features", ""),
                    "Training Time (s)": m.get("training_time", ""),
                }
                for mk, mv in m.get("metrics", {}).items():
                    row[mk.replace("_", " ").title()] = mv
                rows.append(row)

            comparison_df = pd.DataFrame(rows)
            st.dataframe(comparison_df, use_container_width=True)

            fraud_models = [
                m for m in valid_models
                if m.get("model_type") == "fraud_detection"
            ]
            if fraud_models:
                st.markdown("### 💳 Fraud CV Comparison Report")
                fraud_choice = st.selectbox(
                    "Select Fraud Model Report",
                    [m["filename"] for m in fraud_models],
                    format_func=lambda x: next((f"{m.get('model_name', x)} ({x})" for m in fraud_models if m["filename"] == x), x),
                    key="fraud_report_model",
                )
                fraud_info = api_call(f"/model-info/{fraud_choice}") or {}
                report = fraud_info.get("comparison_report")
                if report and report.get("rows"):
                    report_rows = []
                    for row in report["rows"]:
                        summary = row.get("summary", {})
                        report_rows.append({
                            "Algorithm": row.get("algorithm"),
                            "Model": row.get("model_name"),
                            "PR-AUC Mean": summary.get("pr_auc_mean"),
                            "PR-AUC Std": summary.get("pr_auc_std"),
                            "Recall Mean": summary.get("recall_mean"),
                            "F1 Mean": summary.get("f1_score_mean"),
                        })
                    report_df = pd.DataFrame(report_rows)
                    st.dataframe(report_df, use_container_width=True)
                    fig_report = px.bar(report_df, x="Algorithm", y="PR-AUC Mean", title="CV PR-AUC by Algorithm")
                    st.plotly_chart(fig_report, use_container_width=True)
                    st.caption(
                        f"Best by {report.get('metric')}: {report.get('best_model_name')} ({report.get('best_algorithm')})"
                    )
                else:
                    st.info("Selected fraud model does not include a comparison report.")

            # Training time comparison
            st.markdown("### ⏱️ Training Time Comparison")
            fig2 = px.bar(
                x=[m.get("model_name", m["filename"]) for m in valid_models],
                y=[m.get("training_time", 0) for m in valid_models],
                labels={"x": "Model", "y": "Training Time (s)"},
                color=[m.get("model_type", "unknown") for m in valid_models],
                color_discrete_map={"classical": "#00b894", "quantum": "#6c5ce7"},
            )
            fig2.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#8892b0",
                height=350,
            )
            st.plotly_chart(fig2, use_container_width=True)

            # Radar chart for classification models
            if len(classification_models) >= 2:
                st.markdown("### 🕸️ Metrics Radar")
                radar_metrics = ["accuracy", "precision", "recall", "f1_score"]
                fig3 = go.Figure()

                for m in classification_models[:5]:  # Limit to 5 models
                    values = [m.get("metrics", {}).get(rm, 0) for rm in radar_metrics]
                    values.append(values[0])  # Close the polygon
                    fig3.add_trace(go.Scatterpolar(
                        r=values,
                        theta=[rm.replace("_", " ").title() for rm in radar_metrics] + [radar_metrics[0].replace("_", " ").title()],
                        name=m.get("model_name", m["filename"]),
                        fill="toself",
                        opacity=0.6,
                    ))

                fig3.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 1]),
                        bgcolor="rgba(0,0,0,0)",
                    ),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#8892b0",
                    height=450,
                )
                st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Saved Models
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📁 Saved Models":
    render_header()
    st.markdown("## 📁 Saved Models")

    models_resp = api_call("/models")
    if not models_resp or not models_resp.get("models"):
        st.info("No saved models yet. Go to **Train Model** to create one!")
    else:
        models = models_resp["models"]
        st.markdown(f"**Total Models:** {len(models)}")
        st.markdown("---")

        for i, m in enumerate(models):
            model_icon = "🧮" if m.get("model_type") == "classical" else ("⚛️" if m.get("model_type") == "quantum" else "💳")
            with st.expander(f"{model_icon} {m.get('model_name', m['filename'])} — `{m['filename']}`", expanded=False):
                if "error" in m:
                    st.error(m["error"])
                    continue

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Type", m.get("model_type", "N/A").capitalize())
                with c2:
                    st.metric("Algorithm", m.get("algorithm", "N/A"))
                with c3:
                    st.metric("Train Samples", m.get("n_train_samples", "N/A"))
                with c4:
                    st.metric("File Size", f"{m.get('file_size_kb', 0):.1f} KB")

                st.markdown("**Metrics:**")
                metrics = m.get("metrics", {})
                if metrics:
                    mcols = st.columns(len(metrics))
                    for j, (key, val) in enumerate(metrics.items()):
                        with mcols[j]:
                            display_val = f"{val:.4f}" if isinstance(val, float) else str(val)
                            st.metric(key.replace("_", " ").title(), display_val)

                st.markdown("---")
                if st.button(f"🗑️ Delete", key=f"del_{m['filename']}"):
                    del_resp = api_call(f"/delete-model/{m['filename']}", method="DELETE")
                    if del_resp and del_resp.get("success"):
                        st.success(f"Deleted {m['filename']}")
                        st.rerun()
                    else:
                        st.error("Failed to delete model.")
