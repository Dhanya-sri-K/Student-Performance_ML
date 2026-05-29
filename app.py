"""Streamlit dashboard — Student Performance Predictor."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR, TARGET_REGRESSION
from src.data_loader import load_students
from src.predict import (
    build_input_row,
    load_feature_importance,
    load_metrics,
    predict_category,
    predict_score,
)
from src.recommendations import generate_recommendations

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="📊",
    layout="wide",
)

st.title("Student Performance Predictor")
st.caption(
    "ML-powered insights for academic performance prediction, analytics, and recommendations."
)


@st.cache_data
def get_data():
    return load_students()


def ensure_models():
    if not (MODELS_DIR / "reg_best.joblib").exists():
        st.warning("Models not trained yet. Run training from the sidebar.")
        return False
    return True


df = get_data()
models_ready = ensure_models()

with st.sidebar:
    st.header("Controls")
    if st.button("Train / Retrain models"):
        with st.spinner("Training models…"):
            from src.train import train_all

            metrics = train_all(df)
            st.session_state["last_metrics"] = metrics
            st.cache_data.clear()
            st.success("Training complete.")
            st.rerun()

    model_choice = st.selectbox(
        "Regression model",
        ["best", "linear_regression", "random_forest", "gradient_boosting"],
        index=0,
    )

tab_overview, tab_eda, tab_predict, tab_compare, tab_importance, tab_metrics = st.tabs(
    [
        "Overview",
        "Dataset & EDA",
        "Predict",
        "Compare",
        "Feature importance",
        "Model accuracy",
    ]
)

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(df))
    c2.metric("Avg performance", f"{df[TARGET_REGRESSION].mean():.1f}")
    c3.metric("At risk (<50)", int((df[TARGET_REGRESSION] < 50).sum()))
    c4.metric("Excellent (≥85)", int((df[TARGET_REGRESSION] >= 85).sum()))
    st.subheader("Performance distribution")
    fig = px.histogram(df, x=TARGET_REGRESSION, nbins=30, color_discrete_sequence=["#4C78A8"])
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Category breakdown")
    cat_counts = df["performance_category"].value_counts().reset_index()
    cat_counts.columns = ["category", "count"]
    st.plotly_chart(
        px.pie(cat_counts, names="category", values="count", hole=0.35),
        use_container_width=True,
    )

with tab_eda:
    st.subheader("Explore dataset")
    st.dataframe(df.head(100), use_container_width=True)
    col_a, col_b = st.columns(2)
    numeric_cols = [
        "study_hours",
        "attendance_percent",
        "sleep_hours",
        "previous_score",
        "assignments_completed_percent",
        TARGET_REGRESSION,
    ]
    with col_a:
        x_var = st.selectbox("X axis", numeric_cols, index=0)
    with col_b:
        y_var = st.selectbox("Y axis", numeric_cols, index=len(numeric_cols) - 1)
    st.plotly_chart(
        px.scatter(df, x=x_var, y=y_var, color="performance_category", opacity=0.7),
        use_container_width=True,
    )
    st.plotly_chart(
        px.box(df, x="parental_education", y=TARGET_REGRESSION, points="outliers"),
        use_container_width=True,
    )
    corr = df[numeric_cols].corr()
    st.plotly_chart(
        px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r"),
        use_container_width=True,
    )

with tab_predict:
    st.subheader("Interactive prediction form")
    left, right = st.columns(2)
    with left:
        gender = st.selectbox("Gender", df["gender"].unique())
        parental_education = st.selectbox(
            "Parental education", sorted(df["parental_education"].unique())
        )
        lunch_type = st.selectbox("Lunch type", df["lunch_type"].unique())
        study_hours = st.slider("Study hours (daily)", 0.5, 12.0, 5.0, 0.5)
        attendance = st.slider("Attendance (%)", 60, 100, 85)
        sleep_hours = st.slider("Sleep hours", 4.0, 10.0, 7.0, 0.5)
    with right:
        previous_score = st.slider("Previous exam score", 40, 95, 70)
        assignments = st.slider("Assignments completed (%)", 50, 100, 80)
        extracurricular = st.checkbox("Extracurricular activities")
        tutoring = st.checkbox("Receiving tutoring")
        internet_access = st.checkbox("Reliable internet access", value=True)

    if st.button("Predict performance", type="primary"):
        if not models_ready:
            st.error("Train models first using the sidebar button.")
        else:
            row = build_input_row(
                gender=gender,
                parental_education=parental_education,
                lunch_type=lunch_type,
                study_hours=study_hours,
                attendance_percent=attendance,
                sleep_hours=sleep_hours,
                previous_score=previous_score,
                assignments_completed_percent=assignments,
                extracurricular=int(extracurricular),
                tutoring=int(tutoring),
                internet_access=int(internet_access),
            )
            score = predict_score(row, model_choice if model_choice != "best" else "best")
            category = predict_category(row)
            st.success(f"Predicted score: **{score:.1f}** / 100")
            st.info(f"Predicted category: **{category}**")
            tips = generate_recommendations(
                study_hours, attendance, sleep_hours, previous_score, assignments, score
            )
            st.subheader("Recommendations for improvement")
            for tip in tips:
                st.markdown(
                    f"- **{tip['area']}** ({tip['priority']} priority): {tip['suggestion']}"
                )

with tab_compare:
    st.subheader("Comparative analytics")
    mode = st.radio("Compare by", ["Category", "Gender", "Parental education"], horizontal=True)
    group_col = {
        "Category": "performance_category",
        "Gender": "gender",
        "Parental education": "parental_education",
    }[mode]
    agg = df.groupby(group_col)[TARGET_REGRESSION].agg(["mean", "min", "max", "count"]).reset_index()
    agg.columns = [group_col, "mean_score", "min_score", "max_score", "student_count"]
    st.plotly_chart(
        px.bar(agg, x=group_col, y="mean_score", color=group_col, title="Average performance by group"),
        use_container_width=True,
    )
    st.dataframe(agg, use_container_width=True)
    st.subheader("Compare two students")
    id_a = st.selectbox("Student A", df["student_id"])
    id_b = st.selectbox("Student B", df["student_id"], index=min(1, len(df) - 1))
    sa, sb = df[df["student_id"] == id_a].iloc[0], df[df["student_id"] == id_b].iloc[0]
    compare_metrics = [
        "study_hours",
        "attendance_percent",
        "previous_score",
        TARGET_REGRESSION,
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(name=id_a, x=compare_metrics, y=[sa[m] for m in compare_metrics]))
    fig.add_trace(go.Bar(name=id_b, x=compare_metrics, y=[sb[m] for m in compare_metrics]))
    fig.update_layout(barmode="group", title="Side-by-side comparison")
    st.plotly_chart(fig, use_container_width=True)

with tab_importance:
    st.subheader("Feature importance")
    imp_name = st.selectbox(
        "Model",
        ["random_forest", "gradient_boosting"],
        index=0,
    )
    importance = load_feature_importance(imp_name)
    if importance:
        imp_df = pd.DataFrame(
            {"feature": list(importance.keys()), "importance": list(importance.values())}
        ).sort_values("importance", ascending=True)
        st.plotly_chart(
            px.bar(imp_df, x="importance", y="feature", orientation="h"),
            use_container_width=True,
        )
    else:
        st.info("Train models to view feature importance (tree-based models).")

with tab_metrics:
    st.subheader("Model accuracy report")
    metrics = load_metrics()
    if not metrics:
        st.info("No metrics yet. Click **Train / Retrain models** in the sidebar.")
    else:
        st.markdown("### Regression (predicted score)")
        reg_df = pd.DataFrame(metrics.get("regression", {})).T
        st.dataframe(reg_df, use_container_width=True)
        st.markdown(f"**Best model:** `{metrics.get('best_regression', 'N/A')}`")
        if "classification" in metrics:
            st.markdown("### Classification (performance category)")
            cls_rows = []
            for name, vals in metrics["classification"].items():
                cls_rows.append(
                    {
                        "model": name,
                        "accuracy": vals["accuracy"],
                        "f1_macro": vals["f1_macro"],
                    }
                )
            st.dataframe(pd.DataFrame(cls_rows), use_container_width=True)
