"""
Student Performance Analysis Dashboard
--------------------------------------
Interactive Streamlit application for exploring the UCI Student Performance
dataset (Mathematics and Portuguese secondary school records).

Author: Shibam Kundu
"""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DATASET_FILES: Dict[str, Path] = {
    "Mathematics (student-mat.csv)": DATA_DIR / "student-mat.csv",
    "Portuguese (student-por.csv)": DATA_DIR / "student-por.csv",
}

REQUIRED_COLUMNS: List[str] = [
    "school",
    "sex",
    "age",
    "address",
    "studytime",
    "failures",
    "absences",
    "freetime",
    "goout",
    "Dalc",
    "G1",
    "G2",
    "G3",
]

STUDYTIME_LABELS: Dict[int, str] = {
    1: "1 (<2 hrs/week)",
    2: "2 (2-5 hrs/week)",
    3: "3 (5-10 hrs/week)",
    4: "4 (>10 hrs/week)",
}

PALETTE_PRIMARY = "#2563EB"
PALETTE_SECONDARY = "#0EA5E9"
PALETTE_ACCENT = "#10B981"
PALETTE_WARN = "#F59E0B"
PALETTE_DANGER = "#EF4444"

sns.set_theme(style="whitegrid", palette="muted")


# ---------------------------------------------------------------------------
# Data Loading & Validation (Separated from UI)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(file_path_str: str) -> pd.DataFrame:
    """Load a semicolon-separated student CSV dataset and validate columns."""
    file_path = Path(file_path_str)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{file_path}'. Please ensure the data/ folder is intact."
        )

    df = pd.read_csv(file_path, sep=";")
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset '{file_path.name}' is missing required columns: {missing_cols}"
        )
    return df


def apply_filters(
    df: pd.DataFrame,
    genders: List[str],
    schools: List[str],
    study_times: List[int],
    age_range: Tuple[int, int],
    addresses: List[str],
    grade_range: Tuple[int, int],
) -> pd.DataFrame:
    """Return a filtered copy of the student dataset based on sidebar selections."""
    mask = (
        df["sex"].isin(genders)
        & df["school"].isin(schools)
        & df["studytime"].isin(study_times)
        & df["age"].between(age_range[0], age_range[1])
        & df["address"].isin(addresses)
        & df["G3"].between(grade_range[0], grade_range[1])
    )
    return df.loc[mask].copy()


def compute_overview_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute core KPI metrics for the currently filtered dataset."""
    return {
        "total_students": int(len(df)),
        "avg_g3": float(df["G3"].mean()),
        "max_g3": float(df["G3"].max()),
        "min_g3": float(df["G3"].min()),
        "median_g3": float(df["G3"].median()),
        "missing_values": int(df.isnull().sum().sum()),
        "unique_records": int(len(df.drop_duplicates())),
    }


def get_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Build a structured summary table of column names, types, nulls, and uniques."""
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Count": df.notnull().sum().values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": [df[col].nunique() for col in df.columns],
        }
    )


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------
def plot_g3_histogram(df: pd.DataFrame) -> plt.Figure:
    """Plot final grade (G3) distribution histogram with KDE."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df["G3"], bins=15, kde=True, color=PALETTE_PRIMARY, ax=ax)
    ax.axvline(df["G3"].mean(), color=PALETTE_DANGER, linestyle="--", linewidth=1.5, label=f"Mean: {df['G3'].mean():.2f}")
    ax.axvline(df["G3"].median(), color=PALETTE_ACCENT, linestyle=":", linewidth=1.5, label=f"Median: {df['G3'].median():.2f}")
    ax.set_title("Distribution of Final Grades (G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Final Grade (G3, 0-20 scale)")
    ax.set_ylabel("Number of Students")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_grade_boxplots(df: pd.DataFrame) -> plt.Figure:
    """Plot side-by-side boxplots for G1, G2, and G3."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df[["G1", "G2", "G3"]], palette=[PALETTE_SECONDARY, PALETTE_PRIMARY, PALETTE_ACCENT], ax=ax)
    ax.set_title("Comparison of Examination Grades (G1, G2, G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Examination Period")
    ax.set_ylabel("Grade (0-20 scale)")
    fig.tight_layout()
    return fig


def plot_grade_frequencies(df: pd.DataFrame) -> plt.Figure:
    """Plot frequency bar chart for exact G3 scores."""
    counts = df["G3"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.barplot(x=counts.index, y=counts.values, color=PALETTE_SECONDARY, ax=ax)
    ax.set_title("Final Grade (G3) Frequency Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Final Grade (G3)")
    ax.set_ylabel("Student Count")
    fig.tight_layout()
    return fig


def plot_pass_fail(df: pd.DataFrame, pass_threshold: int) -> plt.Figure:
    """Plot pass vs. fail student counts based on an adjustable threshold."""
    status = np.where(df["G3"] >= pass_threshold, "Pass", "Fail")
    counts = pd.Series(status).value_counts().reindex(["Pass", "Fail"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette={"Pass": PALETTE_ACCENT, "Fail": PALETTE_DANGER},
        legend=False,
        ax=ax,
    )
    ax.set_title(f"Pass vs. Fail Breakdown (Threshold >= {pass_threshold})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Status")
    ax.set_ylabel("Number of Students")
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + max(counts.values) * 0.02, str(val), ha="center", fontweight="bold")
    ax.set_ylim(0, max(counts.values) * 1.12)
    fig.tight_layout()
    return fig


def plot_habit_boxplot(df: pd.DataFrame, x_col: str, title: str, x_label: str) -> plt.Figure:
    """Create a clean boxplot comparing a discrete habit/factor against G3."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    sns.boxplot(x=x_col, y="G3", data=df, color=PALETTE_SECONDARY, ax=ax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Final Grade (G3)")
    fig.tight_layout()
    return fig


def plot_absences_scatter(df: pd.DataFrame) -> plt.Figure:
    """Plot absences vs G3 scatter plot with a linear trendline."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    sns.regplot(
        x="absences",
        y="G3",
        data=df,
        scatter_kws={"alpha": 0.6, "color": PALETTE_PRIMARY},
        line_kws={"color": PALETTE_DANGER, "linewidth": 1.8},
        ci=None,
        ax=ax,
    )
    ax.set_title("School Absences vs. Final Grade (G3)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Absences")
    ax.set_ylabel("Final Grade (G3)")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, columns: List[str], title: str) -> plt.Figure:
    """Plot a correlation heatmap for selected numerical columns."""
    corr = df[columns].corr()
    size = (6.5, 5) if len(columns) <= 4 else (11, 8.5)
    fig, ax = plt.subplots(figsize=size)
    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Machine Learning Helpers (Optional Extension)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_grade_models(df: pd.DataFrame, include_prior_grades: bool) -> Dict[str, object]:
    """
    Train baseline Linear Regression and Random Forest models to predict G3.
    Separates early-term (no G1/G2) from late-term (with G1/G2) to prevent leakage.
    """
    drop_cols = ["G3"] if include_prior_grades else ["G1", "G2", "G3"]
    X = df.drop(columns=drop_cols)
    y = df["G3"]

    # "string" covers pandas 3's new string dtype; "object" covers pandas 2.
    cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression (Baseline)": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=8, random_state=42
        ),
    }

    results = []
    fitted_pipelines = {}

    for name, estimator in models.items():
        # clone() so each pipeline fits its own copy of the preprocessor.
        pipe = Pipeline(steps=[("prep", clone(preprocessor)), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results.append(
            {
                "Model": name,
                "R2 Score": round(float(r2_score(y_test, preds)), 4),
                "MAE (Grade Points)": round(float(mean_absolute_error(y_test, preds)), 4),
                "RMSE (Grade Points)": round(float(root_mean_squared_error(y_test, preds)), 4),
            }
        )
        fitted_pipelines[name] = pipe

    # Extract feature importances from Random Forest
    rf_pipe = fitted_pipelines["Random Forest Regressor"]
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(10)
    )

    return {
        "metrics": pd.DataFrame(results),
        "importance": importance_df,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


# ---------------------------------------------------------------------------
# UI Styling & Page Sections
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean, subtle styling for KPI cards and headers."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 12px 16px;
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(df: pd.DataFrame) -> Tuple[str, pd.DataFrame, str]:
    """Render sidebar navigation, dataset selector, and interactive filters."""
    st.sidebar.title("Navigation & Filters")

    # key="dataset_selector" binds this widget to st.session_state, so main()
    # can load the chosen dataset at the top of the next rerun automatically.
    dataset_choice = st.sidebar.selectbox(
        "Dataset",
        options=list(DATASET_FILES.keys()),
        key="dataset_selector",
        help="Mathematics (395 students) is the primary dataset.",
    )

    section = st.sidebar.radio(
        "Dashboard Section",
        options=[
            "1. Overview",
            "2. Data Exploration",
            "3. Academic Performance",
            "4. Study Habits Analysis",
            "5. Correlation Analysis",
            "6. Student Records",
            "7. Insights & Conclusions",
            "8. Grade Prediction (ML)",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Interactive Filters")

    all_genders = sorted(df["sex"].unique().tolist())
    genders = st.sidebar.multiselect("Gender (sex)", options=all_genders, default=all_genders)

    all_schools = sorted(df["school"].unique().tolist())
    schools = st.sidebar.multiselect("School", options=all_schools, default=all_schools)

    all_study = sorted(df["studytime"].unique().tolist())
    study_times = st.sidebar.multiselect(
        "Study Time",
        options=all_study,
        default=all_study,
        format_func=lambda x: STUDYTIME_LABELS.get(x, str(x)),
    )

    all_addresses = sorted(df["address"].unique().tolist())
    addresses = st.sidebar.multiselect(
        "Address (U = Urban, R = Rural)",
        options=all_addresses,
        default=all_addresses,
    )

    min_age, max_age = int(df["age"].min()), int(df["age"].max())
    age_range = st.sidebar.slider("Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age))

    min_g3, max_g3 = int(df["G3"].min()), int(df["G3"].max())
    grade_range = st.sidebar.slider("Final Grade (G3) Range", min_value=min_g3, max_value=max_g3, value=(min_g3, max_g3))

    filtered_df = apply_filters(
        df=df,
        genders=genders,
        schools=schools,
        study_times=study_times,
        age_range=age_range,
        addresses=addresses,
        grade_range=grade_range,
    )

    st.sidebar.caption(f"Showing **{len(filtered_df)}** of **{len(df)}** students.")
    return section, filtered_df, dataset_choice


def render_overview(df: pd.DataFrame) -> None:
    """Section 1: High-level KPIs and grade overview."""
    st.header("Overview")
    st.write("Summary of key academic metrics for the currently selected student cohort.")

    metrics = compute_overview_metrics(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", f"{metrics['total_students']}")
    c2.metric("Average Final Grade (G3)", f"{metrics['avg_g3']:.2f} / 20")
    c3.metric("Highest Final Grade", f"{metrics['max_g3']:.0f}")
    c4.metric("Lowest Final Grade", f"{metrics['min_g3']:.0f}")

    c5, c6, c7, _ = st.columns(4)
    c5.metric("Median Final Grade", f"{metrics['median_g3']:.2f}")
    c6.metric("Missing Values", f"{metrics['missing_values']}")
    c7.metric("Unique Student Records", f"{metrics['unique_records']}")

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        fig_hist = plot_g3_histogram(df)
        st.pyplot(fig_hist)
        plt.close(fig_hist)
    with col_right:
        fig_box = plot_grade_boxplots(df)
        st.pyplot(fig_box)
        plt.close(fig_box)


def render_data_exploration(df: pd.DataFrame) -> None:
    """Section 2: Dataset preview, schema, summary stats, and feature exploration."""
    st.header("Data Exploration")

    st.subheader("Dataset Preview")
    if len(df) > 1:
        preview_rows = st.slider(
            "Number of preview rows",
            min_value=1,
            max_value=min(50, len(df)),
            value=min(10, len(df)),
        )
        st.dataframe(df.head(preview_rows), width="stretch")
    else:
        # A slider needs min_value < max_value; with a single row just show it.
        st.dataframe(df, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Column Information & Missing Values")
        st.dataframe(get_column_summary(df), width="stretch", height=340)
    with col_b:
        st.subheader("Duplicate & Missing Check")
        dup_count = int(df.duplicated().sum())
        miss_count = int(df.isnull().sum().sum())
        st.info(f"**Missing values across all columns:** {miss_count}")
        st.info(f"**Exact duplicate rows:** {dup_count}")
        st.subheader("Statistical Summary (Numerical)")
        st.dataframe(df.describe().T.round(2), width="stretch", height=210)

    st.divider()
    st.subheader("Feature Explorer")
    selected_col = st.selectbox("Select a column to inspect", options=df.columns.tolist())

    if pd.api.types.is_numeric_dtype(df[selected_col]):
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.histplot(df[selected_col], kde=True, color=PALETTE_PRIMARY, ax=ax)
        ax.set_title(f"Distribution of {selected_col}", fontweight="bold")
        ax.set_xlabel(selected_col)
        ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        counts = df[selected_col].value_counts()
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.barplot(x=counts.index.astype(str), y=counts.values, color=PALETTE_SECONDARY, ax=ax)
        ax.set_title(f"Category Counts for {selected_col}", fontweight="bold")
        ax.set_xlabel(selected_col)
        ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_academic_performance(df: pd.DataFrame) -> None:
    """Section 3: G1/G2/G3 comparison, grade frequencies, and adjustable pass/fail."""
    st.header("Academic Performance")

    pass_threshold = st.slider(
        "Pass Threshold (Adjustable Assumption, 0-20 scale)",
        min_value=1,
        max_value=20,
        value=10,
        help="10/20 is a common passing benchmark in European 20-point grading systems, treated here as an adjustable assumption.",
    )
    st.caption(
        f"Note: A pass threshold of **{pass_threshold}/20** is used as an adjustable analytical assumption, not a universal institutional rule."
    )

    pass_count = int((df["G3"] >= pass_threshold).sum())
    pass_rate = (pass_count / len(df)) * 100
    mode_g3 = df["G3"].mode().tolist()
    mode_str = ", ".join(str(m) for m in mode_g3)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Average G1", f"{df['G1'].mean():.2f}")
    m2.metric("Average G2", f"{df['G2'].mean():.2f}")
    m3.metric("Average G3", f"{df['G3'].mean():.2f}")
    m4.metric("Pass Rate (Assumed)", f"{pass_rate:.1f}% ({pass_count}/{len(df)})")

    st.write(f"**Most frequent G3 grade(s):** {mode_str}")

    col1, col2 = st.columns(2)
    with col1:
        fig_hist = plot_g3_histogram(df)
        st.pyplot(fig_hist)
        plt.close(fig_hist)
    with col2:
        fig_box = plot_grade_boxplots(df)
        st.pyplot(fig_box)
        plt.close(fig_box)

    col3, col4 = st.columns(2)
    with col3:
        fig_freq = plot_grade_frequencies(df)
        st.pyplot(fig_freq)
        plt.close(fig_freq)
    with col4:
        fig_pf = plot_pass_fail(df, pass_threshold)
        st.pyplot(fig_pf)
        plt.close(fig_pf)


def render_study_habits(df: pd.DataFrame) -> None:
    """Section 4: Study habits, absences, failures, free time, going out, and Dalc."""
    st.header("Study Habits & Behavioral Factors")

    col1, col2 = st.columns(2)
    with col1:
        fig1 = plot_habit_boxplot(
            df,
            x_col="studytime",
            title="Study Time vs. Final Grade (G3)",
            x_label="Study Time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)",
        )
        st.pyplot(fig1)
        plt.close(fig1)

        study_summary = (
            df.groupby("studytime")["G3"]
            .agg(["count", "mean", "median"])
            .rename(index=STUDYTIME_LABELS)
            .round(2)
        )
        st.dataframe(study_summary, width="stretch")

    with col2:
        fig2 = plot_absences_scatter(df)
        st.pyplot(fig2)
        plt.close(fig2)

        abs_corr = df["absences"].corr(df["G3"])
        st.caption(
            f"Linear correlation between absences and G3 in current selection: **{abs_corr:.3f}**"
            if pd.notna(abs_corr)
            else "Correlation not defined for constant values."
        )

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        fig3 = plot_habit_boxplot(df, "failures", "Past Class Failures vs. Final Grade (G3)", "Number of Past Failures")
        st.pyplot(fig3)
        plt.close(fig3)
    with col4:
        fig4 = plot_habit_boxplot(df, "freetime", "Free Time vs. Final Grade (G3)", "Free Time After School (1 = Very Low, 5 = Very High)")
        st.pyplot(fig4)
        plt.close(fig4)

    col5, col6 = st.columns(2)
    with col5:
        fig5 = plot_habit_boxplot(df, "goout", "Going Out With Friends vs. Final Grade (G3)", "Going Out Frequency (1 = Very Low, 5 = Very High)")
        st.pyplot(fig5)
        plt.close(fig5)
    with col6:
        fig6 = plot_habit_boxplot(df, "Dalc", "Workday Alcohol Consumption (Dalc) vs. Final Grade (G3)", "Workday Alcohol Consumption (1 = Very Low, 5 = Very High)")
        st.pyplot(fig6)
        plt.close(fig6)
        st.caption(
            "Interpretation note: Self-reported behavioral variables (such as Dalc and goout) reflect observational survey patterns and do not establish causal effects."
        )


def render_correlation_analysis(df: pd.DataFrame) -> None:
    """Section 5: Correlation heatmaps and strongest positive/negative relationships."""
    st.header("Correlation Analysis")
    st.info("Reminder: Correlation measures linear association between variables and does **not** imply causation.")

    scope = st.radio(
        "Correlation Scope",
        options=["Core Grades (G1, G2, G3)", "All Numerical Features"],
        horizontal=True,
    )

    if scope == "Core Grades (G1, G2, G3)":
        cols = ["G1", "G2", "G3"]
        fig = plot_correlation_heatmap(df, cols, "Grade Correlation Heatmap (G1, G2, G3)")
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(df[cols].corr().round(4), width="stretch")
    else:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        fig = plot_correlation_heatmap(df, num_cols, "Numerical Features Correlation Heatmap")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Top Correlations with Final Grade (G3)")
    num_df = df.select_dtypes(include=[np.number])
    g3_corr = num_df.corr()["G3"].drop("G3").dropna().sort_values(ascending=False)

    if g3_corr.empty:
        st.caption("Correlations with G3 are undefined because G3 has zero variance in the current selection.")
        return

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.write("**Strongest Positive Correlations**")
        st.dataframe(g3_corr.head(5).round(4).rename("Correlation with G3"), width="stretch")
    with col_neg:
        st.write("**Strongest Negative Correlations**")
        st.dataframe(g3_corr.tail(5).sort_values().round(4).rename("Correlation with G3"), width="stretch")


def render_student_records(df: pd.DataFrame) -> None:
    """Section 6: Searchable, sortable student records with CSV download."""
    st.header("Student Records")

    search_query = st.text_input(
        "Search records (matches any text column such as school, sex, address, Mjob, Fjob, reason, guardian)",
        placeholder="e.g., teacher, GP, course...",
    ).strip().lower()

    display_df = df.copy()
    if search_query:
        text_cols = display_df.select_dtypes(include=["object", "category", "string"]).columns
        mask = display_df[text_cols].apply(
            lambda col: col.astype(str).str.lower().str.contains(search_query, na=False, regex=False)
        ).any(axis=1)
        display_df = display_df.loc[mask]

    st.write(f"Displaying **{len(display_df)}** matching records (click any column header to sort).")
    st.dataframe(display_df, width="stretch", height=420)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Records as CSV",
        data=csv_bytes,
        file_name="filtered_student_performance.csv",
        mime="text/csv",
    )


def render_insights(df: pd.DataFrame) -> None:
    """Section 7: Dynamic insights derived strictly from the currently filtered data."""
    st.header("Insights & Conclusions")
    st.caption("All metrics below are computed dynamically from your currently selected filters.")

    metrics = compute_overview_metrics(df)
    g1_g3_corr = df["G1"].corr(df["G3"])
    g2_g3_corr = df["G2"].corr(df["G3"])
    g1_corr_str = f"{g1_g3_corr:.3f}" if pd.notna(g1_g3_corr) else "N/A"
    g2_corr_str = f"{g2_g3_corr:.3f}" if pd.notna(g2_g3_corr) else "N/A"
    study_means = df.groupby("studytime")["G3"].mean()
    best_study = int(study_means.idxmax())
    best_study_mean = float(study_means.max())
    fail_means = df.groupby("failures")["G3"].mean()

    st.markdown(
        f"""
        - **Cohort Size & Central Tendency:** The current selection contains **{metrics['total_students']}** students
          with an average final grade (**G3**) of **{metrics['avg_g3']:.2f}**, a median of **{metrics['median_g3']:.2f}**,
          and a range from **{metrics['min_g3']:.0f}** to **{metrics['max_g3']:.0f}**.
        - **Grade Progression:** First-period (**G1** mean: **{df['G1'].mean():.2f}**) and second-period (**G2** mean: **{df['G2'].mean():.2f}**)
          grades show strong positive linear associations with **G3**
          (`G1-G3 r = {g1_corr_str}`, `G2-G3 r = {g2_corr_str}`).
        - **Study Time Pattern:** Within this filtered cohort, study time category **{STUDYTIME_LABELS.get(best_study, best_study)}**
          has the highest average final grade at **{best_study_mean:.2f}**.
        - **Past Failures:** Students with `0` past failures average **{fail_means.get(0, np.nan):.2f}** on G3
          {"compared to lower averages when prior failures are present." if len(fail_means) > 1 else "."}
        """
    )

    st.subheader("Methodological Limitations")
    st.markdown(
        """
        - **Observational Data:** This dataset comes from two Portuguese secondary schools and reflects observational associations rather than causal proof.
        - **Zero-Grade Values:** A `G3 = 0` score may represent either failing performance or an absent/ungraded final exam; context matters when interpreting zeros.
        """
    )


def render_ml_extension(df: pd.DataFrame) -> None:
    """Section 8: Optional Scikit-learn grade prediction with explicit leakage control."""
    st.header("Final Grade (G3) Prediction — Optional ML Extension")
    st.write(
        "Compare a baseline **Linear Regression** model against a **Random Forest Regressor** using an 80/20 train-test split."
    )

    if len(df) < 30:
        st.warning("At least 30 student records are required to train and evaluate a reliable train/test split. Broaden your sidebar filters.")
        return

    scenario = st.radio(
        "Prediction Scenario (Data Leakage Control)",
        options=[
            "Early-Term Scenario (Exclude G1 and G2 — no prior exam grades)",
            "Late-Term Scenario (Include G1 and G2 — prior period grades available)",
        ],
    )
    include_prior = scenario.startswith("Late-Term")

    if not include_prior:
        st.info(
            "**No-Leakage Early Prediction:** `G1` and `G2` are excluded because they are not yet known at the start of the term. "
            "Expect modest R² scores, showing that demographics and habits alone do not deterministically predict grades."
        )
    else:
        st.info(
            "**Late-Term Prediction:** `G1` and `G2` are included. Because `G2` is strongly correlated with `G3`, accuracy is much higher, "
            "but this model is only valid once `G1` and `G2` have already been recorded."
        )

    ml_output = train_grade_models(df, include_prior_grades=include_prior)
    st.caption(f"Train samples: **{ml_output['train_size']}** | Test samples: **{ml_output['test_size']}**")

    st.subheader("Model Comparison on Held-Out Test Set")
    st.dataframe(ml_output["metrics"], width="stretch")

    st.subheader("Top 10 Most Important Features (Random Forest)")
    imp_df = ml_output["importance"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.barplot(x="Importance", y="Feature", data=imp_df, color=PALETTE_PRIMARY, ax=ax)
    ax.set_title("Random Forest Feature Importance", fontweight="bold")
    ax.set_xlabel("Relative Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.warning(
        "Model Limitation: These models estimate statistical patterns in historical data and cannot predict individual student success with certainty."
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Student Performance Analysis",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    st.title("Student Performance Analysis Dashboard")
    st.caption("Exploratory Data Analysis & Interactive Insights on UCI Secondary School Student Data")

    # The dataset selectbox (key="dataset_selector", rendered in the sidebar)
    # writes the user's choice into session_state and Streamlit reruns this
    # script, so reading it here loads the correct dataset before any filter
    # widget is created. Default to Mathematics on the very first run.
    default_key = list(DATASET_FILES.keys())[0]
    st.session_state.setdefault("dataset_selector", default_key)
    selected_key = st.session_state["dataset_selector"]

    try:
        df = load_dataset(str(DATASET_FILES[selected_key]))
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Error loading dataset: {exc}")
        st.stop()

    section, filtered_df, _dataset_choice = render_sidebar(df)

    if filtered_df.empty:
        st.warning("No student records match the current filter criteria. Please adjust your sidebar filters.")
        st.stop()

    if section == "1. Overview":
        render_overview(filtered_df)
    elif section == "2. Data Exploration":
        render_data_exploration(filtered_df)
    elif section == "3. Academic Performance":
        render_academic_performance(filtered_df)
    elif section == "4. Study Habits Analysis":
        render_study_habits(filtered_df)
    elif section == "5. Correlation Analysis":
        render_correlation_analysis(filtered_df)
    elif section == "6. Student Records":
        render_student_records(filtered_df)
    elif section == "7. Insights & Conclusions":
        render_insights(filtered_df)
    elif section == "8. Grade Prediction (ML)":
        render_ml_extension(filtered_df)


if __name__ == "__main__":
    main()
