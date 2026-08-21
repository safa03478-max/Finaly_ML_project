# -*- coding: utf-8 -*-
"""
ML Studio Pro — Interactive Machine Learning GUI
====================================================
A professional, dataset-agnostic Streamlit application. Every top-level
section groups several related sub-pages (tabs) so the whole pipeline is
covered without leaving the section:

  1. Home
  2. Data            -> Upload | Overview | Duplicates & Constant Features |
                        Inconsistent Values | Invalid Values
  3. Visualization   -> Univariate | Bivariate | Categorical | Correlation
  4. Preprocessing   -> Encoding | Normalization | Missing Values | Outliers |
                        Transformation | Feature Selection/PCA | Imbalanced Data
  5. Modeling        -> Train a Model | Hyperparameter Tuning (GridSearchCV) |
                        Compare All Models | Select & Save Best Model |
                        Model Evaluation | Inference
  6. Export

Run with:
    streamlit run app.py
"""

import io
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.preprocessing import (
    LabelEncoder, StandardScaler, MinMaxScaler, OneHotEncoder,
    PolynomialFeatures, PowerTransformer,
)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.feature_selection import RFE
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
)
from scipy import stats

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ============================================================================
# PAGE CONFIG & THEME
# ============================================================================
st.set_page_config(page_title="ML Studio Pro", page_icon="🧬", layout="wide",
                    initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }

    :root {
        --ink: #0E1420;
        --panel: #121A2B;
        --accent: #23D5C4;
        --accent2: #6E7BFF;
        --muted: #8792A6;
    }

    .stApp { background: linear-gradient(180deg, #0B1120 0%, #0E1420 100%); }
    section[data-testid="stSidebar"] { background: #0B1120; border-right: 1px solid #1E2A3F; }
    section[data-testid="stSidebar"] * { color: #D7DCE5 !important; }

    .main .block-container { padding-top: 2rem; max-width: 1200px; }

    h1, h2, h3, h4, p, label, span, div { color: #E7EAF0; }

    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #1E2A3F; }
    .stTabs [data-baseweb="tab"] {
        background: transparent; border-radius: 8px 8px 0 0; color: #8792A6;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        color: #23D5C4 !important; border-bottom: 2px solid #23D5C4;
    }

    div[data-testid="stMetric"] {
        background: #121A2B; border: 1px solid #1E2A3F; border-radius: 12px;
        padding: 0.8rem 1rem;
    }

    .stButton > button {
        border-radius: 8px; border: 1px solid #23D5C4; color: #23D5C4;
        background: transparent; font-weight: 600;
    }
    .stButton > button:hover { background: #23D5C4; color: #0B1120; border-color: #23D5C4; }

    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        background: #16233A; border: 1px solid #23D5C4; color: #23D5C4;
        font-size: 0.75rem; font-weight: 600; margin-right: 6px;
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# SESSION STATE
# ============================================================================
DEFAULTS = {
    "df": None, "df_raw": None, "df_model": None, "filename": None,
    "upload_signature": None,
    "target_col": None, "problem_type": None, "protected_target": None,
    "X_train": None, "X_test": None, "y_train": None, "y_test": None,
    "model": None, "model_name": None, "trained_features": None, "active_model_source": None,
    "target_encoder": None,
    "history": [],
    "compare_results": {},          # {model_name: {"metrics": {...}, "model": obj}}
    "compare_problem_type": None,
    "compare_features": None, "compare_target": None,
    "compare_split": None, "compare_target_encoder": None,
    "compare_primary_metric": "F1-score",
    "best_model_name": None,
    "gridsearch_best_params": None,
    "gridsearch_result": None,
    "resampling_method": "None",
    "km_eval": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def log_step(msg: str):
    st.session_state.history.append(msg)


def get_df():
    return st.session_state.df


def require_data():
    if st.session_state.df is None:
        st.warning("⚠️ Please upload a dataset first in **Data → Upload**.")
        st.stop()


# Safe clustering metric helper: silhouette is O(n^2) in samples and can
# allocate huge pairwise-distance matrices on large datasets. Use a fixed
# stratified-independent random sample for silhouette while keeping CH/DB
# on the full data when feasible.
def safe_silhouette_score(X, labels, max_samples=1000, random_state=42):
    labels_arr = np.asarray(labels)
    if len(np.unique(labels_arr)) < 2 or len(labels_arr) < 2:
        return np.nan
    sample_size = min(int(max_samples), X.shape[0])
    return float(
        silhouette_score(
            X,
            labels_arr,
            sample_size=sample_size,
            random_state=random_state,
        )
    )


def numeric_cols(df):
    return df.select_dtypes(include=np.number).columns.tolist()


def categorical_cols(df):
    return df.select_dtypes(exclude=np.number).columns.tolist()


def get_model_df():
    """Clean/raw modeling source. Global preprocessing previews never overwrite it."""
    return st.session_state.df_model if st.session_state.df_model is not None else st.session_state.df


def invalidate_model_state():
    for key in [
        "X_train", "X_test", "y_train", "y_test", "model", "model_name",
        "trained_features", "active_model_source", "target_col", "target_encoder", "best_model_name",
        "compare_split", "compare_target_encoder", "gridsearch_result", "gridsearch_best_params",
    ]:
        st.session_state[key] = DEFAULTS.get(key)
    st.session_state.compare_results = {}
    st.session_state.compare_problem_type = None
    st.session_state.compare_features = None
    st.session_state.compare_target = None
    st.session_state.km_eval = None


def commit_cleaning(new_df, message):
    """Commit row/column data-quality fixes to both working and modeling datasets."""
    new_df = new_df.copy()
    st.session_state.df_model = new_df.copy()
    st.session_state.df = new_df.copy()
    invalidate_model_state()
    log_step(message)


def protected_feature_columns(df, numeric=True):
    cols = numeric_cols(df) if numeric else categorical_cols(df)
    protected = st.session_state.get("protected_target")
    return [c for c in cols if c != protected]


def prepare_supervised_xy(df, features, target):
    """Drop rows with missing targets only. Feature NaNs are handled inside the fitted pipeline."""
    work = df[features + [target]].copy()
    missing_target = work[target].isna()
    dropped = int(missing_target.sum())
    if dropped:
        work = work.loc[~missing_target].copy()
        st.info(f"ℹ️ Dropped {dropped} row(s) with a missing target. Targets are never imputed.")
    return work[features], work[target]


def safe_split(X, y, problem_type, test_size):
    stratify = None
    if problem_type == "Classification":
        counts = pd.Series(y).value_counts(dropna=False)
        if len(counts) > 1 and counts.min() >= 2:
            stratify = y
    try:
        return train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )
    except ValueError:
        return train_test_split(X, y, test_size=test_size, random_state=42)


def encode_classification_target(y_train, y_test):
    enc = LabelEncoder()
    y_train_enc = pd.Series(enc.fit_transform(pd.Series(y_train).astype(str)), index=y_train.index)
    try:
        y_test_enc = pd.Series(enc.transform(pd.Series(y_test).astype(str)), index=y_test.index)
    except ValueError as exc:
        raise ValueError(
            "The test split contains a class that was not present in training. "
            "Use a larger dataset/test split or ensure each class has at least two rows."
        ) from exc
    return y_train_enc, y_test_enc, enc


def model_needs_scaling(model_name):
    return model_name in {
        "Logistic Regression", "SVM", "K-Nearest Neighbors", "Neural Network (MLP)",
        "Linear Regression (Multilinear)", "KNN Regressor", "SVR"
    }


def build_preprocessor(X, scale_numeric=True):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    transformers = []
    if num:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(num_steps), num))
    if cat:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", cat_pipe, cat))
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def build_model_pipeline(model_name, estimator, X, problem_type):
    """Leak-safe pipeline: fit imputers/encoders/scalers on training folds only."""
    preprocessor = build_preprocessor(X, scale_numeric=model_needs_scaling(model_name))
    steps = [("preprocessor", preprocessor)]

    if problem_type == "Classification":
        method = st.session_state.get("resampling_method", "None")
        if method != "None":
            try:
                from imblearn.pipeline import Pipeline as ImbPipeline
                if method == "SMOTE":
                    from imblearn.over_sampling import SMOTE
                    sampler = SMOTE(random_state=42)
                else:
                    from imblearn.under_sampling import RandomUnderSampler
                    sampler = RandomUnderSampler(random_state=42)
                return ImbPipeline(steps + [("sampler", sampler), ("model", estimator)])
            except ImportError:
                st.warning("imbalanced-learn is not installed; training without resampling.")

    return Pipeline(steps + [("model", estimator)])


def decode_target(values, encoder):
    arr = np.asarray(values)
    if encoder is None:
        return arr
    return encoder.inverse_transform(arr.astype(int))


SLOW_ON_LARGE_DATA = {"SVM", "SVR", "Neural Network (MLP)"}


def speed_guard(n_rows, key_prefix, algo_name=None):
    """
    For large datasets, offers to train on a random sample instead of the full
    data. Returns the sample size to use, or None to use all rows.
    SVM in particular scales badly (roughly O(n^2)-O(n^3)) and is the most
    common cause of a run that never seems to finish.
    """
    LARGE_THRESHOLD = 15000
    if n_rows <= LARGE_THRESHOLD:
        return None

    is_slow_algo = algo_name in SLOW_ON_LARGE_DATA
    default_on = is_slow_algo
    label = f"⚡ Speed up training: sample rows instead of using all {n_rows:,}"
    if is_slow_algo:
        st.warning(
            f"⚠️ **{algo_name}** scales poorly on large datasets and can run for a "
            f"very long time (even 30+ minutes) on {n_rows:,} rows. Sampling is "
            "strongly recommended."
        )
    use_sample = st.checkbox(label, value=default_on, key=f"{key_prefix}_speed_toggle")
    if not use_sample:
        return None
    cap = min(n_rows, 15000 if is_slow_algo else 30000)
    return st.slider("Rows to sample", 500, n_rows, cap, step=500, key=f"{key_prefix}_speed_n")


def apply_speed_sample(df, sample_n, key_prefix):
    if sample_n is None or sample_n >= df.shape[0]:
        return df
    sampled = df.sample(n=sample_n, random_state=42)
    log_step(f"Sampled {sample_n:,} of {df.shape[0]:,} rows for faster training ({key_prefix})")
    return sampled


def section_header(icon, title, subtitle):
    st.markdown(f"## {icon} {title}")
    st.caption(subtitle)
    st.divider()


# ============================================================================
# MODEL REGISTRIES (shared across Train / Tuning / Compare pages)
# ============================================================================
def build_classifiers():
    reg = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(probability=True),
        "Random Forest": RandomForestClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Bayesian Classifier (Naive Bayes)": GaussianNB(),
        "Neural Network (MLP)": MLPClassifier(max_iter=500, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        reg["XGBoost"] = XGBClassifier(random_state=42, eval_metric="logloss")
    return reg


def build_regressors():
    reg = {
        "Linear Regression (Multilinear)": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(random_state=42, n_estimators=200),
        "KNN Regressor": KNeighborsRegressor(),
        "SVR": SVR(),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
    }
    if XGBOOST_AVAILABLE:
        reg["XGBoost Regressor"] = XGBRegressor(random_state=42)
    return reg

CLASSIFIER_PARAM_GRIDS = {
    "Decision Tree": {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]},
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
    "SVM": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]},
    "Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [5, 10, None]},
    "K-Nearest Neighbors": {"n_neighbors": [3, 5, 7, 9]},
    "Bayesian Classifier (Naive Bayes)": {"var_smoothing": [1e-9, 1e-8, 1e-7]},
    "Neural Network (MLP)": {"hidden_layer_sizes": [(50,), (100,), (50, 50)],
                              "alpha": [0.0001, 0.001, 0.01]},
    "XGBoost": {"n_estimators": [100, 200], "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1, 0.3]},
}

REGRESSOR_PARAM_GRIDS = {
    "Linear Regression (Multilinear)": {"fit_intercept": [True, False]},
    "Decision Tree Regressor": {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]},
    "Random Forest Regressor": {"n_estimators": [100, 200, 300], "max_depth": [5, 10, None]},
    "KNN Regressor": {"n_neighbors": [3, 5, 7, 9]},
    "SVR": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]},
    "Gradient Boosting Regressor": {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
    "XGBoost Regressor": {"n_estimators": [100, 200], "max_depth": [3, 5, 7],
                           "learning_rate": [0.01, 0.1, 0.3]},
}


def missing_values_widget(key_prefix):
    """Renders the 'how to handle missing values' control and returns the choice."""
    return st.radio(
        "If the selected columns contain missing values",
        ["Stop and show an error", "Drop rows with missing values",
         "Auto-impute (mean for numeric, most-frequent for categorical)"],
        index=2, horizontal=True, key=f"{key_prefix}_na_choice",
    )


def apply_missing_strategy(X, y, choice, key_prefix):
    """Handle feature NaNs for exploratory tools. Missing targets are always dropped, never imputed."""
    X = X.copy()
    y_clean = None if y is None else pd.Series(y, index=X.index).copy()

    if y_clean is not None and y_clean.isna().any():
        mask_target = y_clean.notna()
        dropped_target = int((~mask_target).sum())
        X = X.loc[mask_target]
        y_clean = y_clean.loc[mask_target]
        if dropped_target:
            st.info(f"ℹ️ Dropped {dropped_target} row(s) with a missing target. Targets are never imputed.")

    if not X.isna().any().any():
        return X, y_clean, True

    n_na_rows = int(X.isna().any(axis=1).sum())
    if choice == "Stop and show an error":
        st.error(
            f"❌ The selected feature columns contain missing values ({n_na_rows} affected rows). "
            "Fix them in Preprocessing or choose an imputation option."
        )
        return X, y_clean, False

    if choice == "Drop rows with missing values":
        mask = X.notna().all(axis=1)
        X_clean = X.loc[mask]
        y_out = y_clean.loc[mask] if y_clean is not None else None
        dropped = X.shape[0] - X_clean.shape[0]
        if dropped:
            st.info(f"ℹ️ Dropped {dropped} row(s) with missing feature values for this run.")
        return X_clean, y_out, True

    X_clean = X.copy()
    for c in X_clean.columns:
        if X_clean[c].isna().any():
            if pd.api.types.is_numeric_dtype(X_clean[c]):
                X_clean[c] = X_clean[c].fillna(X_clean[c].median())
            else:
                mode = X_clean[c].mode(dropna=True)
                X_clean[c] = X_clean[c].fillna(mode.iloc[0] if not mode.empty else "missing")
    st.info("ℹ️ Missing feature values were auto-imputed for this exploratory run (target unchanged).")
    return X_clean, y_clean, True

def classification_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": mse ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


# ============================================================================
# HOME
# ============================================================================
def page_home():
    st.title("🧬 ML Studio Pro")
    st.subheader("A complete, dataset-agnostic machine-learning workbench")
    st.write(
        "Upload any tabular dataset and drive the full pipeline yourself — "
        "data quality, visualization, preprocessing, model training, tuning, "
        "comparison and deployment — choosing every option manually."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**<span class='badge'>01</span> Data**", unsafe_allow_html=True)
        st.write("Upload, inspect, and fix duplicates, constants, "
                  "inconsistent and invalid values.")
    with c2:
        st.markdown("**<span class='badge'>02</span> Prep & Viz**", unsafe_allow_html=True)
        st.write("Seaborn visualizations plus the full preprocessing toolkit.")
    with c3:
        st.markdown("**<span class='badge'>03</span> Modeling**", unsafe_allow_html=True)
        st.write("Train, tune (GridSearchCV), compare, save the best model, "
                  "and run inference.")

    st.divider()
    if st.session_state.df is not None:
        st.success(f"Current dataset: **{st.session_state.filename}** — "
                    f"{st.session_state.df.shape[0]} rows × {st.session_state.df.shape[1]} columns")
    else:
        st.info("No dataset loaded yet — go to **Data → Upload** to get started.")

    if st.session_state.history:
        with st.expander("📜 Pipeline history"):
            for i, h in enumerate(st.session_state.history, 1):
                st.write(f"{i}. {h}")


# ============================================================================
# SECTION: DATA
# ============================================================================
def sub_upload():
    import hashlib

    st.write("Supports **CSV** and **Excel** (.xlsx / .xls) files.")
    uploaded = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])

    if uploaded is not None:
        try:
            file_bytes = uploaded.getvalue()
            if uploaded.name.lower().endswith(".csv"):
                sep = st.selectbox("CSV delimiter", [",", ";", "\\t", "|"], index=0)
                sheet = None
                parse_key = sep
            else:
                xls = pd.ExcelFile(io.BytesIO(file_bytes))
                sheet = st.selectbox("Select sheet", xls.sheet_names)
                parse_key = sheet

            signature = hashlib.sha256(file_bytes + str(parse_key).encode("utf-8")).hexdigest()
            if st.session_state.upload_signature != signature:
                if uploaded.name.lower().endswith(".csv"):
                    actual_sep = "\t" if sep == "\\t" else sep
                    df = pd.read_csv(io.BytesIO(file_bytes), sep=actual_sep)
                else:
                    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet)

                st.session_state.df = df.copy()
                st.session_state.df_raw = df.copy()
                st.session_state.df_model = df.copy()
                st.session_state.filename = uploaded.name
                st.session_state.upload_signature = signature
                invalidate_model_state()
                log_step(f"Uploaded '{uploaded.name}' — shape {df.shape}")

            df_show = st.session_state.df
            st.success(
                f"✅ File **{uploaded.name}** loaded! "
                f"({df_show.shape[0]} rows, {df_show.shape[1]} columns)"
            )
            st.dataframe(df_show.head(10), use_container_width=True)
        except Exception as e:
            st.error(f"❌ Could not read the file: {e}")

    if st.session_state.df is not None:
        st.divider()
        if st.button("🔄 Reset to originally uploaded data"):
            st.session_state.df = st.session_state.df_raw.copy()
            st.session_state.df_model = st.session_state.df_raw.copy()
            invalidate_model_state()
            log_step("Reset dataset to original upload")
            st.success("Dataset reset.")
            st.rerun()

def sub_drop_columns():
    """Globally drop selected columns from the working dataset before any model runs."""
    require_data()
    df = get_model_df()

    st.subheader("🗑️ Drop Columns for the Entire ML Pipeline")
    st.caption(
        "Select the columns you do not want to use. The selected columns will be removed "
        "from the working dataset and therefore will not be available to **any model** "
        "(Classification, Regression, or K-Means). Your original uploaded file remains safe "
        "and can be restored with **Reset to originally uploaded data**."
    )

    selected = st.multiselect(
        "Columns to drop",
        options=df.columns.tolist(),
        default=[],
        key="global_drop_columns",
        help="These columns are removed from the working dataset for all modeling tasks.",
    )

    if selected:
        st.warning(
            f"⚠️ {len(selected)} column(s) will be removed from the working dataset: "
            f"{selected}"
        )
        preview_cols = [c for c in df.columns if c not in selected]
        st.write(f"Remaining columns: **{len(preview_cols)}**")
        st.dataframe(df[preview_cols].head(10), use_container_width=True)

        if st.button("🗑️ Apply Selected Column Drops", type="primary", key="apply_global_drop"):
            new_df = df.drop(columns=selected).copy()
            commit_cleaning(
                new_df,
                f"Globally dropped columns before modeling: {selected}"
            )
            st.session_state.global_drop_columns = []
            st.success(
                f"✅ Dropped {len(selected)} column(s). The remaining dataset will be used "
                "by all models."
            )
            st.rerun()
    else:
        st.info("No columns selected. All current columns are available to the models.")

    st.divider()
    st.markdown("#### Current working dataset")
    st.write(f"**{df.shape[1]} columns × {df.shape[0]} rows**")
    st.dataframe(
        pd.DataFrame({"Column": df.columns, "Data Type": df.dtypes.astype(str)}),
        use_container_width=True,
        hide_index=True,
    )


def sub_overview():
    require_data()
    df = get_df()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))

    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Column info")
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
        "missing %": (df.isna().mean() * 100).round(2), "unique": df.nunique(),
    })
    st.dataframe(info, use_container_width=True)

    if numeric_cols(df):
        st.subheader("Descriptive statistics (numeric columns)")
        st.dataframe(df[numeric_cols(df)].describe().T, use_container_width=True)


def sub_duplicates_constants():
    require_data()
    df = get_model_df()

    st.markdown("#### Duplicate rows")
    dup_count = int(df.duplicated().sum())
    st.metric("Duplicate rows found", dup_count)
    if dup_count:
        with st.expander("Preview duplicate rows"):
            st.dataframe(df[df.duplicated(keep=False)].sort_values(list(df.columns)),
                         use_container_width=True)
        if st.button("🗑️ Drop duplicate rows", key="drop_dup_rows"):
            before = df.shape[0]
            new_df = df.drop_duplicates().reset_index(drop=True)
            commit_cleaning(new_df, f"Dropped {before - new_df.shape[0]} duplicate rows")
            st.rerun()

    st.divider()
    st.markdown("#### Duplicate columns")
    dup_cols = []
    cols = df.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if df[cols[i]].equals(df[cols[j]]):
                dup_cols.append((cols[i], cols[j]))
    if dup_cols:
        st.write("Columns with identical content:")
        st.write(dup_cols)
        to_drop = st.multiselect("Columns to drop", [b for _, b in dup_cols],
                                  default=[b for _, b in dup_cols])
        if st.button("🗑️ Drop selected duplicate columns"):
            commit_cleaning(df.drop(columns=to_drop), f"Dropped duplicate columns: {to_drop}")
            st.rerun()
    else:
        st.success("No duplicate columns found.")

    st.divider()
    st.markdown("#### Constant features")
    st.caption("Columns with only one unique value carry no information for modeling.")
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constant_cols:
        st.write(f"Constant columns: {constant_cols}")
        to_drop_c = st.multiselect("Columns to drop", constant_cols, default=constant_cols)
        if st.button("🗑️ Drop selected constant columns"):
            commit_cleaning(df.drop(columns=to_drop_c), f"Dropped constant columns: {to_drop_c}")
            st.rerun()
    else:
        st.success("No constant columns found.")


def sub_inconsistent_values():
    require_data()
    df = get_model_df()
    cat_cols = categorical_cols(df)
    if not cat_cols:
        st.info("No categorical (text) columns detected.")
        return

    col = st.selectbox("Column to inspect", cat_cols)
    vc = df[col].astype(str).value_counts(dropna=False)
    st.write(f"**{df[col].nunique(dropna=False)}** unique values in `{col}`:")
    st.dataframe(vc.rename("count"), use_container_width=True)

    st.markdown("##### Quick normalization")
    c1, c2, c3 = st.columns(3)
    with c1:
        strip_ws = st.checkbox("Trim whitespace", value=True)
    with c2:
        case_opt = st.selectbox("Case", ["(no change)", "lower", "UPPER", "Title"])
    with c3:
        collapse_spaces = st.checkbox("Collapse multiple spaces", value=True)

    if st.button("Apply normalization"):
        new_df = df.copy()
        s = new_df[col].astype(str)
        if strip_ws:
            s = s.str.strip()
        if collapse_spaces:
            s = s.str.replace(r"\s+", " ", regex=True)
        if case_opt == "lower":
            s = s.str.lower()
        elif case_opt == "UPPER":
            s = s.str.upper()
        elif case_opt == "Title":
            s = s.str.title()
        new_df[col] = s
        commit_cleaning(new_df, f"Normalized text in '{col}' (strip={strip_ws}, case={case_opt})")
        st.success("✅ Normalized. Re-check the value counts above.")
        st.rerun()

    st.divider()
    st.markdown("##### Manual value merging")
    st.caption("e.g. merge 'NY', 'N.Y.', 'New York' into one consistent label.")
    values = df[col].astype(str).unique().tolist()
    to_merge = st.multiselect("Values to merge", values)
    new_label = st.text_input("Replace with")
    if st.button("Apply merge") and to_merge and new_label:
        new_df = df.copy()
        new_df[col] = new_df[col].astype(str).replace(to_merge, new_label)
        commit_cleaning(new_df, f"Merged {to_merge} -> '{new_label}' in column '{col}'")
        st.success("✅ Values merged.")
        st.rerun()


def sub_invalid_values():
    require_data()
    df = get_model_df()
    num_cols = numeric_cols(df)
    if not num_cols:
        st.info("No numeric columns detected.")
        return

    col = st.selectbox("Numeric column to validate", num_cols)
    data_min, data_max = float(df[col].min()), float(df[col].max())
    st.write(f"Observed range: **[{data_min:.2f}, {data_max:.2f}]**")

    c1, c2 = st.columns(2)
    with c1:
        valid_min = st.number_input("Valid minimum", value=data_min)
    with c2:
        valid_max = st.number_input("Valid maximum", value=data_max)

    literal_invalid = st.text_input(
        "Literal invalid values (comma-separated, e.g. -999, 9999)", value=""
    )
    literals = []
    if literal_invalid.strip():
        try:
            literals = [float(x.strip()) for x in literal_invalid.split(",") if x.strip()]
        except ValueError:
            st.warning("Could not parse literal invalid values — check the format.")

    mask = (df[col] < valid_min) | (df[col] > valid_max) | df[col].isin(literals)
    st.metric("Invalid values found", int(mask.sum()))
    if mask.sum():
        st.dataframe(df.loc[mask, [col]].head(20), use_container_width=True)

    action = st.radio("Action", ["Set to NaN", "Clip to valid range", "Drop rows"], horizontal=True)
    if st.button("Apply") and mask.sum():
        new_df = df.copy()
        if action == "Set to NaN":
            new_df.loc[mask, col] = np.nan
        elif action == "Clip to valid range":
            new_df[col] = new_df[col].clip(valid_min, valid_max)
        else:
            new_df = new_df.loc[~mask].reset_index(drop=True)
        commit_cleaning(new_df, f"Fixed {int(mask.sum())} invalid values in '{col}' via '{action}'")
        st.success("✅ Applied.")
        st.rerun()


def page_data():
    section_header("📁", "Data", "Upload your dataset and resolve data-quality issues.")
    tabs = st.tabs(["⬆️ Upload", "🔍 Overview", "🗑️ Drop Columns", "🧹 Duplicates & Constants",
                     "🔀 Inconsistent Values", "🚫 Invalid Values"])
    with tabs[0]:
        sub_upload()
    with tabs[1]:
        sub_overview()
    with tabs[2]:
        sub_drop_columns()
    with tabs[3]:
        sub_duplicates_constants()
    with tabs[4]:
        sub_inconsistent_values()
    with tabs[5]:
        sub_invalid_values()


# ============================================================================
# SECTION: VISUALIZATION
# ============================================================================
def sub_univariate():
    df = get_df()
    num_cols = numeric_cols(df)
    if not num_cols:
        st.info("No numeric columns available.")
        return
    col = st.selectbox("Column", num_cols, key="uni_col")
    plot = st.radio("Plot", ["Histogram", "Box Plot"], horizontal=True, key="uni_plot")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if plot == "Histogram":
        bins = st.slider("Bins", 5, 100, 30)
        sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=ax)
    else:
        sns.boxplot(x=df[col], ax=ax)
    st.pyplot(fig)


def sub_bivariate():
    df = get_df()
    num_cols = numeric_cols(df)
    cat_cols = categorical_cols(df)
    plot = st.radio("Plot", ["Line Plot", "Scatter Plot"], horizontal=True, key="bi_plot")
    fig, ax = plt.subplots(figsize=(8, 4.5))

    if plot == "Line Plot":
        if not num_cols:
            st.warning("Need at least one numeric column."); return
        y = st.selectbox("Y (numeric)", num_cols, key="line_y")
        x = st.selectbox("X", ["(index)"] + df.columns.tolist(), key="line_x")
        hue = st.selectbox("Group by (hue)", ["(none)"] + cat_cols, key="line_hue")
        x_data = df.index if x == "(index)" else df[x]
        sns.lineplot(x=x_data, y=df[y], hue=None if hue == "(none)" else df[hue], ax=ax)
    else:
        if len(num_cols) < 2:
            st.warning("Need at least two numeric columns."); return
        x = st.selectbox("X", num_cols, key="sc_x")
        y = st.selectbox("Y", num_cols, index=min(1, len(num_cols) - 1), key="sc_y")
        hue = st.selectbox("Color by (hue)", ["(none)"] + cat_cols, key="sc_hue")
        sns.scatterplot(data=df, x=x, y=y, hue=None if hue == "(none)" else hue, ax=ax)
    st.pyplot(fig)


def sub_categorical():
    df = get_df()
    num_cols = numeric_cols(df)
    cat_cols = categorical_cols(df)
    if not num_cols:
        st.info("Need at least one numeric column for a Box Plot."); return
    y = st.selectbox("Numeric column", num_cols, key="cat_y")
    x = st.selectbox("Group by (categorical)", ["(none)"] + cat_cols, key="cat_x")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if x == "(none)":
        sns.boxplot(y=df[y], ax=ax)
    else:
        sns.boxplot(data=df, x=x, y=y, ax=ax)
        plt.xticks(rotation=30)
    st.pyplot(fig)


def sub_correlation():
    df = get_df()
    num_cols = numeric_cols(df)
    if len(num_cols) < 2:
        st.info("Need at least two numeric columns."); return
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)


def page_visualization():
    section_header("📊", "Visualization", "Explore your data with Seaborn.")
    require_data()
    tabs = st.tabs(["📈 Univariate", "🔗 Bivariate", "🏷️ Categorical", "🌡️ Correlation"])
    with tabs[0]:
        sub_univariate()
    with tabs[1]:
        sub_bivariate()
    with tabs[2]:
        sub_categorical()
    with tabs[3]:
        sub_correlation()


# ============================================================================
# SECTION: PREPROCESSING
# ============================================================================
def sub_encoding():
    df = get_df()
    cat_cols = protected_feature_columns(df, numeric=False)
    if not cat_cols:
        st.info("No categorical columns detected — nothing to encode."); return
    cols = st.multiselect("Categorical columns to encode", cat_cols)
    method = st.radio("Method", ["Label Encoder", "One-Hot Encoder"], horizontal=True)
    if st.button("Apply encoding") and cols:
        new_df = df.copy()
        if method == "Label Encoder":
            for c in cols:
                new_df[c] = LabelEncoder().fit_transform(new_df[c].astype(str))
            log_step(f"Label-encoded columns: {cols}")
        else:
            new_df = pd.get_dummies(new_df, columns=cols)
            log_step(f"One-hot-encoded columns: {cols}")
        st.session_state.df = new_df
        st.success("✅ Encoding applied.")
        st.dataframe(new_df.head(10), use_container_width=True)


def sub_normalization():
    df = get_df()
    num_cols = protected_feature_columns(df, numeric=True)
    if not num_cols:
        st.info("No numeric columns detected."); return
    cols = st.multiselect("Numeric columns to scale", num_cols, default=num_cols)
    method = st.radio("Method", ["Standard Scaler", "MinMax Scaler"], horizontal=True)
    if st.button("Apply scaling") and cols:
        new_df = df.copy()
        scaler = StandardScaler() if method == "Standard Scaler" else MinMaxScaler()
        new_df[cols] = scaler.fit_transform(new_df[cols])
        st.session_state.df = new_df
        log_step(f"Applied {method} to columns: {cols}")
        st.success("✅ Scaling applied.")
        st.dataframe(new_df.head(10), use_container_width=True)


def sub_missing():
    df = get_df()
    miss = df.isna().sum()
    miss = miss[miss > 0]
    if miss.empty:
        st.success("No missing values in the dataset! 🎉"); return
    st.dataframe(miss.rename("missing count"))
    allowed_missing = [c for c in miss.index.tolist() if c != st.session_state.get("protected_target")]
    cols = st.multiselect("Columns to impute", allowed_missing, default=allowed_missing)
    method = st.radio("Imputer", ["Simple Imputer", "KNN Imputer", "Iterative Imputer"], horizontal=True)
    strategy = st.selectbox("Strategy", ["mean", "median", "most_frequent"]) if method == "Simple Imputer" else None
    n_neighbors = st.slider("k (neighbors)", 1, 20, 5) if method == "KNN Imputer" else 5

    if st.button("Apply imputation") and cols:
        new_df = df.copy()
        num_target = [c for c in cols if c in numeric_cols(df)]
        cat_target = [c for c in cols if c not in num_target]

        if method == "Simple Imputer":
            if num_target:
                new_df[num_target] = SimpleImputer(strategy=strategy).fit_transform(new_df[num_target])
            if cat_target:
                new_df[cat_target] = SimpleImputer(strategy="most_frequent").fit_transform(new_df[cat_target])
        elif method == "KNN Imputer":
            if not num_target:
                st.warning("KNN Imputer requires numeric columns."); return
            new_df[num_target] = KNNImputer(n_neighbors=n_neighbors).fit_transform(new_df[num_target])
            if cat_target:
                new_df[cat_target] = SimpleImputer(strategy="most_frequent").fit_transform(new_df[cat_target])
        else:
            if not num_target:
                st.warning("Iterative Imputer requires numeric columns."); return
            new_df[num_target] = IterativeImputer(random_state=42).fit_transform(new_df[num_target])
            if cat_target:
                new_df[cat_target] = SimpleImputer(strategy="most_frequent").fit_transform(new_df[cat_target])

        st.session_state.df = new_df
        log_step(f"Imputed missing values in {cols} using {method}")
        st.success("✅ Missing values handled.")
        st.dataframe(new_df.head(10), use_container_width=True)


def sub_outliers():
    df = get_df()
    num_cols = protected_feature_columns(df, numeric=True)
    if not num_cols:
        st.info("No numeric columns detected."); return

    col = st.selectbox("Column", num_cols, key="out_col")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.boxplot(x=df[col], ax=ax)
    st.pyplot(fig)

    method = st.radio("Method", ["IQR", "Z-score", "Winsorization", "Clipping"], horizontal=True)
    action = st.radio("Action", ["Remove rows", "Cap/replace values"], horizontal=True)

    if method == "IQR":
        factor = st.slider("IQR factor", 1.0, 3.0, 1.5, 0.1)
    elif method == "Z-score":
        threshold = st.slider("Z-score threshold", 1.0, 5.0, 3.0, 0.1)
    elif method == "Winsorization":
        limits = st.slider("Winsorize limits (%, each tail)", 0.0, 25.0, 5.0, 1.0) / 100
    else:
        low_p = st.slider("Lower percentile", 0.0, 20.0, 1.0, 0.5)
        high_p = st.slider("Upper percentile", 80.0, 100.0, 99.0, 0.5)

    if st.button("Apply outlier handling"):
        new_df = df.copy()
        series = new_df[col]

        if method == "Winsorization":
            from scipy.stats.mstats import winsorize
            new_df[col] = winsorize(series, limits=[limits, limits])
            st.session_state.df = new_df
            log_step(f"Winsorized '{col}' at {limits*100:.0f}% each tail")
            st.success("✅ Applied."); st.dataframe(new_df.head(10), use_container_width=True)
            return

        if method == "IQR":
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - factor * iqr, q3 + factor * iqr
            mask = (series < lower) | (series > upper)
        elif method == "Z-score":
            z = np.abs(stats.zscore(series.dropna()))
            mask = pd.Series(False, index=series.index)
            mask.loc[series.dropna().index] = z > threshold
            lower = series.mean() - threshold * series.std()
            upper = series.mean() + threshold * series.std()
        else:
            lower, upper = series.quantile(low_p / 100), series.quantile(high_p / 100)
            mask = (series < lower) | (series > upper)

        if action == "Remove rows":
            new_df = new_df.loc[~mask].reset_index(drop=True)
            log_step(f"Removed {int(mask.sum())} outlier rows from '{col}' using {method}")
        else:
            new_df[col] = series.clip(lower=lower, upper=upper)
            log_step(f"Capped outliers in '{col}' using {method}")

        st.session_state.df = new_df
        st.success("✅ Applied.")
        st.dataframe(new_df.head(10), use_container_width=True)


def sub_transformation():
    df = get_df()
    num_cols = protected_feature_columns(df, numeric=True)
    if not num_cols:
        st.info("No numeric columns detected."); return

    method = st.radio("Method", ["Log Transformation", "Box-Cox", "Power Transformation",
                                  "Polynomial Features"], horizontal=True)
    if method == "Polynomial Features":
        cols = st.multiselect("Columns", num_cols, default=num_cols[: min(3, len(num_cols))])
        degree = st.slider("Degree", 2, 5, 2)
    else:
        cols = st.multiselect("Columns", num_cols)

    if st.button("Apply transformation") and cols:
        new_df = df.copy()
        if method == "Log Transformation":
            for c in cols:
                new_df[c] = np.log1p(new_df[c] - new_df[c].min() + 1)
            log_step(f"Log-transformed columns: {cols}")
        elif method == "Box-Cox":
            for c in cols:
                if (new_df[c] <= 0).any():
                    st.warning(f"Skipped '{c}' (needs strictly positive values).")
                    continue
                new_df[c], _ = stats.boxcox(new_df[c])
            log_step(f"Box-Cox transformed columns: {cols}")
        elif method == "Power Transformation":
            pt = PowerTransformer(method="yeo-johnson")
            new_df[cols] = pt.fit_transform(new_df[cols])
            log_step(f"Power-transformed columns: {cols}")
        else:
            poly = PolynomialFeatures(degree=degree, include_bias=False)
            arr = poly.fit_transform(new_df[cols])
            names = poly.get_feature_names_out(cols)
            poly_df = pd.DataFrame(arr, columns=names, index=new_df.index)
            new_df = pd.concat([new_df.drop(columns=cols), poly_df], axis=1)
            log_step(f"Generated degree-{degree} polynomial features from: {cols}")

        st.session_state.df = new_df
        st.success("✅ Transformation applied.")
        st.dataframe(new_df.head(10), use_container_width=True)


def sub_feature_selection():
    df = get_df()
    num_cols = numeric_cols(df)
    method = st.radio("Method", ["Recursive Feature Elimination (RFE)", "PCA"], horizontal=True)

    if method == "Recursive Feature Elimination (RFE)":
        target = st.selectbox("Target column", df.columns.tolist())
        features = [c for c in num_cols if c != target]
        if not features:
            st.warning("Need numeric feature columns besides the target."); return
        n_features = st.slider("Features to keep", 1, len(features), min(3, len(features)))
        est_choice = st.selectbox("Base estimator", ["Logistic Regression", "Decision Tree", "Linear Regression"])
        na_choice_rfe = missing_values_widget("rfe")
        if st.button("Run RFE"):
            X, y = df[features], df[target]
            X, y, ok = apply_missing_strategy(X, y, na_choice_rfe, "rfe")
            if not ok:
                return
            estimator = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Linear Regression": LinearRegression(),
            }[est_choice]
            rfe = RFE(estimator, n_features_to_select=n_features)
            rfe.fit(X, y)
            selected = X.columns[rfe.support_].tolist()
            st.session_state.df = df[selected + [target]]
            log_step(f"RFE selected {n_features} features (target='{target}'): {selected}")
            st.success(f"✅ Selected features: {selected}")
            st.dataframe(st.session_state.df.head(10), use_container_width=True)
    else:
        pca_num_cols = [c for c in num_cols if c != st.session_state.get("protected_target")]
        if len(pca_num_cols) < 2:
            st.warning("PCA needs at least two numeric feature columns besides the protected target."); return
        cols = st.multiselect("Numeric columns", pca_num_cols, default=pca_num_cols)
        max_n = max(1, len(cols) - 1) if len(cols) > 1 else 1
        n_components = st.slider("Components", 1, max_n, min(2, max_n))
        na_choice_pca = missing_values_widget("pca")
        if st.button("Run PCA") and cols:
            X_pca, _, ok = apply_missing_strategy(df[cols], None, na_choice_pca, "pca")
            if not ok:
                return
            pca = PCA(n_components=n_components, random_state=42)
            comps = pca.fit_transform(X_pca)
            comp_cols = [f"PC{i+1}" for i in range(n_components)]
            comp_df = pd.DataFrame(comps, columns=comp_cols, index=X_pca.index)
            new_df = pd.concat([df.drop(columns=cols), comp_df], axis=1)
            st.session_state.df = new_df
            log_step(f"PCA reduced {cols} -> {n_components} components "
                      f"(explained variance {pca.explained_variance_ratio_.sum():.2%})")
            st.success(f"✅ Explained variance: {pca.explained_variance_ratio_.sum():.2%}")
            st.bar_chart(pd.Series(pca.explained_variance_ratio_, index=comp_cols))
            st.dataframe(new_df.head(10), use_container_width=True)


def sub_imbalanced():
    df = get_model_df()
    target = st.selectbox("Target (class) column", df.columns.tolist(), key="imb_target_cfg")
    st.bar_chart(df[target].value_counts(dropna=False))
    st.caption(
        "Resampling is configured here but is applied **only to training data inside the modeling pipeline**. "
        "The test set is never oversampled or undersampled."
    )
    method = st.radio(
        "Training resampling",
        ["None", "SMOTE", "Random undersampling"],
        index=["None", "SMOTE", "Random undersampling"].index(st.session_state.get("resampling_method", "None")),
        horizontal=True,
        key="imb_method_cfg",
    )
    st.session_state.resampling_method = method
    if method == "SMOTE":
        st.info("SMOTE will run after train-only imputation/encoding and before fitting the classifier.")
    elif method == "Random undersampling":
        st.info("Random undersampling will run on the training split only.")
    else:
        st.success("No resampling configured.")

def page_preprocessing():
    section_header("⚙️", "Preprocessing", "Explore and export transformations without leaking test-set information into modeling.")
    require_data()
    base_df = get_model_df()
    st.info(
        "🛡️ **Leak-safe design:** transformations in these tabs affect the working/export dataset only. "
        "The Modeling section always starts from the cleaned modeling dataset and fits imputation, encoding, "
        "scaling and optional resampling on training data only."
    )
    protect_options = ["(none)"] + base_df.columns.tolist()
    current = st.session_state.get("protected_target")
    idx = protect_options.index(current) if current in protect_options else 0
    protected = st.selectbox("Target column to protect from manual preprocessing (optional)", protect_options, index=idx)
    st.session_state.protected_target = None if protected == "(none)" else protected

    tabs = st.tabs(["🏷️ Encoding", "⚖️ Normalization", "🧩 Missing Values", "🎯 Outliers",
                     "🔄 Transformation", "🧬 Feature Selection / PCA", "⚡ Imbalanced Data"])
    with tabs[0]: sub_encoding()
    with tabs[1]: sub_normalization()
    with tabs[2]: sub_missing()
    with tabs[3]: sub_outliers()
    with tabs[4]: sub_transformation()
    with tabs[5]: sub_feature_selection()
    with tabs[6]: sub_imbalanced()

# ============================================================================
# SECTION: MODELING
# ============================================================================
def sub_train_model():
    df = get_model_df()
    st.caption("🛡️ Modeling uses the cleaned/raw dataset and a train-only preprocessing pipeline.")
    problem_type = st.radio(
        "Problem type", ["Classification", "Regression", "Clustering (K-Means)"],
        horizontal=True, key="train_ptype"
    )
    st.session_state.problem_type = problem_type

    if problem_type in ("Classification", "Regression"):
        target = st.selectbox("Target column", df.columns.tolist(), key="train_target")
        feature_candidates = [c for c in df.columns if c != target]
        features = st.multiselect("Feature columns", feature_candidates, default=feature_candidates, key="train_features")
        test_size = st.slider("Test set size (%)", 10, 50, 20, key="train_test_size") / 100
        models = build_classifiers() if problem_type == "Classification" else build_regressors()
        algo = st.selectbox("Algorithm", list(models.keys()), key="train_algo")
        sample_n = speed_guard(df.shape[0], "train", algo_name=algo)

        if st.button("🚀 Train model", key="train_btn"):
            if not features:
                st.warning("Select at least one feature column.")
                return
            work_df = apply_speed_sample(df, sample_n, "train")
            X, y = prepare_supervised_xy(work_df, features, target)
            if len(X) < 4:
                st.error("Not enough rows after removing missing targets.")
                return
            X_train, X_test, y_train, y_test = safe_split(X, y, problem_type, test_size)
            target_encoder = None
            if problem_type == "Classification":
                try:
                    y_train, y_test, target_encoder = encode_classification_target(y_train, y_test)
                except ValueError as exc:
                    st.error(str(exc)); return

            model = build_model_pipeline(algo, models[algo], X_train, problem_type)
            with st.spinner("Training leak-safe pipeline..."):
                try:
                    model.fit(X_train, y_train)
                except ValueError as exc:
                    if "n_neighbors" in str(exc) and st.session_state.get("resampling_method") == "SMOTE":
                        st.error("SMOTE needs more samples in the minority class. Try no resampling or Random undersampling.")
                    else:
                        st.error(f"Training failed: {exc}")
                    return

            st.session_state.model = model
            st.session_state.model_name = algo
            st.session_state.active_model_source = "train"
            st.session_state.X_train, st.session_state.X_test = X_train, X_test
            st.session_state.y_train, st.session_state.y_test = y_train, y_test
            st.session_state.trained_features = features
            st.session_state.target_col = target
            st.session_state.target_encoder = target_encoder
            log_step(f"Trained leak-safe {algo} ({problem_type}) on target '{target}'")
            st.success(f"✅ {algo} trained with train-only preprocessing. See Model Evaluation or Inference.")

    else:
        # ------------------------------------------------------------------
        # K-MEANS — aligned with the standalone K-Means notebook:
        # drop-columns -> feature selection -> median imputation -> scaling
        # -> K selection (Elbow/Silhouette/CH/DB) -> final K-Means
        # -> profiling -> PCA visualization.
        # ------------------------------------------------------------------
        st.subheader("🧩 K-Means Clustering")
        st.caption(
            "Column dropping is managed globally from **Data → Drop Columns**. "
            "The remaining numeric columns are available for clustering. Preprocessing "
            "is performed automatically with median imputation + StandardScaler, "
            "matching the standalone K-Means workflow."
        )

        # Column dropping is controlled globally from Data → Drop Columns.
        # Every model therefore receives the same working dataset.
        remaining_df = df.copy()
        drop_cols = []
        num_cols = numeric_cols(remaining_df)

        if len(num_cols) < 2:
            st.warning(
                "K-Means needs at least two numeric columns after the selected columns are dropped."
            )
            return

        features = st.multiselect(
            "🎯 Feature columns used for K-Means",
            num_cols,
            default=num_cols,
            key="km_features",
            help="Only these numeric features are used to calculate distances and clusters."
        )

        if len(features) < 2:
            st.warning("Select at least two numeric features.")
            return

        # Optional missing-value policy, matching the notebook's median imputation.
        st.info(
            f"Using {len(features)} feature(s): {', '.join(features)}. "
            f"Dropped from clustering: {len(drop_cols)} column(s)."
        )

        k_min = st.slider("K range — minimum", 2, 10, 2, key="km_k_min")
        k_max = st.slider("K range — maximum", max(k_min + 1, 3), 15, min(max(k_min + 1, 6), 15), key="km_k_max")

        st.caption(
            "⚡ Performance protection: Silhouette Score is calculated on a maximum "
            "of 1,000 samples to avoid the O(n²) pairwise-distance memory spike on large datasets. "
            "K-Means itself still uses the full dataset."
        )

        if st.button("🔎 Analyze K values", key="km_analyze_btn"):
            X_raw = remaining_df[features].copy()
            preprocessor_eval = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])
            try:
                X_eval = preprocessor_eval.fit_transform(X_raw)
            except ValueError as exc:
                st.error(f"Preprocessing failed: {exc}")
                return

            ks = list(range(k_min, k_max + 1))
            evaluation_rows = []
            inertias = []
            silhouettes = []
            calinski_scores = []
            davies_scores = []

            with st.spinner("Evaluating candidate K values..."):
                for candidate_k in ks:
                    candidate_model = KMeans(
                        n_clusters=candidate_k,
                        init="k-means++",
                        n_init=10,
                        max_iter=300,
                        random_state=42,
                    )
                    candidate_labels = candidate_model.fit_predict(X_eval)
                    inertia = candidate_model.inertia_
                    sil = safe_silhouette_score(X_eval, candidate_labels, max_samples=1000, random_state=42)
                    ch = calinski_harabasz_score(X_eval, candidate_labels) if len(set(candidate_labels)) > 1 else np.nan
                    db = davies_bouldin_score(X_eval, candidate_labels) if len(set(candidate_labels)) > 1 else np.nan

                    inertias.append(inertia)
                    silhouettes.append(sil)
                    calinski_scores.append(ch)
                    davies_scores.append(db)
                    evaluation_rows.append({
                        "K": candidate_k,
                        "Inertia": inertia,
                        "Silhouette": sil,
                        "Calinski-Harabasz": ch,
                        "Davies-Bouldin": db,
                    })

            st.session_state["km_eval"] = {
                "features": features,
                "drop_cols": drop_cols,
                "preprocessor": preprocessor_eval,
                "X": X_eval,
                "ks": ks,
                "inertias": inertias,
                "silhouettes": silhouettes,
                "calinski_scores": calinski_scores,
                "davies_scores": davies_scores,
                "table": pd.DataFrame(evaluation_rows),
            }
            st.success("✅ K evaluation completed.")

        km_eval = st.session_state.get("km_eval")
        if km_eval and km_eval.get("features") == features and km_eval.get("drop_cols") == drop_cols:
            st.subheader("📊 K Selection Analysis")

            eval_df = km_eval["table"].copy()
            st.dataframe(
                eval_df.style.format({
                    "Inertia": "{:.2f}",
                    "Silhouette": "{:.4f}",
                    "Calinski-Harabasz": "{:.2f}",
                    "Davies-Bouldin": "{:.4f}",
                }),
                use_container_width=True
            )

            c1, c2 = st.columns(2)
            with c1:
                fig_elbow, ax_elbow = plt.subplots(figsize=(7, 4))
                ax_elbow.plot(km_eval["ks"], km_eval["inertias"], marker="o")
                ax_elbow.set_xlabel("Number of clusters (K)")
                ax_elbow.set_ylabel("Inertia")
                ax_elbow.set_title("Elbow Method")
                ax_elbow.grid(alpha=0.2)
                st.pyplot(fig_elbow)
                plt.close(fig_elbow)

            with c2:
                fig_sil, ax_sil = plt.subplots(figsize=(7, 4))
                ax_sil.plot(km_eval["ks"], km_eval["silhouettes"], marker="o")
                ax_sil.set_xlabel("Number of clusters (K)")
                ax_sil.set_ylabel("Silhouette Score")
                ax_sil.set_title("Silhouette Score")
                ax_sil.grid(alpha=0.2)
                st.pyplot(fig_sil)
                plt.close(fig_sil)

            c3, c4 = st.columns(2)
            with c3:
                fig_ch, ax_ch = plt.subplots(figsize=(7, 4))
                ax_ch.plot(km_eval["ks"], km_eval["calinski_scores"], marker="o")
                ax_ch.set_xlabel("Number of clusters (K)")
                ax_ch.set_ylabel("Calinski-Harabasz")
                ax_ch.set_title("Calinski-Harabasz Score (higher is better)")
                ax_ch.grid(alpha=0.2)
                st.pyplot(fig_ch)
                plt.close(fig_ch)

            with c4:
                fig_db, ax_db = plt.subplots(figsize=(7, 4))
                ax_db.plot(km_eval["ks"], km_eval["davies_scores"], marker="o")
                ax_db.set_xlabel("Number of clusters (K)")
                ax_db.set_ylabel("Davies-Bouldin")
                ax_db.set_title("Davies-Bouldin Score (lower is better)")
                ax_db.grid(alpha=0.2)
                st.pyplot(fig_db)
                plt.close(fig_db)

            best_sil_k = int(eval_df.loc[eval_df["Silhouette"].idxmax(), "K"])
            best_ch_k = int(eval_df.loc[eval_df["Calinski-Harabasz"].idxmax(), "K"])
            best_db_k = int(eval_df.loc[eval_df["Davies-Bouldin"].idxmin(), "K"])

            st.markdown(
                f"**Metric suggestions:** "
                f"Silhouette → **K={best_sil_k}** · "
                f"Calinski-Harabasz → **K={best_ch_k}** · "
                f"Davies-Bouldin → **K={best_db_k}**. "
                "Use the elbow + metrics + interpretability together rather than relying on one metric."
            )

            suggested_default = best_sil_k
            final_k = st.selectbox(
                "🏁 Final K",
                km_eval["ks"],
                index=km_eval["ks"].index(suggested_default),
                key="km_final_k"
            )

            if st.button("🚀 Run Final K-Means", key="km_btn"):
                X_raw = remaining_df[features].copy()
                preprocessor = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ])
                X_trans = preprocessor.fit_transform(X_raw)

                model = KMeans(
                    n_clusters=final_k,
                    init="k-means++",
                    n_init=10,
                    max_iter=300,
                    random_state=42,
                )
                labels = model.fit_predict(X_trans)

                # Store the same core artifacts as the standalone notebook.
                st.session_state.model = {
                    "preprocessor": preprocessor,
                    "model": model,
                    "drop_columns": list(drop_cols),
                    "features": list(features),
                    "cluster_profile": None,
                }
                st.session_state.model_name = "K-Means"
                st.session_state.trained_features = list(features)
                st.session_state.X_train = pd.DataFrame(
                    X_trans, index=X_raw.index, columns=features
                )
                st.session_state.y_train = labels
                st.session_state.target_encoder = None

                # Cluster profile in original (unscaled) units.
                profile = X_raw.copy()
                profile["Cluster"] = labels
                cluster_profile = profile.groupby("Cluster")[features].mean().round(2)
                cluster_profile["CustomerCount"] = profile["Cluster"].value_counts().sort_index()
                st.session_state.model["cluster_profile"] = cluster_profile

                # Add cluster labels to a display copy without destroying dropped columns.
                new_df = st.session_state.df.copy()
                new_df["cluster"] = np.nan
                new_df.loc[X_raw.index, "cluster"] = labels
                st.session_state.df = new_df

                log_step(
                    f"Ran K-Means (k={final_k}) using features {features}; "
                    "global Data-page column selection + median imputation + StandardScaler"
                )
                st.success(f"✅ Final K-Means fit with K={final_k}.")

                # Final metrics
                inertia = model.inertia_
                sil = safe_silhouette_score(X_trans, labels, max_samples=1000, random_state=42)
                ch = calinski_harabasz_score(X_trans, labels) if len(set(labels)) > 1 else np.nan
                db = davies_bouldin_score(X_trans, labels) if len(set(labels)) > 1 else np.nan

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Inertia", f"{inertia:.2f}")
                m2.metric("Silhouette", f"{sil:.4f}")
                m3.metric("Calinski-Harabasz", f"{ch:.2f}")
                m4.metric("Davies-Bouldin", f"{db:.4f}")

                st.subheader("👥 Samples per Cluster")
                st.dataframe(
                    profile["Cluster"].value_counts().sort_index().rename("CustomerCount"),
                    use_container_width=True
                )

                st.subheader("📋 Cluster Profile")
                st.dataframe(cluster_profile, use_container_width=True)

                # PCA is visualization only — K-Means was trained in full scaled space.
                if len(features) >= 2:
                    pca = PCA(n_components=2, random_state=42)
                    X_pca = pca.fit_transform(X_trans)
                    centroids_pca = pca.transform(model.cluster_centers_)

                    fig_pca, ax_pca = plt.subplots(figsize=(8, 6))
                    scatter = ax_pca.scatter(
                        X_pca[:, 0], X_pca[:, 1],
                        c=labels, cmap="viridis", alpha=0.65
                    )
                    ax_pca.scatter(
                        centroids_pca[:, 0], centroids_pca[:, 1],
                        c="red", marker="X", s=220,
                        edgecolor="black", label="Centroids"
                    )
                    ax_pca.set_xlabel(
                        f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)"
                    )
                    ax_pca.set_ylabel(
                        f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)"
                    )
                    ax_pca.set_title("K-Means Clusters — PCA 2D Visualization")
                    ax_pca.legend(*scatter.legend_elements(), title="Cluster", loc="best")
                    st.pyplot(fig_pca)
                    plt.close(fig_pca)

                    st.caption(
                        f"PCA is used only for visualization. "
                        f"PC1 + PC2 explain {pca.explained_variance_ratio_.sum() * 100:.1f}% "
                        "of the variance; clustering itself used all selected features."
                    )

                st.subheader("🔎 Clustered Dataset Preview")
                st.dataframe(new_df.head(10), use_container_width=True)


def sub_hyperparameter_tuning():
    df = get_model_df()
    st.caption("GridSearchCV runs the full preprocessing pipeline inside each CV fold, preventing leakage.")
    problem_type = st.radio("Problem type", ["Classification", "Regression"], horizontal=True, key="gs_ptype")
    target = st.selectbox("Target column", df.columns.tolist(), key="gs_target")
    feature_candidates = [c for c in df.columns if c != target]
    features = st.multiselect("Feature columns", feature_candidates, default=feature_candidates, key="gs_features")

    models = build_classifiers() if problem_type == "Classification" else build_regressors()
    grids = CLASSIFIER_PARAM_GRIDS if problem_type == "Classification" else REGRESSOR_PARAM_GRIDS
    algo = st.selectbox("Algorithm", list(models.keys()), key="gs_algo")

    param_grid = {}
    st.markdown("##### Parameter grid")
    for pname, options in grids.get(algo, {}).items():
        chosen = st.multiselect(
            pname, options, default=options[: min(2, len(options))], key=f"gs_{algo}_{pname}"
        )
        if chosen:
            param_grid[f"model__{pname}"] = chosen

    cv_folds = st.slider("CV folds", 2, 10, 5, key="gs_cv")
    scoring = st.selectbox(
        "Scoring",
        (["accuracy", "balanced_accuracy", "f1_weighted", "precision_weighted", "recall_weighted"]
         if problem_type == "Classification" else
         ["r2", "neg_mean_squared_error", "neg_mean_absolute_error"]),
        key="gs_scoring",
    )
    test_size = st.slider("Final holdout test size (%)", 10, 40, 20, key="gs_test_size") / 100
    sample_n_gs = speed_guard(df.shape[0], "gs", algo_name=algo)

    if st.button("🔎 Run GridSearchCV", key="gs_btn"):
        if not features or not param_grid:
            st.warning("Select feature columns and at least one parameter value."); return
        work_df = apply_speed_sample(df, sample_n_gs, "gs")
        X, y = prepare_supervised_xy(work_df, features, target)
        X_train, X_test, y_train, y_test = safe_split(X, y, problem_type, test_size)
        target_encoder = None
        if problem_type == "Classification":
            try:
                y_train, y_test, target_encoder = encode_classification_target(y_train, y_test)
            except ValueError as exc:
                st.error(str(exc)); return

        pipeline = build_model_pipeline(algo, models[algo], X_train, problem_type)
        n_candidates = 1
        for v in param_grid.values(): n_candidates *= len(v)
        st.caption(f"ℹ️ {n_candidates} combination(s) × {cv_folds} folds = {n_candidates * cv_folds} fits.")
        try:
            with st.spinner("Running leak-safe grid search..."):
                gs = GridSearchCV(pipeline, param_grid, cv=cv_folds, scoring=scoring, n_jobs=1)
                gs.fit(X_train, y_train)
        except Exception as exc:
            st.error(f"Grid search failed: {exc}"); return

        st.session_state.gridsearch_best_params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        st.session_state.gridsearch_result = {
            "model": gs.best_estimator_, "algo": algo, "problem_type": problem_type,
            "features": features, "target": target, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test, "target_encoder": target_encoder,
        }
        st.success(f"✅ Best CV score ({scoring}): {gs.best_score_:.4f}")
        st.json(st.session_state.gridsearch_best_params)
        results = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]
        results["params"] = results["params"].apply(lambda d: {k.replace("model__", ""): v for k, v in d.items()})
        st.dataframe(results.sort_values("mean_test_score", ascending=False).reset_index(drop=True), use_container_width=True)

    result = st.session_state.get("gridsearch_result")
    if result:
        if st.button("💾 Use tuned model as active model", key="gs_use"):
            st.session_state.model = result["model"]
            st.session_state.model_name = f"{result['algo']} (tuned)"
            st.session_state.active_model_source = "tuning"
            st.session_state.problem_type = result["problem_type"]
            st.session_state.X_train, st.session_state.X_test = result["X_train"], result["X_test"]
            st.session_state.y_train, st.session_state.y_test = result["y_train"], result["y_test"]
            st.session_state.trained_features = result["features"]
            st.session_state.target_col = result["target"]
            st.session_state.target_encoder = result["target_encoder"]
            log_step(f"Selected tuned {result['algo']} with params {st.session_state.gridsearch_best_params}")
            st.success("✅ Tuned model is now active — see Model Evaluation or Inference.")

def sub_compare_models():
    df = get_model_df()
    st.caption("All models use the same holdout split. Each model gets its own appropriate train-only preprocessing pipeline.")
    problem_type = st.radio("Problem type", ["Classification", "Regression"], horizontal=True, key="cmp_ptype")
    target = st.selectbox("Target column", df.columns.tolist(), key="cmp_target")
    feature_candidates = [c for c in df.columns if c != target]
    features = st.multiselect("Feature columns", feature_candidates, default=feature_candidates, key="cmp_features")
    test_size = st.slider("Test set size (%)", 10, 50, 20, key="cmp_test_size") / 100
    if problem_type == "Classification":
        primary_metric = st.selectbox(
            "Choose metric used to select the best model",
            ["F1-score", "Balanced Accuracy", "Accuracy", "Precision", "Recall"],
            key="cmp_primary_metric_widget",
        )
    else:
        primary_metric = "R2"
        st.caption("Best regression model is selected by R².")
    sample_n_cmp = speed_guard(df.shape[0], "cmp", algo_name="SVM" if problem_type == "Classification" else "SVR")

    if st.button("🏁 Compare all models", key="cmp_btn"):
        if not features:
            st.warning("Select at least one feature column."); return
        work_df = apply_speed_sample(df, sample_n_cmp, "cmp")
        X, y = prepare_supervised_xy(work_df, features, target)
        X_train, X_test, y_train, y_test = safe_split(X, y, problem_type, test_size)
        target_encoder = None
        if problem_type == "Classification":
            try:
                y_train, y_test, target_encoder = encode_classification_target(y_train, y_test)
            except ValueError as exc:
                st.error(str(exc)); return

        models = build_classifiers() if problem_type == "Classification" else build_regressors()
        results = {}
        progress = st.progress(0.0)
        for i, (name, estimator) in enumerate(models.items()):
            try:
                pipeline = build_model_pipeline(name, estimator, X_train, problem_type)
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)
                metrics = classification_metrics(y_test, y_pred) if problem_type == "Classification" else regression_metrics(y_test, y_pred)
                results[name] = {"model": pipeline, "metrics": metrics}
            except Exception as e:
                results[name] = {"model": None, "metrics": {"error": str(e)}}
            progress.progress((i + 1) / len(models))

        st.session_state.compare_results = results
        st.session_state.compare_problem_type = problem_type
        st.session_state.compare_features = features
        st.session_state.compare_target = target
        st.session_state.compare_split = (X_train, X_test, y_train, y_test)
        st.session_state.compare_target_encoder = target_encoder
        st.session_state.compare_primary_metric = primary_metric
        log_step(f"Compared {len(models)} leak-safe models on target '{target}'")
        st.success("✅ Comparison complete — every model was tested on the same untouched holdout set.")

    if st.session_state.compare_results:
        st.markdown("##### Results")
        rows = {name: r["metrics"] for name, r in st.session_state.compare_results.items() if "error" not in r["metrics"]}
        errors = {name: r["metrics"].get("error") for name, r in st.session_state.compare_results.items() if "error" in r["metrics"]}
        if rows:
            metrics_df = pd.DataFrame(rows).T
            st.dataframe(metrics_df.style.highlight_max(axis=0, color="#123a34"), use_container_width=True)
            primary = st.session_state.compare_primary_metric if st.session_state.compare_problem_type == "Classification" else "R2"
            if primary in metrics_df.columns:
                st.bar_chart(metrics_df[primary])
        if errors:
            with st.expander("Models that could not run"):
                for name, err in errors.items(): st.write(f"**{name}:** {err}")

def sub_select_best_model():
    if not st.session_state.compare_results or st.session_state.compare_split is None:
        st.info("Run **Compare All Models** first."); return

    valid = {name: r for name, r in st.session_state.compare_results.items() if r.get("model") is not None and "error" not in r.get("metrics", {})}
    if not valid:
        st.error("No model completed successfully."); return
    metrics_df = pd.DataFrame({name: r["metrics"] for name, r in valid.items()}).T
    primary = st.session_state.compare_primary_metric if st.session_state.compare_problem_type == "Classification" else "R2"
    auto_best = metrics_df[primary].astype(float).idxmax()
    st.info(f"🏆 Best by **{primary}**: **{auto_best}** ({metrics_df.loc[auto_best, primary]:.4f})")

    names = list(valid.keys())
    chosen = st.selectbox("Select the model to save as active", names, index=names.index(auto_best))
    if st.button("💾 Save as active model"):
        X_train, X_test, y_train, y_test = st.session_state.compare_split
        st.session_state.model = valid[chosen]["model"]
        st.session_state.model_name = chosen
        st.session_state.active_model_source = "compare"
        st.session_state.problem_type = st.session_state.compare_problem_type
        st.session_state.trained_features = st.session_state.compare_features
        st.session_state.target_col = st.session_state.compare_target
        st.session_state.best_model_name = chosen
        st.session_state.X_train, st.session_state.X_test = X_train, X_test
        st.session_state.y_train, st.session_state.y_test = y_train, y_test
        st.session_state.target_encoder = st.session_state.compare_target_encoder
        log_step(f"Selected '{chosen}' as active model using the original comparison holdout split")
        st.success(f"✅ '{chosen}' is active. Evaluation uses the exact untouched test split from comparison.")

def sub_model_evaluation():
    if st.session_state.model is None:
        st.warning("⚠️ Train a model first (Train / Tuning / Compare)."); return

    model = st.session_state.model
    name = st.session_state.model_name
    ptype = st.session_state.problem_type

    # IMPORTANT: Comparison and Evaluation must use the exact same fitted model
    # and untouched holdout split when the user chooses a model from Compare All Models.
    # This prevents the same model name (e.g. Decision Tree) from showing different
    # metrics merely because it was trained separately on another split/sample.
    source = st.session_state.get("active_model_source") or "train"
    if source == "compare" and st.session_state.get("compare_split") is not None:
        cmp_split = st.session_state.compare_split
        cmp_name = st.session_state.model_name
        cmp_result = st.session_state.compare_results.get(cmp_name)
        if cmp_result and cmp_result.get("model") is model:
            st.info("🔗 Evaluation is synchronized with **Compare All Models**: same fitted model and exact same holdout split.")

    st.write(f"**Model:** {name}  |  **Problem type:** {ptype}  |  **Source:** {source.title()}")

    # If the same model was also evaluated in Compare All Models, offer a one-click
    # synchronization. This is especially useful when the active model was trained
    # earlier with a different split or sampling setting.
    if ptype in ("Classification", "Regression") and st.session_state.get("compare_split") is not None:
        cmp_result = st.session_state.compare_results.get(name)
        if cmp_result and cmp_result.get("model") is not None:
            st.caption("The metrics in Compare All Models are based on its stored fitted model and holdout split.")
            if source != "compare":
                if st.button("🔗 Use this model's Compare All Models result for Evaluation", key="sync_eval_compare"):
                    Xtr, Xte, ytr, yte = st.session_state.compare_split
                    st.session_state.model = cmp_result["model"]
                    st.session_state.model_name = name
                    st.session_state.problem_type = st.session_state.compare_problem_type
                    st.session_state.X_train, st.session_state.X_test = Xtr, Xte
                    st.session_state.y_train, st.session_state.y_test = ytr, yte
                    st.session_state.target_encoder = st.session_state.compare_target_encoder
                    st.session_state.trained_features = st.session_state.compare_features
                    st.session_state.target_col = st.session_state.compare_target
                    st.session_state.active_model_source = "compare"
                    st.rerun()

    if ptype == "Classification":
        X_test, y_test = st.session_state.X_test, st.session_state.y_test
        y_pred = model.predict(X_test)
        m = classification_metrics(y_test, y_pred)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{m['Accuracy']:.3f}")
        c2.metric("Balanced Acc.", f"{m['Balanced Accuracy']:.3f}")
        c3.metric("Precision", f"{m['Precision']:.3f}")
        c4.metric("Recall", f"{m['Recall']:.3f}")
        c5.metric("F1-score", f"{m['F1-score']:.3f}")

        enc = st.session_state.target_encoder
        y_true_display = decode_target(y_test, enc)
        y_pred_display = decode_target(y_pred, enc)
        labels = np.unique(np.concatenate([np.asarray(y_true_display).astype(str), np.asarray(y_pred_display).astype(str)]))

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(np.asarray(y_true_display).astype(str), np.asarray(y_pred_display).astype(str), labels=labels)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)

        st.subheader("Classification Report")
        st.text(classification_report(np.asarray(y_true_display).astype(str), np.asarray(y_pred_display).astype(str), zero_division=0))

        if len(np.unique(y_test)) == 2 and hasattr(model, "predict_proba"):
            st.subheader("ROC Curve")
            probs = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            auc = roc_auc_score(y_test, probs)
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
            ax2.plot([0, 1], [0, 1], "--", color="gray")
            ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
            ax2.legend(); st.pyplot(fig2)

    elif ptype == "Regression":
        X_test, y_test = st.session_state.X_test, st.session_state.y_test
        y_pred = model.predict(X_test)
        m = regression_metrics(y_test, y_pred)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"{m['MAE']:.3f}")
        c2.metric("MSE", f"{m['MSE']:.3f}")
        c3.metric("RMSE", f"{m['RMSE']:.3f}")
        c4.metric("R²", f"{m['R2']:.3f}")
        st.subheader("Predicted vs Actual")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test, y_pred, alpha=0.6)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "--", color="red")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
        st.pyplot(fig)

    else:
        bundle = model
        km = bundle["model"] if isinstance(bundle, dict) else bundle
        X = st.session_state.X_train
        labels = st.session_state.y_train

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Inertia", f"{km.inertia_:.2f}")
        if len(set(labels)) > 1:
            c2.metric("Silhouette", f"{safe_silhouette_score(X, labels, max_samples=1000, random_state=42):.4f}")
            c3.metric("Calinski-Harabasz", f"{calinski_harabasz_score(X, labels):.2f}")
            c4.metric("Davies-Bouldin", f"{davies_bouldin_score(X, labels):.4f}")

        if isinstance(bundle, dict):
            dropped = bundle.get("drop_columns", [])
            features = bundle.get("features", st.session_state.trained_features or [])
            st.write(f"**Features used:** {features}")
            st.write(f"**Columns dropped:** {dropped if dropped else 'None'}")
            profile = bundle.get("cluster_profile")
            if profile is not None:
                st.subheader("Cluster Profile")
                st.dataframe(profile, use_container_width=True)

def sub_inference():
    if st.session_state.model is None or st.session_state.trained_features is None:
        st.warning("⚠️ Train (or select) a model first."); return
    if st.session_state.problem_type == "Clustering (K-Means)":
        bundle = st.session_state.model
        model = bundle["model"]
        preprocessor = bundle["preprocessor"]
        features = bundle["features"]
        df = get_model_df()
        st.write(f"**Active model:** {st.session_state.model_name}")
        st.caption("Enter raw feature values. The saved K-Means preprocessor applies the same train-fitted median imputation and scaling automatically.")

        inputs = {}
        cols_layout = st.columns(3)
        for i, feat in enumerate(features):
            with cols_layout[i % 3]:
                series = pd.to_numeric(df[feat], errors="coerce")
                default_val = float(series.median()) if series.notna().any() else 0.0
                inputs[feat] = st.number_input(feat, value=round(default_val, 4), key=f"infer_{feat}")

        if st.button("🔮 Predict Cluster"):
            X_new = pd.DataFrame([inputs])[features]
            cluster = model.predict(preprocessor.transform(X_new))[0]
            st.success(f"**Predicted Cluster:** {cluster}")

        st.divider()
        st.markdown("##### Download a standalone inference script")
        script = """import joblib
import pandas as pd

bundle = joblib.load(\"model_bundle.joblib\")
model_bundle = bundle[\"model\"]
model = model_bundle[\"model\"]
preprocessor = model_bundle[\"preprocessor\"]
FEATURES = model_bundle[\"features\"]

def predict(sample: dict):
    X = pd.DataFrame([sample])[FEATURES]
    return int(model.predict(preprocessor.transform(X))[0])

if __name__ == \"__main__\":
    example = {f: None for f in FEATURES}
    print(\"Edit the example values before running:\", example)
"""
        st.download_button("⬇️ Download inference.py", script, "inference.py", "text/x-python")
        st.code(script, language="python")
        return

    model = st.session_state.model
    features = st.session_state.trained_features
    df = get_model_df()
    st.write(f"**Active model:** {st.session_state.model_name}")
    st.caption("Enter raw feature values. The saved pipeline applies the same train-fitted preprocessing automatically.")

    inputs = {}
    cols_layout = st.columns(3)
    for i, feat in enumerate(features):
        with cols_layout[i % 3]:
            if feat in df.columns and pd.api.types.is_numeric_dtype(df[feat]):
                series = pd.to_numeric(df[feat], errors="coerce")
                default_val = float(series.median()) if series.notna().any() else 0.0
                inputs[feat] = st.number_input(feat, value=round(default_val, 4), key=f"infer_{feat}")
            else:
                options = []
                if feat in df.columns:
                    options = df[feat].dropna().astype(str).value_counts().index.tolist()[:200]
                if options:
                    inputs[feat] = st.selectbox(feat, options, key=f"infer_{feat}")
                else:
                    inputs[feat] = st.text_input(feat, key=f"infer_{feat}")

    if st.button("🔮 Predict"):
        X_new = pd.DataFrame([inputs])[features]
        raw_pred = model.predict(X_new)[0]
        enc = st.session_state.target_encoder
        pred = decode_target([raw_pred], enc)[0] if enc is not None else raw_pred
        st.success(f"**Prediction:** {pred}")
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_new)[0]
            class_labels = enc.classes_ if enc is not None else getattr(model, "classes_", range(len(proba)))
            st.write("Class probabilities:")
            st.bar_chart(pd.Series(proba, index=[str(x) for x in class_labels]))

    st.divider()
    st.markdown("##### Download a standalone inference script")
    script = """import joblib
import pandas as pd

bundle = joblib.load(\"model_bundle.joblib\")
model = bundle[\"model\"]
FEATURES = bundle[\"features\"]
target_encoder = bundle.get(\"target_encoder\")

def predict(sample: dict):
    X = pd.DataFrame([sample])[FEATURES]
    pred = model.predict(X)[0]
    if target_encoder is not None:
        pred = target_encoder.inverse_transform([int(pred)])[0]
    return pred

if __name__ == \"__main__\":
    example = {f: None for f in FEATURES}
    print(\"Edit the example values before running:\", example)
"""
    st.download_button("⬇️ Download inference.py", script, "inference.py", "text/x-python")
    st.code(script, language="python")


def page_modeling():
    section_header("🤖", "Modeling", "Train, tune, compare, evaluate, and deploy.")
    require_data()
    tabs = st.tabs(["🚀 Train a Model", "🔍 Hyperparameter Tuning", "🏁 Compare All Models",
                     "🏆 Select & Save Best", "📈 Model Evaluation", "🔮 Inference"])
    with tabs[0]: sub_train_model()
    with tabs[1]: sub_hyperparameter_tuning()
    with tabs[2]: sub_compare_models()
    with tabs[3]: sub_select_best_model()
    with tabs[4]: sub_model_evaluation()
    with tabs[5]: sub_inference()


# ============================================================================
# SECTION: EXPORT
# ============================================================================
def page_export():
    section_header("💾", "Export", "Download your working dataset and the complete trained model bundle.")
    require_data()
    df = get_df()

    st.subheader("Download processed/working dataset")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download CSV", csv, "processed_data.csv", "text/csv")
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="data")
    st.download_button("⬇️ Download Excel", buffer.getvalue(), "processed_data.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    if st.session_state.model is not None:
        st.subheader("Download trained model bundle")
        import joblib
        mbuf = io.BytesIO()
        bundle = {
            "model": st.session_state.model,
            "model_name": st.session_state.model_name,
            "problem_type": st.session_state.problem_type,
            "features": st.session_state.trained_features,
            "target": st.session_state.target_col,
            "target_encoder": st.session_state.target_encoder,
        }
        joblib.dump(bundle, mbuf)
        st.download_button(
            "⬇️ Download model bundle (.joblib)", mbuf.getvalue(), "model_bundle.joblib",
            "application/octet-stream"
        )
        st.caption("The bundle contains the fitted preprocessing pipeline + estimator + target decoder + feature list.")

    st.subheader("Pipeline history")
    for i, h in enumerate(st.session_state.history, 1):
        st.write(f"{i}. {h}")

# ============================================================================
# NAVIGATION
# ============================================================================
SECTIONS = {
    "🏠 Home": page_home,
    "📁 Data": page_data,
    "📊 Visualization": page_visualization,
    "⚙️ Preprocessing": page_preprocessing,
    "🤖 Modeling": page_modeling,
    "💾 Export": page_export,
}

with st.sidebar:
    st.markdown("## 🧬 ML Studio Pro")
    st.caption("Manual, dataset-agnostic ML pipeline")
    choice = st.radio("Section", list(SECTIONS.keys()), label_visibility="collapsed")
    st.divider()
    if st.session_state.df is not None:
        st.caption(f"📄 {st.session_state.filename}")
        st.caption(f"{st.session_state.df.shape[0]} rows × {st.session_state.df.shape[1]} cols")
    if st.session_state.model_name:
        st.caption(f"🤖 Active model: {st.session_state.model_name}")
    if not XGBOOST_AVAILABLE:
        st.caption("⚠️ xgboost not installed")

SECTIONS[choice]()
