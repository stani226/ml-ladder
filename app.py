from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Titanic Group Leakage Audit", layout="wide")
st.title("Titanic Group Leakage & Calibration Audit")

base_dir = Path(__file__).parent
data_path = base_dir / "data" / "train.csv"
logs_dir = base_dir / "logs"

NUMERIC_COLS = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_COLS = ["Sex", "Embarked"]


@st.cache_resource
def train_interactive_models(csv_path: Path):
    df = pd.read_csv(csv_path)
    features = NUMERIC_COLS + CATEGORICAL_COLS
    X = df[features]
    y = df["Survived"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_COLS),
        ("cat", categorical_pipe, CATEGORICAL_COLS),
    ])

    models = {
        "rf": Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=42)),
        ]),
        "logreg": Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
    }
    for pipe in models.values():
        pipe.fit(X, y)

    medians = {col: float(df[col].median()) for col in NUMERIC_COLS}
    return models, medians


tab_sim, tab_audit = st.tabs(["Interactive Passenger Check", "Saved Audit Logs"])

with tab_sim:
    st.caption(
        "Fits on data/train.csv (cached in memory). Note: single-row custom inputs do not "
        "include ticket-group leakage signals from the GroupKFold audit."
    )

    if not data_path.exists():
        st.error(f"Missing dataset at {data_path}")
    else:
        models, medians = train_interactive_models(data_path)

        col1, col2, col3 = st.columns(3)
        with col1:
            sex = st.selectbox("Sex", ["female", "male"])
            pclass = st.selectbox("Pclass", [1, 2, 3], index=2)
            embarked = st.selectbox("Embarked", ["S", "C", "Q"])
        with col2:
            age = st.number_input("Age", min_value=0.0, max_value=100.0, value=float(round(medians["Age"], 1)), step=1.0)
            fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=float(round(medians["Fare"], 2)), step=1.0)
        with col3:
            sibsp = st.number_input("SibSp (siblings/spouses)", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("Parch (parents/children)", min_value=0, max_value=10, value=0, step=1)

        model_choice = st.radio("Model", ["rf", "logreg"], horizontal=True)
        threshold = st.slider("Decision threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)

        input_df = pd.DataFrame([{
            "Pclass": pclass,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Sex": sex,
            "Embarked": embarked,
        }])

        prob = float(models[model_choice].predict_proba(input_df)[0, 1])
        pred = int(prob >= threshold)
        subgroup = f"{sex}_P{pclass}"

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Survival Prob", f"{prob:.3f}")
        m2.metric("Prediction", "Survived (1)" if pred == 1 else "Did Not Survive (0)")
        m3.metric("Subgroup", subgroup)

        if subgroup in {"female_P3", "male_P1"}:
            st.warning(
                f"High-error audit subgroup ({subgroup}): in the saved logs, both split modes "
                "show elevated Brier error and lower accuracy here."
            )

with tab_audit:
    summary_path = logs_dir / "summary.csv"
    runs_path = logs_dir / "per_seed_runs.csv"
    subgroup_path = logs_dir / "subgroup_audit.txt"

    if summary_path.exists():
        st.subheader("Overall Summary (5 Seeds, Out-of-Fold)")
        st.dataframe(pd.read_csv(summary_path), width="stretch")

    if runs_path.exists():
        st.subheader("Per-Seed Runs")
        st.dataframe(pd.read_csv(runs_path), width="stretch")

    if subgroup_path.exists():
        st.subheader("Subgroup Audit (Sex x Pclass)")
        st.code(subgroup_path.read_text(encoding="utf-8"), language="text")


