import io
from pathlib import Path
from urllib.parse import quote_plus

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text


st.set_page_config(
    page_title="Mileage Prediction using Decision Tree Regressor",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f7fafc 0%, #eef3f8 100%);
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 1.4rem;
    }
    .panel {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #dde7f0;
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(32, 56, 85, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
LOGO_PATH = BASE_DIR / "AiSPRY logo.jpg"

CATEGORICAL_COLS = ["Enginetype"]
NUMERICAL_COLS = ["HP", "VOL", "SP", "WT"]
REQUIRED_COLS = CATEGORICAL_COLS + NUMERICAL_COLS


def load_uploaded_file(uploaded_file):
    """Load CSV or Excel into a DataFrame."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix == ".xlsx":
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")


def find_artifact(candidates):
    """Return the first existing artifact path from a list of possible names."""
    for name in candidates:
        path = ARTIFACTS_DIR / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing artifact. Expected one of: {', '.join(candidates)}")


def find_optional_artifact(candidates):
    """Return the first existing optional artifact path, or None if absent."""
    for name in candidates:
        path = ARTIFACTS_DIR / name
        if path.exists():
            return path
    return None


@st.cache_resource
def load_artifacts():
    """Load saved preprocessing objects and model."""
    winsor_path = find_optional_artifact(["winsor.pkl", "winsorizer.pkl"])
    return {
        "num_imputer": joblib.load(find_artifact(["num_imputer.pkl"])),
        "winsor": joblib.load(winsor_path) if winsor_path else None,
        "cat_imputer": joblib.load(find_artifact(["cat_imputer.pkl"])),
        "ohe": joblib.load(find_artifact(["ohe.pkl", "onehot_encoder.pkl"])),
        "model": joblib.load(
            find_artifact(
                [
                    "final_approved_decision_tree_regressor_model.pkl",
                    "best_dt_model.pkl",
                ]
            )
        ),
    }


def validate_columns(df):
    """Check whether all required input columns are present."""
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))


def preprocess_uploaded_data(df, artifacts):
    """Apply the same preprocessing flow used during training."""
    validate_columns(df)

    num_imputer = artifacts["num_imputer"]
    winsor = artifacts["winsor"]
    cat_imputer = artifacts["cat_imputer"]
    ohe = artifacts["ohe"]
    model = artifacts["model"]

    x_num = df[NUMERICAL_COLS].copy()
    x_cat = df[CATEGORICAL_COLS].copy()

    x_num_imputed = pd.DataFrame(
        num_imputer.transform(x_num),
        columns=NUMERICAL_COLS,
        index=df.index,
    )

    if winsor is not None:
        x_num_processed = pd.DataFrame(
            winsor.transform(x_num_imputed),
            columns=NUMERICAL_COLS,
            index=df.index,
        )
    else:
        x_num_processed = x_num_imputed.copy()

    x_cat_imputed = pd.DataFrame(
        cat_imputer.transform(x_cat),
        columns=CATEGORICAL_COLS,
        index=df.index,
    )

    x_cat_encoded = pd.DataFrame(
        ohe.transform(x_cat_imputed),
        columns=ohe.get_feature_names_out(CATEGORICAL_COLS),
        index=df.index,
    )

    x_processed = pd.concat([x_num_processed, x_cat_encoded], axis=1)

    if hasattr(model, "feature_names_in_"):
        for col in model.feature_names_in_:
            if col not in x_processed.columns:
                x_processed[col] = 0
        x_processed = x_processed[list(model.feature_names_in_)]

    return x_processed


def make_predictions(df, artifacts):
    """Generate MPG predictions and append them to the original data."""
    x_processed = preprocess_uploaded_data(df, artifacts)
    predictions = artifacts["model"].predict(x_processed)

    result = df.copy()
    result["Predicted_MPG"] = predictions
    return result


def save_results_to_mysql(raw_df, pred_df, username, password, database_name):
    """Create the database if needed and append uploaded/predicted data."""
    safe_password = quote_plus(password)

    server_engine = create_engine(
        f"mysql+pymysql://{username}:{safe_password}@localhost/",
        pool_pre_ping=True,
    )
    with server_engine.connect() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{database_name}`"))
        conn.commit()

    db_engine = create_engine(
        f"mysql+pymysql://{username}:{safe_password}@localhost/{database_name}",
        pool_pre_ping=True,
    )

    raw_df.to_sql("dt_regressor_uploaded_data", db_engine, if_exists="append", index=False)
    pred_df.to_sql("dt_regressor_predictions", db_engine, if_exists="append", index=False)


def to_csv_bytes(df):
    """Convert output DataFrame to downloadable CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def render_prediction_charts(prediction_df):
    """Render simple charts for the predicted output."""
    st.subheader("Prediction Visualizations")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        if "Enginetype" in prediction_df.columns:
            engine_counts = prediction_df["Enginetype"].value_counts()
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.pie(
                engine_counts.values,
                labels=engine_counts.index,
                autopct="%1.1f%%",
                startangle=90,
            )
            ax.set_title("Uploaded Records by Engine Type")
            ax.axis("equal")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Pie chart skipped because `Enginetype` is not available.")

    with chart_col2:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(
            prediction_df["Predicted_MPG"],
            bins=10,
            color="#6aaed6",
            edgecolor="black",
        )
        ax.set_title("Distribution of Predicted MPG")
        ax.set_xlabel("Predicted MPG")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close(fig)

    if "Enginetype" in prediction_df.columns:
        avg_pred_by_engine = (
            prediction_df.groupby("Enginetype")["Predicted_MPG"]
            .mean()
            .sort_values(ascending=False)
        )
        st.subheader("Average Predicted MPG by Engine Type")
        st.bar_chart(avg_pred_by_engine)


with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.info("Logo file not found. Add `AiSPRY logo.jpg` to the project folder if needed.")

    st.markdown("### Upload Input File")
    uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])

    st.markdown("### MySQL Settings")
    db_username = st.text_input("Username", value="user55")
    db_password = st.text_input("Password", value="user55", type="password")
    db_name = st.text_input("Database name", value="db1")
    save_to_db = st.checkbox("Save results to MySQL", value=True)

    predict_clicked = st.button("Predict", use_container_width=True)


st.title("Mileage Prediction using Decision Tree Regressor")

st.markdown(
    """
    <div class="panel">
        <b>Required input columns:</b> Enginetype, HP, VOL, SP, WT<br>
        <b>Target predicted:</b> MPG<br>
        <b>Model note:</b> Decision Tree Regressor does not require feature scaling.
    </div>
    """,
    unsafe_allow_html=True,
)

if not ARTIFACTS_DIR.exists():
    st.warning(f"Artifacts folder not found at: {ARTIFACTS_DIR}")
elif not any(ARTIFACTS_DIR.iterdir()):
    st.warning(f"Artifacts folder is empty: {ARTIFACTS_DIR}")

uploaded_df = None

if uploaded_file is not None:
    try:
        uploaded_df = load_uploaded_file(uploaded_file)
        st.success("File uploaded successfully.")
        st.subheader("Uploaded Dataset Preview")
        st.dataframe(uploaded_df, use_container_width=True, height=300)
    except Exception as exc:
        st.error(f"File format error: {exc}")

if predict_clicked:
    if uploaded_df is None:
        st.error("Please upload a valid CSV or Excel file before clicking Predict.")
    else:
        try:
            artifacts = load_artifacts()
            prediction_df = make_predictions(uploaded_df, artifacts)

            st.success("Prediction completed successfully.")

            st.subheader("Prediction Output")
            st.dataframe(prediction_df, use_container_width=True, height=360)
            render_prediction_charts(prediction_df)

            st.markdown(
                f"""
                <div class="panel">
                    <b>Number of uploaded rows:</b> {len(prediction_df)}<br>
                    <b>Average predicted MPG:</b> {prediction_df['Predicted_MPG'].mean():.2f}<br>
                    <b>Minimum predicted MPG:</b> {prediction_df['Predicted_MPG'].min():.2f}<br>
                    <b>Maximum predicted MPG:</b> {prediction_df['Predicted_MPG'].max():.2f}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.download_button(
                label="Download Predictions as CSV",
                data=to_csv_bytes(prediction_df),
                file_name="decision_tree_regressor_predictions.csv",
                mime="text/csv",
            )

            if save_to_db:
                try:
                    save_results_to_mysql(
                        raw_df=uploaded_df,
                        pred_df=prediction_df,
                        username=db_username,
                        password=db_password,
                        database_name=db_name,
                    )
                    st.success("Uploaded data and predictions were saved to MySQL successfully.")
                except Exception as exc:
                    st.warning(
                        "Prediction succeeded, but saving to MySQL failed. "
                        f"Check the database credentials in the sidebar. Details: {exc}"
                    )
            else:
                st.info("Prediction completed without saving to MySQL.")

        except FileNotFoundError as exc:
            st.error(f"Artifact loading error: {exc}")
        except ValueError as exc:
            st.error(f"Input validation error: {exc}")
        except Exception as exc:
            st.error(f"Prediction error: {exc}")
