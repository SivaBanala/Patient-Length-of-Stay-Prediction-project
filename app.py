import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Patient Length of Stay Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "models/best_patient_los_model.pkl"
DATA_PATH = "Patient_Length_of_Stay.csv"

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #eef5ff, #f8fbff);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102a43, #176b87);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #12304a;
}

.subtitle {
    color: #58738b;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border-left: 5px solid #13a89e;
    box-shadow: 0 4px 14px rgba(0,0,0,0.06);
}

.result-card {
    background: linear-gradient(120deg, #087f8c, #13a89e);
    color: white;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
}

.section-title {
    color: #087f8c;
    font-size: 22px;
    font-weight: 700;
    padding-bottom: 8px;
}

div.stButton > button {
    background: linear-gradient(90deg, #087f8c, #13a89e);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: #075e68;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL AND DATASET
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not os.path.exists(DATA_PATH):
    st.error(f"Dataset file not found: {DATA_PATH}")
    st.stop()

try:
    model = load_model()
    df = load_dataset()
except Exception as error:
    st.error(f"Could not load project files: {error}")
    st.stop()


# --------------------------------------------------
# GET THE MODEL'S REQUIRED INPUT FEATURES
# --------------------------------------------------

try:
    feature_columns = list(
        model.named_steps["preprocessor"].feature_names_in_
    )
except Exception:
    st.error(
        "Could not identify the model input columns. "
        "Check that your saved model is the complete preprocessing pipeline."
    )
    st.stop()

missing_columns = [
    col for col in feature_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Dataset is missing model columns: {missing_columns}")
    st.stop()

# Use only the features that were used during training.
input_data = df[feature_columns].copy()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🏥 Patient LOS System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🧑 Patient Prediction",
        "📊 Dataset Overview",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("AI-powered educational prediction system")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "🏠 Home":

    st.markdown(
        '<div class="main-title">🏥 Patient Length of Stay Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Machine Learning Based Hospital Stay Estimation</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""<div class="metric-card">
            <h4>📁 Dataset Records</h4>
            <h2>{len(df):,}</h2>
            <p>Patient records</p>
            </div>""",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""<div class="metric-card">
            <h4>📌 Model Features</h4>
            <h2>{len(feature_columns)}</h2>
            <p>Input variables</p>
            </div>""",
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """<div class="metric-card">
            <h4>🤖 ML Application</h4>
            <h2>Regression</h2>
            <p>Length-of-stay estimation</p>
            </div>""",
            unsafe_allow_html=True
        )

    st.write("")
    st.markdown("## Welcome to the Patient LOS System")

    st.write("""
    This application uses a trained Machine Learning regression model
    to estimate the expected hospital stay duration based on patient
    and admission information.
    """)

    st.markdown("### How does it work?")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.info("**Step 1**\n\nEnter patient and clinical details.")

    with step2:
        st.info("**Step 2**\n\nThe trained ML model processes the information.")

    with step3:
        st.success("**Step 3**\n\nView the estimated hospital stay.")

    st.warning(
        "Educational project only. Predictions are not medical advice "
        "and must not be used for clinical decisions."
    )


# --------------------------------------------------
# PATIENT PREDICTION PAGE
# --------------------------------------------------

elif page == "🧑 Patient Prediction":

    st.markdown(
        '<div class="main-title">🧑 Patient Information</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter all required information below to estimate the patient's "
        "hospital length of stay."
    )

    patient_data = {}

    with st.form("patient_form"):

        st.markdown("### 🩺 Clinical and Admission Details")

        columns = st.columns(2)

        for index, feature in enumerate(feature_columns):

            series = input_data[feature]
            column = columns[index % 2]

            with column:

                # Categorical features
                if (
                    series.dtype == "object"
                    or str(series.dtype) == "category"
                    or series.nunique(dropna=True) <= 10
                    and series.nunique(dropna=True) > 0
                ):

                    options = series.dropna().unique().tolist()

                    if options:
                        patient_data[feature] = st.selectbox(
                            feature.replace("_", " ").title(),
                            options,
                            key=f"input_{feature}"
                        )
                    else:
                        st.warning(f"No available values for {feature}")

                # Numerical features
                else:

                    numeric_series = pd.to_numeric(
                        series, errors="coerce"
                    ).dropna()

                    if numeric_series.empty:
                        st.warning(f"No numeric values for {feature}")
                        continue

                    median_value = float(numeric_series.median())

                    patient_data[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=median_value,
                        key=f"input_{feature}"
                    )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔍 Predict Hospital Stay"
        )

    if submitted:

        if len(patient_data) != len(feature_columns):
            st.error("Please provide valid values for all required features.")
            st.stop()

        try:
            patient_df = pd.DataFrame(
                [patient_data],
                columns=feature_columns
            )

            # Convert values to the same data types as training data.
            for feature in feature_columns:
                if pd.api.types.is_numeric_dtype(input_data[feature]):
                    patient_df[feature] = pd.to_numeric(
                        patient_df[feature], errors="raise"
                    )

            prediction = float(model.predict(patient_df)[0])

            st.markdown("---")
            st.markdown("## 🎯 Prediction Result")

            st.markdown(
                f"""
                <div class="result-card">
                    <h3>Estimated Hospital Stay</h3>
                    <h1>{max(0, prediction):.2f} Days</h1>
                    <p>Machine Learning Model Prediction</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")
            st.success(
                f"Estimated length of stay: {max(0, prediction):.2f} days"
            )

            st.caption(
                "This is a model estimate, not a guaranteed discharge date "
                "or a clinical recommendation."
            )

            with st.expander("View submitted patient information"):
                st.dataframe(patient_df, use_container_width=True)

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

elif page == "📊 Dataset Overview":

    st.markdown(
        '<div class="main-title">📊 Dataset Overview</div>',
        unsafe_allow_html=True
    )

    st.write("Explore the dataset used in this project.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Columns", len(df.columns))
    col3.metric("Model Input Features", len(feature_columns))

    st.markdown("### Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("### Length of Stay Distribution")

    if "lengthofstay" in df.columns:

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.hist(
            df["lengthofstay"].dropna(),
            bins=25,
            edgecolor="black"
        )

        ax.set_title("Distribution of Patient Length of Stay")
        ax.set_xlabel("Length of Stay (Days)")
        ax.set_ylabel("Number of Patients")

        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Missing Values")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if len(missing) > 0:
        st.dataframe(
            missing.rename("Missing Values").to_frame(),
            use_container_width=True
        )
    else:
        st.success("No missing values found in the dataset.")


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="main-title">ℹ️ About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project Objective")

    st.write("""
    The objective of this project is to estimate the expected duration
    of a patient's hospital stay using clinical and admission-related
    information.
    """)

    st.markdown("### Technologies Used")

    st.markdown("""
    - **Python:** Programming language
    - **Pandas and NumPy:** Data processing
    - **Scikit-learn:** Machine Learning and preprocessing
    - **Matplotlib:** Data visualization
    - **Streamlit:** Web application
    - **Joblib:** Model loading
    """)

    st.markdown("### Machine Learning Workflow")

    st.write("""
    1. Data collection
    2. Exploratory Data Analysis
    3. Data preprocessing
    4. Regression model development
    5. Model evaluation and comparison
    6. Hyperparameter tuning
    7. Streamlit deployment
    """)

    st.info(
        "This application is intended for academic demonstration "
        "and machine learning learning purposes only."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "<center>🏥 Patient Length of Stay Prediction | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
