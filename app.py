# ==========================================================
# House Price Predictor
# Professional Streamlit App
# Part 10A
# ==========================================================

import os
import streamlit as st
import pandas as pd
import joblib

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# Custom CSS
# ==========================================================

st.markdown("""
<style>

.main-title{
    font-size:40px;
    font-weight:bold;
    color:#1565C0;
}

.sub-title{
    font-size:18px;
    color:gray;
}

.footer{
    text-align:center;
    color:gray;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# Load Models & Scaler
# ==========================================================

@st.cache_resource
def load_models():
    model_paths = {
        "Linear Regression": "models/linear_regression.pkl",
        "Decision Tree": "models/decision_tree.pkl",
        "Random Forest": "models/random_forest.pkl",
    }

    scaler_path = "models/scaler.pkl"

    missing_files = [
        path for path in list(model_paths.values()) + [scaler_path]
        if not os.path.exists(path)
    ]
    if missing_files:
        raise FileNotFoundError(
            "Required model file(s) not found: " + ", ".join(missing_files)
        )

    loaded_models = {
        name: joblib.load(path)
        for name, path in model_paths.items()
    }
    loaded_scaler = joblib.load(scaler_path)

    return loaded_models, loaded_scaler


FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

try:
    models, scaler = load_models()
    model_error = None
except Exception as exc:
    models, scaler = {}, None
    model_error = str(exc)

# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("🏠 House Price Predictor")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🤖 Prediction",
        "📂 Batch Prediction",
        "📊 Dashboard",
        "📈 Model Performance",
        "🖼 Visualizations",
        "ℹ About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("Best Model: Random Forest")

st.sidebar.write("✅ Random Forest")

st.sidebar.markdown("---")

st.sidebar.write("Algorithms Used")

st.sidebar.write("✔ Linear Regression")
st.sidebar.write("✔ Decision Tree")
st.sidebar.write("✔ Random Forest")

st.sidebar.markdown("---")

st.sidebar.info("University Project")

# ==========================================================
# Next Parts
# ==========================================================
#
# Part 10B:
# Home Page
#
# Part 10C:
# Manual Prediction
#
# Part 11:
# CSV Upload
#
# Part 12:
# Dashboard + About
#
# ==========================================================

# ==========================================================
# HOME PAGE
# Part 10B
# ==========================================================

if page == "🏠 Home":

    st.markdown(
        "<h1 class='main-title'>🏠 House Price Prediction System</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p class='sub-title'>Machine Learning Based House Price Prediction</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ==========================
    # Metrics
    # ==========================

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="📂 Dataset",
            value="20,640 Rows"
        )

    with col2:
        st.metric(
            label="📊 Features",
            value="8"
        )

    with col3:
        st.metric(
            label="🤖 ML Models",
            value="3"
        )

    st.markdown("---")

    # ==========================
    # Project Overview
    # ==========================

    st.header("📌 Project Overview")

    st.write("""
This application predicts house prices using different Machine Learning algorithms.

The project compares multiple models and selects the best one for prediction.

The current best-performing model is **Random Forest Regressor**.
""")

    st.markdown("---")

    # ==========================
    # Technologies
    # ==========================

    st.header("🛠 Technologies Used")

    tech1, tech2 = st.columns(2)

    with tech1:

        st.success("Python")

        st.success("Streamlit")

        st.success("Pandas")

        st.success("NumPy")

    with tech2:

        st.success("Scikit-Learn")

        st.success("Matplotlib")

        st.success("Seaborn")

        st.success("Joblib")

    st.markdown("---")

    # ==========================
    # Features
    # ==========================

    st.header("✨ Project Features")

    features = [
        "🏠 Manual House Price Prediction",
        "📂 CSV Upload",
        "📥 Batch Prediction",
        "📊 Dashboard",
        "📈 Model Comparison",
        "📉 Data Visualization",
        "💾 Download Prediction CSV",
        "🤖 Machine Learning Models"
    ]

    for feature in features:
        st.write(feature)

    st.markdown("---")

    # ==========================
    # Project Summary
    # ==========================

    st.header("📋 Project Summary")

    summary = pd.DataFrame({

        "Property": [

            "Dataset",

            "Rows",

            "Features",

            "Target",

            "Algorithms",

            "Best Model"

        ],

        "Value": [

            "California Housing",

            "20,640",

            "8",

            "House Price",

            "3",

            "Random Forest"

        ]

    })

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.markdown("---")

    st.info("➡️ Use the Navigation Menu from the Sidebar to continue.")

    
    # ==========================================================
# MANUAL PREDICTION
# Part 10C - Selectable ML Models
# ==========================================================

elif page == "🤖 Prediction":

    st.title("🤖 Manual House Price Prediction")
    st.write(
        "Select a machine learning model, enter the house information, "
        "and predict the estimated house price."
    )
    st.markdown("---")

    if model_error:
        st.error("Prediction unavailable: " + model_error)
    else:
        st.subheader("1. Select Prediction Model")

        model_options = [
            "Linear Regression",
            "Decision Tree",
            "Random Forest",
        ]

        selected_model_name = st.selectbox(
            "Choose Machine Learning Algorithm",
            model_options,
            index=model_options.index("Random Forest"),
            key="manual_prediction_model",
        )
        selected_model = models[selected_model_name]
        st.info(f"Selected Model: {selected_model_name}")

        st.markdown("---")
        st.subheader("2. Enter House Information")

        col1, col2 = st.columns(2)

        with col1:
            med_inc = st.number_input(
                "Median Income (MedInc)",
                min_value=0.0, value=5.0, step=0.1,
                key="manual_med_inc",
            )
            house_age = st.number_input(
                "House Age",
                min_value=1.0, value=20.0, step=1.0,
                key="manual_house_age",
            )
            ave_rooms = st.number_input(
                "Average Rooms",
                min_value=0.1, value=6.0, step=0.1,
                key="manual_ave_rooms",
            )
            ave_bedrms = st.number_input(
                "Average Bedrooms",
                min_value=0.1, value=1.0, step=0.1,
                key="manual_ave_bedrms",
            )

        with col2:
            population = st.number_input(
                "Population",
                min_value=1.0, value=1000.0, step=10.0,
                key="manual_population",
            )
            ave_occup = st.number_input(
                "Average Occupancy",
                min_value=0.1, value=3.0, step=0.1,
                key="manual_ave_occup",
            )
            latitude = st.number_input(
                "Latitude",
                min_value=-90.0, max_value=90.0,
                value=34.0, step=0.01,
                key="manual_latitude",
            )
            longitude = st.number_input(
                "Longitude",
                min_value=-180.0, max_value=180.0,
                value=-118.0, step=0.01,
                key="manual_longitude",
            )

        st.markdown("---")
        st.subheader("3. Generate Prediction")

        if st.button(
            "🏠 Predict House Price",
            type="primary",
            use_container_width=True,
            key="manual_predict_button",
        ):
            try:
                input_data = pd.DataFrame(
                    [[
                        med_inc,
                        house_age,
                        ave_rooms,
                        ave_bedrms,
                        population,
                        ave_occup,
                        latitude,
                        longitude,
                    ]],
                    columns=FEATURES,
                )

                scaled_data = scaler.transform(input_data)
                prediction = float(selected_model.predict(scaled_data)[0])

                if pd.isna(prediction):
                    raise ValueError("The selected model returned an invalid result.")

                price = prediction * 100000

                st.success("Prediction Completed Successfully!")
                st.markdown("## 🏡 Prediction Result")
                st.metric(
                    label="Estimated House Price",
                    value=f"${price:,.2f}",
                )
                st.info(f"Prediction generated using: {selected_model_name}")
                st.caption(
                    "MedHouseVal is converted from units of $100,000 "
                    "to the estimated dollar value."
                )

                st.markdown("---")
                st.subheader("Input Summary")
                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True,
                )

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")


# ==========================================================
# BATCH PREDICTION (CSV UPLOAD)
# Part 11 - Selectable ML Models
# ==========================================================

elif page == "📂 Batch Prediction":

    st.title("📂 Batch House Price Prediction")
    st.write("Upload a CSV file and select the model for multiple predictions.")
    st.markdown("---")

    if model_error:
        st.error("Batch prediction unavailable: " + model_error)
    else:
        batch_model_name = st.selectbox(
            "Select Prediction Model",
            ["Linear Regression", "Decision Tree", "Random Forest"],
            index=2,
            key="batch_prediction_model",
        )
        batch_model = models[batch_model_name]
        st.info(f"Selected Model: {batch_model_name}")

        uploaded_file = st.file_uploader(
            "Choose CSV File",
            type=["csv"],
            key="batch_csv_upload",
        )

        st.caption("Required columns: " + ", ".join(FEATURES))

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.subheader("Uploaded Dataset")
                st.dataframe(df.head(20), use_container_width=True)

                missing = [column for column in FEATURES if column not in df.columns]

                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                else:
                    input_df = df[FEATURES].apply(pd.to_numeric, errors="coerce")

                    if input_df.isna().any().any():
                        st.error(
                            "Some required feature values are missing or non-numeric. "
                            "Please correct the CSV and upload it again."
                        )
                    else:
                        scaled_data = scaler.transform(input_df)
                        predictions = batch_model.predict(scaled_data)

                        result_df = df.copy()
                        result_df["Predicted Price ($)"] = predictions * 100000
                        result_df["Prediction Model"] = batch_model_name

                        st.success(
                            f"Prediction completed for {len(result_df):,} row(s) "
                            f"using {batch_model_name}."
                        )
                        st.subheader("Prediction Results")
                        st.dataframe(result_df, use_container_width=True)

                        csv_data = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Prediction CSV",
                            data=csv_data,
                            file_name="house_price_predictions.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

            except Exception as exc:
                st.error(f"Could not process the CSV file: {exc}")


# ==========================================================
# DASHBOARD
# Part 12A
# ==========================================================

elif page == "📊 Dashboard":

    st.title("📊 Project Dashboard")

    st.markdown("---")

    # ===============================
    # Top Metrics
    # ===============================

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Dataset Rows",
            "20,640"
        )

    with col2:
        st.metric(
            "Features",
            "8"
        )

    with col3:
        st.metric(
            "ML Models",
            "3"
        )

    with col4:
        st.metric(
            "Best Model",
            "Random Forest"
        )

    st.markdown("---")

    # ===============================
    # Dataset Information
    # ===============================

    st.subheader("📂 Dataset Information")

    dataset_info = pd.DataFrame({

        "Property":[
            "Dataset Name",
            "Rows",
            "Columns",
            "Target Variable",
            "Missing Values"
        ],

        "Value":[
            "California Housing",
            "20640",
            "9",
            "MedHouseVal",
            "0"
        ]

    })

    st.dataframe(
        dataset_info,
        use_container_width=True
    )

    st.markdown("---")

    # ===============================
    # Model Information
    # ===============================

    st.subheader("🤖 Machine Learning Models")

    model_info_df = pd.DataFrame({

        "Model":[

            "Linear Regression",

            "Decision Tree",

            "Random Forest"

        ],

        "Purpose":[

            "Baseline Model",

            "Tree-Based Prediction",

            "Best Prediction Model"

        ]

    })

    st.dataframe(
        model_info_df,
        use_container_width=True
    )

    st.markdown("---")

    # ===============================
    # Model Comparison
    # ===============================

    st.subheader("📈 Model Performance")

    try:

        result = pd.read_csv(
            "results/model_comparison.csv"
        )

        st.dataframe(
            result,
            use_container_width=True
        )

    except:

        st.warning(
            "model_comparison.csv not found.\nRun compare_models.py first."
        )

    st.markdown("---")

    st.success("🏆 Random Forest is the Best Performing Model.")

    # ==========================================================
# MODEL PERFORMANCE
# Part 12B
# ==========================================================

elif page == "📈 Model Performance":

    st.title("📈 Model Performance")

    st.markdown("---")

    st.write("Performance comparison of Machine Learning Models.")

    try:

        result = pd.read_csv("results/model_comparison.csv")

        st.dataframe(result, use_container_width=True)

    except:

        st.warning("Run compare_models.py first.")

    st.markdown("---")

    if os.path.exists("images/model_comparison.png"):

        st.image(
            "images/model_comparison.png",
            caption="Model Comparison Graph",
            use_container_width=True
        )

    else:

        st.info("Model comparison graph not found.")


# ==========================================================
# VISUALIZATION PAGE
# ==========================================================

elif page == "🖼 Visualizations":

    st.title("🖼 Data Visualization")

    st.markdown("---")

    images = [

        ("Histogram", "images/histogram.png"),

        ("Correlation Heatmap", "images/heatmap.png"),

        ("Box Plot", "images/boxplot.png"),

        ("Scatter Plot", "images/scatter.png")

    ]

    for title, path in images:

        st.subheader(title)

        if os.path.exists(path):

            st.image(path, use_container_width=True)

        else:

            st.warning(f"{title} not found.")


# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "ℹ About":

    st.title("ℹ About This Project")

    st.markdown("---")

    st.write("""
## House Price Predictor

This is a Machine Learning based House Price Prediction System.

### Developer

**Sabbir**

### University Project

B.Sc. in Software Engineering

### Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

### Machine Learning Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Dataset

California Housing Dataset

### Project Features

✅ Manual Prediction

✅ Batch Prediction

✅ CSV Upload

✅ Dashboard

✅ Model Comparison

✅ Data Visualization

✅ Download Prediction CSV

""")

    st.success("Thank you for using the House Price Predictor!")

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:gray;">
        © 2026 Sabbir | House Price Predictor |
        Developed using Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)