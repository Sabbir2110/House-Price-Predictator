# ==========================================================
# House Price Predictor - Professional Streamlit Website
# Developer: Sabbir
# ==========================================================

import os
import glob
import joblib
import streamlit as st
import pandas as pd

# -------------------- Page Configuration --------------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- Custom CSS --------------------
st.markdown("""
<style>
.main-title {
    font-size: 2.5rem;
    font-weight: 800;
    color: #1565C0;
}
.sub-title {
    color: #64748b;
    font-size: 1.05rem;
}
div[data-testid="stMetric"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    padding: 16px;
    border-radius: 12px;
}
.footer {
    text-align: center;
    color: #64748b;
    padding: 18px 0;
}
</style>
""", unsafe_allow_html=True)


# -------------------- File / Model Helpers --------------------

# -------------------- File / Model Helpers --------------------

@st.cache_resource
def load_models():
    model_paths = {
        "Linear Regression": "models/linear_regression.pkl",
        "Decision Tree": "models/decision_tree.pkl",
        "Random Forest": "models/random_forest.pkl"
    }

    scaler_path = "models/scaler.pkl"

    for name, path in model_paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} model not found: {path}"
            )

    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler file not found: {scaler_path}"
        )

    models = {
        name: joblib.load(path)
        for name, path in model_paths.items()
    }

    scaler = joblib.load(scaler_path)

    return models, scaler


@st.cache_data
def load_comparison():
    path = "results/model_comparison.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()



@st.cache_data
def load_comparison():
    path = "results/model_comparison.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

try:
    models, scaler = load_models()
    model_error = None
except Exception as exc:
    models, scaler = {}, None
    model_error = str(exc)

model = models.get("Random Forest")

comparison_df = load_comparison()


# -------------------- Sidebar --------------------
st.sidebar.title("🏠 House Price Predictor")
st.sidebar.caption("Machine Learning Based Web Application")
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
st.sidebar.write("**Algorithms Used**")
st.sidebar.write("• Linear Regression")
st.sidebar.write("• Decision Tree")
st.sidebar.write("• Random Forest")
st.sidebar.markdown("---")
st.sidebar.info("B.Sc. Software Engineering Project")

if model_error:
    st.error(f"Model loading error: {model_error}")
    st.info("Check that models/random_forest.pkl and models/scaler.pkl exist.")


# ==========================================================
# HOME PAGE
# ==========================================================
if page == "🏠 Home":
    st.markdown(
        "<div class='main-title'>🏠 House Price Prediction System</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<div class='sub-title'>Machine Learning Based House Price Prediction</div>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📂 Dataset Records", "20,640")
    c2.metric("🧩 Features", "8")
    c3.metric("🤖 ML Algorithms", "3")
    c4.metric("🏆 Best Model", "Random Forest")

    st.markdown("---")
    st.header("📌 Project Overview")
    st.write(
        "This application estimates house values using machine learning. "
        "It compares Linear Regression, Decision Tree and Random Forest, "
        "and uses the selected Random Forest model for prediction."
    )

    st.subheader("✨ Main Features")
    feature_cols = st.columns(2)
    features = [
        "Manual House Price Prediction",
        "CSV Batch Prediction",
        "Interactive Project Dashboard",
        "Model Performance Comparison",
        "Data Visualization Gallery",
        "Download Prediction Results"
    ]
    for index, feature in enumerate(features):
        with feature_cols[index % 2]:
            st.success(f"✓ {feature}")

    st.markdown("---")
    st.subheader("🛠 Technologies Used")
    st.write(
        "Python  •  Streamlit  •  Pandas  •  NumPy  •  "
        "Scikit-learn  •  Matplotlib  •  Seaborn  •  Joblib"
    )



(.venv) PS D:\Project-1\House-Price-Predictator-main> Get-Content app.py | Select-Object -Skip 195 -First 115



# ==========================================================
# MANUAL PREDICTION
# ==========================================================
elif page == "ðŸ¤– Prediction":
    st.title("ðŸ¤– Manual House Price Prediction")
    st.write("Select a machine learning model and enter house information.")
    st.markdown("---")

    if model_error:
        st.warning("Prediction unavailable: " + model_error)

    else:
        # Model Selection
        selected_model_name = st.selectbox(
            "Select Prediction Model",
            [
                "Random Forest",
                "Linear Regression",
                "Decision Tree"
            ],
            index=0
        )

        selected_model = models[selected_model_name]

        st.info(f"Selected Model: {selected_model_name}")

        left, right = st.columns(2)

        with left:
            med_inc = st.number_input(
                "Median Income (MedInc)",
                min_value=0.0, value=5.0, step=0.1
            )

            house_age = st.number_input(
                "House Age",
                min_value=1.0, value=20.0, step=1.0
            )

            ave_rooms = st.number_input(
                "Average Rooms",
                min_value=0.1, value=6.0, step=0.1
            )

            ave_bedrms = st.number_input(
                "Average Bedrooms",
                min_value=0.1, value=1.0, step=0.1
            )

        with right:
            population = st.number_input(
                "Population",
                min_value=1.0, value=1000.0, step=10.0
            )

            ave_occup = st.number_input(
                "Average Occupancy",
                min_value=0.1, value=3.0, step=0.1
            )

            latitude = st.number_input(
                "Latitude",
                value=34.0, step=0.01
            )

            longitude = st.number_input(
                "Longitude",
                value=-118.0, step=0.01
            )

        st.markdown("---")

        if st.button(
            "Predict House Price",
            type="primary",
            use_container_width=True
        ):

            input_data = pd.DataFrame([[
                med_inc,
                house_age,
                ave_rooms,
                ave_bedrms,
                population,
                ave_occup,
                latitude,
                longitude
            ]], columns=FEATURES)

            try:
                scaled_data = scaler.transform(input_data)

                prediction = float(
                    selected_model.predict(scaled_data)[0]
                )

                price = prediction * 100000

                st.success("Prediction Completed Successfully!")

                st.subheader("Prediction Result")

                st.metric(
                    "Estimated House Price",
                    f"${price:,.2f}"
                )

                st.caption(
                    f"Prediction generated using {selected_model_name}."
                )




# ==========================================================
# BATCH PREDICTION
# ==========================================================
elif page == "📂 Batch Prediction":
    st.title("📂 Batch House Price Prediction")

    st.write(
        "Upload a CSV file containing the eight required input features."
    )

    st.info("Required columns: " + ", ".join(FEATURES))

    if model_error:
        st.warning("Batch prediction unavailable: " + model_error)

    else:
        selected_model_name = st.selectbox(
            "Select Prediction Model",
            [
                "Random Forest",
                "Linear Regression",
                "Decision Tree"
            ],
            index=0,
            key="batch_model"
        )

        selected_model = models[selected_model_name]

        st.info(f"Selected Model: {selected_model_name}")

        uploaded_file = st.file_uploader(
            "Choose CSV File",
            type=["csv"]
        )

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)

                st.subheader("Uploaded Dataset")

                st.dataframe(
                    df.head(20),
                    use_container_width=True
                )

                missing = [
                    column for column in FEATURES
                    if column not in df.columns
                ]

                if missing:
                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing)
                    )

                else:
                    input_df = df[FEATURES].apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    if input_df.isna().any().any():
                        st.error(
                            "Some required feature values are missing "
                            "or non-numeric. Please clean the CSV."
                        )

                    else:
                        scaled = scaler.transform(input_df)

                        predictions = selected_model.predict(scaled)

                        result_df = df.copy()

                        result_df["Predicted Price ($)"] = (
                            predictions * 100000
                        )

                        st.success(
                            f"Prediction completed for "
                            f"{len(result_df):,} rows."
                        )

                        st.subheader("Prediction Results")

                        st.dataframe(
                            result_df,
                            use_container_width=True
                        )

                        csv_data = result_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Prediction CSV",
                            data=csv_data,
                            file_name="prediction_result.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

            except Exception as exc:
                st.error(
                    f"Could not process the CSV file: {exc}"
                )



# ==========================================================
# PROFESSIONAL DASHBOARD
# ==========================================================
elif page == "📊 Dashboard":
    st.title("📊 Project Dashboard")
    st.caption("Overview of the dataset, machine learning models and evaluation results.")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records", "20,640")
    c2.metric("Input Features", "8")
    c3.metric("Algorithms", "3")
    c4.metric("Selected Model", "Random Forest")

    st.markdown("---")
    left, right = st.columns([1, 1])

    with left:
        st.subheader("📂 Dataset Information")
        dataset_info = pd.DataFrame({
            "Property": ["Dataset", "Total Rows", "Input Features", "Total Columns", "Target Variable"],
            "Value": ["California Housing", "20,640", "8", "9", "MedHouseVal"]
        })
        st.dataframe(dataset_info, use_container_width=True, hide_index=True)

    with right:
        st.subheader("🤖 Machine Learning Models")
        model_info = pd.DataFrame({
            "Model": ["Linear Regression", "Decision Tree", "Random Forest"],
            "Role": ["Baseline", "Tree-based model", "Selected model"]
        })
        st.dataframe(model_info, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🏆 Model Comparison")

    if not comparison_df.empty:
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        numeric_columns = comparison_df.select_dtypes(include="number").columns.tolist()
        model_column = next(
            (col for col in comparison_df.columns
             if any(word in col.lower() for word in ["model", "algorithm", "name"])),
            None
        )

        if model_column and numeric_columns:
            metric_candidates = [
                col for col in numeric_columns
                if any(word in col.lower() for word in ["r2", "mae", "rmse", "mse", "score"])
            ]
            chart_column = next(
                (col for col in metric_candidates if "r2" in col.lower()),
                metric_candidates[0] if metric_candidates else numeric_columns[0]
            )
            chart_data = comparison_df[[model_column, chart_column]].dropna().set_index(model_column)
            st.subheader(f"📈 {chart_column} Comparison")
            st.bar_chart(chart_data)
    else:
        st.warning("results/model_comparison.csv was not found or contains no data.")

    st.markdown("---")
    
    if not comparison_df.empty:
        st.markdown("---")
        st.subheader("Model Performance Summary")

        required_metrics = [
            "Model", "MAE", "RMSE", "R2 Score"
        ]

        if all(col in comparison_df.columns for col in required_metrics):

            best_model = comparison_df.loc[
                comparison_df["R2 Score"].idxmax()
            ]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Best Model",
                best_model["Model"]
            )

            c2.metric(
                "Best R2 Score",
                f'{best_model["R2 Score"]:.4f}'
            )

            c3.metric(
                "Lowest MAE",
                f'{comparison_df["MAE"].min():.4f}'
            )

            st.subheader("All Model Performance")

            st.dataframe(
                comparison_df.sort_values(
                    by="R2 Score",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

    st.success(
        "Random Forest is the default prediction model."
    )



# ==========================================================
# MODEL PERFORMANCE
# ==========================================================
elif page == "📈 Model Performance":
    st.title("📈 Model Performance Analysis")
    st.caption("Evaluation metrics from results/model_comparison.csv.")
    st.markdown("---")

    if not comparison_df.empty:
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        numeric_cols = comparison_df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            selected_metric = st.selectbox("Choose a metric to compare", numeric_cols)
            model_col = next(
                (col for col in comparison_df.columns
                 if any(word in col.lower() for word in ["model", "algorithm", "name"])),
                None
            )
            if model_col:
                plot_df = comparison_df[[model_col, selected_metric]].dropna().set_index(model_col)
                st.bar_chart(plot_df)
    else:
        st.warning("Model comparison file not found. Check results/model_comparison.csv.")

    st.markdown("---")
    comparison_image = "images/model_comparison.png"
    if os.path.exists(comparison_image):
        st.subheader("Model Comparison Graph")
        st.image(comparison_image, use_container_width=True)

    st.info(
    "R² indicates explained variation; MAE and RMSE measure prediction error. "
    "Lower MAE/RMSE is better, while higher R² is better."
)


# ==========================================================
# VISUALIZATION GALLERY - LOAD ALL IMAGE FILES
# ==========================================================
elif page == "🖼 Visualizations":
    st.title("🖼 Data Visualization Gallery")
    st.caption("All available PNG, JPG and JPEG images inside the images folder.")
    st.markdown("---")

    image_paths = []
    for pattern in ("images/*.png", "images/*.jpg", "images/*.jpeg", "images/*.webp"):
        image_paths.extend(glob.glob(pattern))
    image_paths = sorted(set(image_paths))

    if image_paths:
        st.write(f"**{len(image_paths)} visualization image(s) found.**")
        columns_per_row = 2
        for start in range(0, len(image_paths), columns_per_row):
            cols = st.columns(columns_per_row)
            for offset, image_path in enumerate(image_paths[start:start + columns_per_row]):
                with cols[offset]:
                    image_title = os.path.splitext(os.path.basename(image_path))[0]
                    st.subheader(image_title.replace("_", " ").title())
                    st.image(image_path, use_container_width=True)
    else:
        st.warning("No visualization images found. Add your images to the images folder.")


# ==========================================================
# ABOUT PAGE
# ==========================================================
elif page == "ℹ About":
    st.title("ℹ About This Project")
    st.markdown("---")
    st.header("House Price Predictor")
    st.write(
        "A machine learning-based application that estimates house values "
        "using the California Housing Dataset."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("👨‍💻 Developer")
        st.write("**Sabbir Ahmed**")
        st.write("B.Sc. in Software Engineering")
    with col2:
        st.subheader("🛠 Technologies")
        st.write("Python, Streamlit, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn and Joblib")

    st.subheader("Machine Learning Algorithms")
    st.write("• Linear Regression\n\n• Decision Tree Regressor\n\n• Random Forest Regressor")
    st.subheader("Dataset")
    st.write("California Housing Dataset — 20,640 records, 8 input features and MedHouseVal target.")
    st.success("Thank you for using the House Price Predictor!")


# -------------------- Footer --------------------
st.markdown("---")
st.markdown(
    "<div class='footer'>© 2026 Sabbir Ahmed | House Price Predictor | "
    "Developed using Python & Streamlit</div>",
    unsafe_allow_html=True
)