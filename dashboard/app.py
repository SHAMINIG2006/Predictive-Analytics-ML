
# ============================================================
# PREDICTIVE ANALYTICS | PYTHON + MACHINE LEARNING
# Complete Streamlit Dashboard
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
VISUALIZATION_DIR = BASE_DIR / "visualizations"

MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"
TUNED_MODEL_PATH = MODEL_DIR / "random_forest_tuned_model.pkl"
LINEAR_MODEL_PATH = MODEL_DIR / "linear_regression_model.pkl"

RESULT_PATH = DATASET_DIR / "prediction_results.csv"
HISTORY_PATH = DATASET_DIR / "selected_sales_history.csv"

COMPARISON_PATH = DATASET_DIR / "model_comparison.csv"
OPTIMIZATION_PATH = DATASET_DIR / "optimization_results.csv"

IMPORTANCE_PATH = DATASET_DIR / "feature_importance.csv"
PERMUTATION_PATH = DATASET_DIR / "permutation_importance.csv"

FEATURES = [
    "day",
    "month",
    "year",
    "day_of_week",
    "lag_1",
    "lag_7",
    "rolling_mean_7"
]

# ============================================================
# 2. CUSTOM FUNCTIONS
# ============================================================

@st.cache_resource
def load_model(path):

    return joblib.load(path)


@st.cache_data
def load_csv(path):

    return pd.read_csv(path)


def show_metric(title, value):

    st.metric(title, value)


def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mean_squared_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2 Score": (
            r2_score(actual, predicted)
            if len(actual) >= 2
            else np.nan
        )
    }


def load_optional_csv(path):

    if path.exists():

        try:
            return load_csv(str(path))

        except Exception as error:
            st.warning(f"Could not load {path.name}: {error}")

    return None


# ============================================================
# 3. LOAD REQUIRED DATA
# ============================================================

st.title("📊 Predictive Analytics Dashboard")

st.markdown(
    """
    ### Python + Machine Learning

    Historical Sales Analysis, Model Evaluation
    and Future Sales Forecasting.
    """
)

st.divider()

required_files = {
    "Random Forest Model": MODEL_PATH,
    "Prediction Results": RESULT_PATH,
    "Historical Sales": HISTORY_PATH
}

missing_files = [
    name
    for name, path in required_files.items()
    if not path.exists()
]

if missing_files:

    st.error("The following required files are missing:")

    for name in missing_files:
        st.write(f"- {name}: {required_files[name]}")

    st.info(
        "Check your project folder structure and file names."
    )

    st.stop()


try:

    model = load_model(str(MODEL_PATH))

    results = load_csv(str(RESULT_PATH))

    history = load_csv(str(HISTORY_PATH))

except Exception as error:

    st.error(f"Error loading project files: {error}")

    st.stop()


# ============================================================
# 4. DATA VALIDATION
# ============================================================

result_columns = [
    "Date",
    "Actual Sales",
    "Predicted Sales"
]

history_columns = [
    "date",
    "sales"
]

if not all(column in results.columns for column in result_columns):

    st.error(
        "prediction_results.csv must contain: "
        "Date, Actual Sales, Predicted Sales"
    )

    st.write("Available columns:", list(results.columns))

    st.stop()


if not all(column in history.columns for column in history_columns):

    st.error(
        "selected_sales_history.csv must contain: "
        "date, sales"
    )

    st.write("Available columns:", list(history.columns))

    st.stop()


try:

    results["Date"] = pd.to_datetime(
        results["Date"],
        errors="coerce"
    )

    results["Actual Sales"] = pd.to_numeric(
        results["Actual Sales"],
        errors="coerce"
    )

    results["Predicted Sales"] = pd.to_numeric(
        results["Predicted Sales"],
        errors="coerce"
    )

    history["date"] = pd.to_datetime(
        history["date"],
        errors="coerce"
    )

    history["sales"] = pd.to_numeric(
        history["sales"],
        errors="coerce"
    )

    results = results.dropna(
        subset=result_columns
    ).sort_values("Date")

    history = history.dropna(
        subset=history_columns
    ).sort_values("date")

    # Ensure one daily observation per date
    history = (
        history.groupby("date", as_index=False)["sales"]
        .sum()
        .sort_values("date")
        .reset_index(drop=True)
    )

except Exception as error:

    st.error(f"Data preprocessing error: {error}")

    st.stop()


if results.empty or history.empty:

    st.error("No valid records found in the datasets.")

    st.stop()


# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.title("📌 Dashboard Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Sales Analysis",
        "Model Evaluation",
        "Future Forecasting",
        "Model Comparison",
        "Feature Importance",
        "Reports"
    ]
)

st.sidebar.divider()

st.sidebar.success(
    "Model: Random Forest Regressor"
)

st.sidebar.caption(
    f"Historical Records: {len(history):,}"
)

st.sidebar.caption(
    f"Prediction Records: {len(results):,}"
)


# ============================================================
# 6. DATE FILTER
# ============================================================

st.sidebar.subheader("Historical Date Filter")

min_date = results["Date"].min().date()
max_date = results["Date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

    start_date, end_date = date_range

    filtered_data = results[
        (results["Date"].dt.date >= start_date) &
        (results["Date"].dt.date <= end_date)
    ].copy()

else:

    filtered_data = results.copy()


if filtered_data.empty:

    st.warning(
        "No data available for the selected date range."
    )

    st.stop()


# ============================================================
# 7. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.header("📈 Project Overview")

    metrics = calculate_metrics(
        filtered_data["Actual Sales"],
        filtered_data["Predicted Sales"]
    )

    total_sales = filtered_data["Actual Sales"].sum()

    average_sales = filtered_data["Actual Sales"].mean()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric(
            "Total Sales",
            f"{total_sales:,.2f}"
        )

    with col2:
        show_metric(
            "Average Sales",
            f"{average_sales:,.2f}"
        )

    with col3:
        show_metric(
            "MAE",
            f"{metrics['MAE']:,.2f}"
        )

    with col4:
        show_metric(
            "R² Score",
            f"{metrics['R2 Score']:.4f}"
        )

    st.divider()

    st.subheader("Historical Sales Trend")

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        filtered_data["Date"],
        filtered_data["Actual Sales"],
        label="Actual Sales",
        linewidth=2
    )

    ax.set_title("Historical Sales Trend")

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Actual vs Predicted Sales")

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        filtered_data["Date"],
        filtered_data["Actual Sales"],
        label="Actual Sales"
    )

    ax.plot(
        filtered_data["Date"],
        filtered_data["Predicted Sales"],
        label="Predicted Sales",
        linestyle="--"
    )

    ax.set_title("Actual vs Predicted Sales")

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Recent Prediction Records")

    st.dataframe(
        filtered_data.tail(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 8. SALES ANALYSIS PAGE
# ============================================================

elif page == "Sales Analysis":

    st.header("📊 Historical Sales Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Actual Sales Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.hist(
            filtered_data["Actual Sales"],
            bins=30
        )

        ax.set_xlabel("Sales")
        ax.set_ylabel("Frequency")

        ax.set_title("Sales Distribution")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Sales by Month")

        monthly_data = (
            history.assign(
                month=history["date"].dt.month
            )
            .groupby("month")["sales"]
            .mean()
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            monthly_data.index,
            monthly_data.values
        )

        ax.set_xlabel("Month")
        ax.set_ylabel("Average Sales")

        ax.set_title("Average Monthly Sales")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("Historical Dataset")

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 9. MODEL EVALUATION PAGE
# ============================================================

elif page == "Model Evaluation":

    st.header("🤖 Model Performance Evaluation")

    metrics = calculate_metrics(
        filtered_data["Actual Sales"],
        filtered_data["Predicted Sales"]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{metrics['MAE']:.3f}")

    c2.metric("MSE", f"{metrics['MSE']:.3f}")

    c3.metric("RMSE", f"{metrics['RMSE']:.3f}")

    c4.metric(
        "R² Score",
        f"{metrics['R2 Score']:.4f}"
    )

    st.divider()

    st.subheader("Actual vs Predicted")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.scatter(
        filtered_data["Actual Sales"],
        filtered_data["Predicted Sales"],
        alpha=0.5
    )

    min_value = min(
        filtered_data["Actual Sales"].min(),
        filtered_data["Predicted Sales"].min()
    )

    max_value = max(
        filtered_data["Actual Sales"].max(),
        filtered_data["Predicted Sales"].max()
    )

    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")

    ax.set_title("Actual vs Predicted Scatter Plot")

    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Model Evaluation Interpretation")

    st.write(
        f"Mean Absolute Error: {metrics['MAE']:.3f}"
    )

    st.write(
        f"Root Mean Squared Error: {metrics['RMSE']:.3f}"
    )

    st.write(
        f"R² Score: {metrics['R2 Score']:.4f}"
    )

    st.caption(
        "These metrics describe performance on the selected "
        "historical test records."
    )


# ============================================================
# 10. FUTURE FORECASTING PAGE
# ============================================================

elif page == "Future Forecasting":

    st.header("🔮 Future Sales Forecasting")

    st.write(
        "Generate recursive future sales predictions "
        "using historical sales patterns."
    )

    forecast_days = st.slider(
        "Select Forecast Period",
        min_value=7,
        max_value=30,
        value=30
    )

    st.info(
        f"Latest historical date: "
        f"{history['date'].max().date()}"
    )

    forecast_model_path = (
        TUNED_MODEL_PATH
        if TUNED_MODEL_PATH.exists()
        else MODEL_PATH
    )

    if forecast_model_path == TUNED_MODEL_PATH:

        st.success("Using optimized Random Forest model.")

    else:

        st.info("Using original Random Forest model.")

    if st.button(
        "🚀 Generate Future Forecast",
        type="primary",
        use_container_width=True
    ):

        try:

            forecast_model = load_model(
                str(forecast_model_path)
            )

            if len(history) < 7:

                st.error(
                    "At least 7 historical sales records are required."
                )

            else:

                recent_sales = (
                    history["sales"].astype(float).tolist()
                )

                last_date = history["date"].max()

                forecast_results = []

                for i in range(forecast_days):

                    next_date = (
                        last_date +
                        pd.Timedelta(days=i + 1)
                    )

                    input_features = pd.DataFrame(
                        [[
                            next_date.day,
                            next_date.month,
                            next_date.year,
                            next_date.dayofweek,
                            recent_sales[-1],
                            recent_sales[-7],
                            np.mean(recent_sales[-7:])
                        ]],
                        columns=FEATURES
                    )

                    prediction = float(
                        forecast_model.predict(input_features)[0]
                    )

                    prediction = max(0, prediction)

                    forecast_results.append({

                        "Date": next_date,

                        "Predicted Sales": prediction

                    })

                    recent_sales.append(prediction)

                forecast_df = pd.DataFrame(
                    forecast_results
                )

                st.session_state["forecast_df"] = forecast_df

                st.session_state["forecast_days"] = forecast_days

        except Exception as error:

            st.error(
                f"Forecast generation failed: {error}"
            )

    if "forecast_df" in st.session_state:

        forecast_df = st.session_state["forecast_df"]

        st.divider()

        st.success(
            f"{len(forecast_df)} days of forecast generated!"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Forecast Days",
            len(forecast_df)
        )

        c2.metric(
            "Expected Total Sales",
            f"{forecast_df['Predicted Sales'].sum():,.2f}"
        )

        c3.metric(
            "Average Predicted Sales",
            f"{forecast_df['Predicted Sales'].mean():,.2f}"
        )

        st.subheader("Historical and Future Sales")

        fig, ax = plt.subplots(figsize=(13, 5))

        ax.plot(
            history["date"].tail(60),
            history["sales"].tail(60),
            label="Historical Sales"
        )

        ax.plot(
            forecast_df["Date"],
            forecast_df["Predicted Sales"],
            label="Future Predicted Sales",
            linestyle="--",
            marker="o"
        )

        ax.axvline(
            history["date"].max(),
            linestyle=":",
            label="Forecast Start"
        )

        ax.set_title("Future Sales Forecast")

        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")

        ax.legend()
        ax.grid(alpha=0.3)

        plt.xticks(rotation=45)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Forecast Details")

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Future Forecast",
            data=forecast_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="future_sales_forecast.csv",
            mime="text/csv"
        )

        st.caption(
            "Forecasts are model estimates, not actual sales. "
            "Recursive prediction errors may accumulate."
        )


# ============================================================
# 11. MODEL COMPARISON PAGE
# ============================================================

elif page == "Model Comparison":

    st.header("⚖️ Machine Learning Model Comparison")

    comparison = load_optional_csv(COMPARISON_PATH)

    optimization = load_optional_csv(OPTIMIZATION_PATH)

    if comparison is not None:

        st.subheader(
            "Linear Regression vs Random Forest"
        )

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        required_metrics = [
            "Model",
            "MAE",
            "RMSE",
            "R2 Score"
        ]

        if all(
            column in comparison.columns
            for column in required_metrics
        ):

            fig, axes = plt.subplots(
                1, 3, figsize=(15, 5)
            )

            for ax, metric in zip(
                axes,
                ["MAE", "RMSE", "R2 Score"]
            ):

                ax.bar(
                    comparison["Model"],
                    comparison[metric]
                )

                ax.set_title(metric + " Comparison")

                ax.tick_params(
                    axis="x",
                    rotation=15
                )

                ax.grid(axis="y", alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            best_model = comparison.loc[
                comparison["MAE"].idxmin()
            ]

            st.success(
                "Best model based on MAE: "
                f"{best_model['Model']}"
            )

    else:

        st.warning(
            "model_comparison.csv is not available."
        )

    st.divider()

    st.subheader(
        "Original vs Optimized Random Forest"
    )

    if optimization is not None:

        st.dataframe(
            optimization.round(4),
            use_container_width=True,
            hide_index=True
        )

        required_metrics = [
            "Model",
            "MAE",
            "RMSE",
            "R2 Score"
        ]

        if all(
            column in optimization.columns
            for column in required_metrics
        ):

            fig, axes = plt.subplots(
                1, 3, figsize=(15, 5)
            )

            for ax, metric in zip(
                axes,
                ["MAE", "RMSE", "R2 Score"]
            ):

                ax.bar(
                    optimization["Model"],
                    optimization[metric]
                )

                ax.set_title(metric + " Comparison")

                ax.tick_params(
                    axis="x",
                    rotation=15
                )

                ax.grid(axis="y", alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            best_optimized = optimization.loc[
                optimization["MAE"].idxmin()
            ]

            st.success(
                "Best model based on MAE: "
                f"{best_optimized['Model']}"
            )

    else:

        st.warning(
            "optimization_results.csv is not available."
        )


# ============================================================
# 12. FEATURE IMPORTANCE PAGE
# ============================================================

elif page == "Feature Importance":

    st.header("🎯 Feature Importance Analysis")

    importance = load_optional_csv(
        IMPORTANCE_PATH
    )

    permutation = load_optional_csv(
        PERMUTATION_PATH
    )

    if importance is not None:

        st.subheader(
            "Random Forest Feature Importance"
        )

        if all(
            col in importance.columns
            for col in ["Feature", "Importance"]
        ):

            importance = importance.sort_values(
                "Importance",
                ascending=False
            )

            st.dataframe(
                importance.round(4),
                use_container_width=True,
                hide_index=True
            )

            fig, ax = plt.subplots(
                figsize=(11, 6)
            )

            ax.barh(
                importance["Feature"],
                importance["Importance"]
            )

            ax.set_title(
                "Random Forest Feature Importance"
            )

            ax.set_xlabel("Importance Score")

            ax.invert_yaxis()

            ax.grid(axis="x", alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Top 5 Important Features")

            st.dataframe(
                importance.head(5),
                use_container_width=True,
                hide_index=True
            )

    else:

        st.warning(
            "feature_importance.csv is not available."
        )

    st.divider()

    st.subheader(
        "Permutation Importance Analysis"
    )

    if permutation is not None:

        required = [
            "Feature",
            "Importance",
            "Std"
        ]

        if all(
            col in permutation.columns
            for col in required
        ):

            permutation = permutation.sort_values(
                "Importance",
                ascending=False
            )

            st.dataframe(
                permutation.round(4),
                use_container_width=True,
                hide_index=True
            )

            fig, ax = plt.subplots(
                figsize=(11, 6)
            )

            ax.barh(
                permutation["Feature"],
                permutation["Importance"],
                xerr=permutation["Std"]
            )

            ax.set_title(
                "Permutation Feature Importance"
            )

            ax.set_xlabel(
                "Decrease in Model Performance"
            )

            ax.invert_yaxis()

            ax.grid(axis="x", alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

    else:

        st.warning(
            "permutation_importance.csv is not available."
        )

    st.caption(
        "Feature importance measures predictive contribution, "
        "not causation."
    )


# ============================================================
# 13. REPORTS PAGE
# ============================================================

elif page == "Reports":

    st.header("📥 Download Project Reports")

    report_files = {

        "Historical Predictions":
            RESULT_PATH,

        "Historical Sales":
            HISTORY_PATH,

        "Model Comparison":
            COMPARISON_PATH,

        "Optimization Results":
            OPTIMIZATION_PATH,

        "Feature Importance":
            IMPORTANCE_PATH,

        "Permutation Importance":
            PERMUTATION_PATH

    }

    for title, path in report_files.items():

        if path.exists():

            with open(path, "rb") as file:

                file_data = file.read()

            st.download_button(
                label=f"⬇️ Download {title}",
                data=file_data,
                file_name=path.name,
                mime="text/csv",
                key=f"report_{path.name}"
            )

        else:

            st.caption(
                f"{title}: File not generated yet."
            )


# ============================================================
# 14. PROJECT INFORMATION
# ============================================================

st.divider()

with st.expander("ℹ️ About This Project"):

    st.markdown(
        """
        **Predictive Analytics | Python + Machine Learning**

        This project analyzes historical retail sales data
        and applies machine learning techniques to predict
        future sales.

        **Technologies Used**

        - Python
        - Pandas
        - NumPy
        - Matplotlib
        - Scikit-learn
        - Random Forest Regression
        - Linear Regression
        - Streamlit

        **Project Modules**

        - Data preprocessing
        - Exploratory data analysis
        - Feature engineering
        - Machine learning model training
        - Model comparison
        - Hyperparameter optimization
        - Feature importance analysis
        - Future sales forecasting
        """
    )

st.caption(
    "Predictive Analytics Dashboard | Python + Machine Learning"
)
