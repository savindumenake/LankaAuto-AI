"""LankaAuto AI — Initial Streamlit Application Placeholder.

This minimal application confirms that the Streamlit runtime and project
environment are configured correctly for Task 01. No dataset is loaded and
no machine learning model is trained or served at this stage.
"""

import streamlit as st


def main() -> None:
    """Render the initial LankaAuto AI development status page."""
    st.set_page_config(
        page_title="LankaAuto AI",
        layout="centered",
    )

    st.title("LankaAuto AI")
    st.subheader("Sri Lankan Used Vehicle Price Prediction System")

    st.info(
        "Project Status: Initial Setup (Task 01 Complete — Environment Ready). "
        "No dataset is currently loaded, no machine learning model has been "
        "trained, and price predictions are not yet available."
    )

    st.markdown(
        """
        ### Project Overview
        - **Course Context:** CM3720 Machine Learning Individual Continuous Assessment
        - **Problem Type:** Supervised Regression (used vehicle listing price prediction)
        - **Planned Baseline Model:** Linear Regression (`scikit-learn`)
        - **Planned Advanced Model:** CatBoost Regressor (`catboost`)
        - **Target Deployment:** Streamlit Community Cloud

        ### Current Limitations
        - Dataset acquisition, validation, and redistribution license verification are pending.
        - Data preprocessing, exploratory data analysis, model training, and evaluation
          will be implemented in subsequent tasks.
        """
    )


if __name__ == "__main__":
    main()
