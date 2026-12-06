"""Vehicle Price Estimator page for LankaAuto AI (Task 13)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.inference import predict_vehicle_price
from ui.components import (
    format_lakhs,
    format_lkr,
    get_coverage_metadata,
    render_coverage_summary,
    render_mandatory_disclaimers,
    render_page_header,
)

CUSTOM_MODEL_OPTION = "Custom / Unseen Model..."
CUSTOM_BRAND_OPTION = "Custom / Unseen Brand..."
CUSTOM_TOWN_OPTION = "Custom / Unseen Town..."


def render_price_estimator_page() -> None:
    """Render the interactive Vehicle Price Estimator backed by src.inference."""
    render_page_header(
        title="Vehicle Price Estimator",
        subtitle=(
            "Estimate historical Sri Lankan used vehicle listing prices in LKR and Lakhs "
            "using the verified CatBoostRegressor model (11 canonical features)."
        ),
        eyebrow="INFERENCE WORKSPACE",
    )

    coverage = get_coverage_metadata()
    if coverage is None:
        st.error(
            "Training coverage metadata (`models/training_coverage.json`) is not available. "
            "Generate it locally with `python -m src.coverage_metadata` before running predictions."
        )
        return

    brands = coverage.get("supported_brands", [])
    brand_to_models: dict[str, list[str]] = coverage.get("brand_to_models", {})
    fuel_types = coverage.get("valid_fuel_types", ["Petrol", "Hybrid", "Diesel", "Electric"])
    transmissions = coverage.get("valid_transmissions", ["Automatic", "Manual"])
    towns = coverage.get("supported_towns", [])
    num_ranges = coverage.get("numerical_training_ranges", {})
    yr_range = num_ranges.get("manufacture_year", {"min": 1956, "max": 2024})
    cc_range = num_ranges.get("engine_cc", {"min": 600.0, "max": 4800.0})

    with st.container(border=True):
        st.markdown("##### 1. Vehicle Identity")
        id_col1, id_col2 = st.columns(2)

        with id_col1:
            brand_options = brands + [CUSTOM_BRAND_OPTION]
            default_brand_idx = brand_options.index("TOYOTA") if "TOYOTA" in brand_options else 0
            selected_brand_opt = st.selectbox(
                "Brand",
                options=brand_options,
                index=default_brand_idx,
                key="estimator_brand_select",
                help="Select a vehicle manufacturer from the 46 training brands or choose Custom.",
            )
            if selected_brand_opt == CUSTOM_BRAND_OPTION:
                brand_val = st.text_input(
                    "Custom Brand Name",
                    value="",
                    placeholder="e.g., TESLA",
                    key="estimator_custom_brand",
                )
            else:
                brand_val = selected_brand_opt

        with id_col2:
            if selected_brand_opt == CUSTOM_BRAND_OPTION:
                model_val = st.text_input(
                    "Custom Model Name",
                    value="",
                    placeholder="e.g., MODEL 3",
                    key="estimator_custom_model_only",
                )
            else:
                models_for_brand = brand_to_models.get(selected_brand_opt, [])
                model_options = models_for_brand + [CUSTOM_MODEL_OPTION]
                default_model_idx = (
                    model_options.index("VITZ")
                    if (selected_brand_opt == "TOYOTA" and "VITZ" in model_options)
                    else 0
                )
                selected_model_opt = st.selectbox(
                    "Model",
                    options=model_options,
                    index=default_model_idx,
                    key=f"estimator_model_select_{selected_brand_opt}",
                    help="Dependent on selected brand. Choose 'Custom / Unseen Model...' to enter an unlisted model.",
                )
                if selected_model_opt == CUSTOM_MODEL_OPTION:
                    model_val = st.text_input(
                        "Custom / Unseen Model Name",
                        value="",
                        placeholder="e.g., YARIS CROSS HYBRID GR",
                        key="estimator_custom_model",
                    )
                else:
                    model_val = selected_model_opt

    with st.container(border=True):
        st.markdown("##### 2. Technical Specifications & Location")
        spec_col1, spec_col2, spec_col3 = st.columns(3)

        with spec_col1:
            manufacture_year = st.number_input(
                "Manufacture Year",
                min_value=1950,
                max_value=2025,
                value=2016,
                step=1,
                key="estimator_year",
                help=f"Integer year in [1950, 2025]. Observed training range: {yr_range['min']}–{yr_range['max']}.",
            )
            engine_cc = st.number_input(
                "Engine Capacity (cc)",
                min_value=50.0,
                max_value=8000.0,
                value=1000.0,
                step=50.0,
                format="%.1f",
                key="estimator_engine_cc",
                help=f"Positive engine displacement in (0, 8000]. Observed training range: {cc_range['min']:.0f}–{cc_range['max']:.0f} cc.",
            )

        with spec_col2:
            transmission = st.selectbox(
                "Transmission",
                options=transmissions,
                index=transmissions.index("Automatic") if "Automatic" in transmissions else 0,
                key="estimator_transmission",
            )
            fuel_type = st.selectbox(
                "Fuel Type",
                options=fuel_types,
                index=fuel_types.index("Petrol") if "Petrol" in fuel_types else 0,
                key="estimator_fuel_type",
            )

        with spec_col3:
            town_options = towns + [CUSTOM_TOWN_OPTION]
            default_town_idx = town_options.index("Colombo") if "Colombo" in town_options else 0
            selected_town_opt = st.selectbox(
                "Town",
                options=town_options,
                index=default_town_idx,
                key="estimator_town_select",
                help="Select from 106 training towns or choose Custom.",
            )
            if selected_town_opt == CUSTOM_TOWN_OPTION:
                town_val = st.text_input(
                    "Custom / Unseen Town Name",
                    value="",
                    placeholder="e.g., Kataragama",
                    key="estimator_custom_town",
                )
            else:
                town_val = selected_town_opt

    with st.container(border=True):
        st.markdown("##### 3. Equipment Features")
        eq1, eq2, eq3, eq4 = st.columns(4)
        air_condition = eq1.checkbox("Air Conditioning", value=True, key="estimator_ac")
        power_steering = eq2.checkbox("Power Steering", value=True, key="estimator_ps")
        power_mirror = eq3.checkbox("Power Mirror", value=True, key="estimator_pm")
        power_window = eq4.checkbox("Power Window", value=True, key="estimator_pw")

    act_col, _ = st.columns([1.4, 3.6])
    with act_col:
        submitted = st.button("Estimate Listing Price", type="primary", width="stretch")

    if submitted:
        payload: dict[str, Any] = {
            "brand": brand_val,
            "model": model_val,
            "transmission": transmission,
            "fuel_type": fuel_type,
            "town": town_val,
            "manufacture_year": int(manufacture_year),
            "engine_cc": float(engine_cc),
            "air_condition": int(air_condition),
            "power_steering": int(power_steering),
            "power_mirror": int(power_mirror),
            "power_window": int(power_window),
        }
        try:
            result = predict_vehicle_price(payload)
            st.session_state["last_prediction_result"] = result
            st.session_state["last_prediction_input"] = payload
            st.session_state.pop("last_prediction_error", None)
        except ValueError as exc:
            st.session_state["last_prediction_error"] = f"Input validation error: {exc}"
            st.session_state.pop("last_prediction_result", None)
        except FileNotFoundError as exc:
            st.session_state["last_prediction_error"] = f"Required model artifact missing: {exc}"
            st.session_state.pop("last_prediction_result", None)
        except Exception as exc:  # noqa: BLE001
            st.session_state["last_prediction_error"] = f"Prediction failed: {exc}"
            st.session_state.pop("last_prediction_result", None)

    if "last_prediction_error" in st.session_state:
        st.error(st.session_state["last_prediction_error"])
        return

    if "last_prediction_result" in st.session_state:
        res = st.session_state["last_prediction_result"]
        inp = st.session_state["last_prediction_input"]

        st.divider()
        st.subheader("Valuation Estimate")

        r1, r2, r3 = st.columns([2, 1, 1])
        r1.metric(
            "Estimated Historical Listing Price",
            format_lkr(res["predicted_price"]),
            format_lakhs(res["predicted_price"]),
            delta_color="off",
        )
        r2.metric("Model", res["model_name"], res["model_version"], delta_color="off")
        r3.metric(
            "Training Coverage",
            res["data_coverage_status"].capitalize(),
            f"{res['brand_model_training_count']:,} brand-model records",
            delta_color="off",
        )

        render_mandatory_disclaimers()
        render_coverage_summary(
            status=res["data_coverage_status"],
            brand_model_count=res["brand_model_training_count"],
            town_count=res["town_training_count"],
        )

        specific_warnings = [
            w
            for w in res.get("warnings", [])
            if not w.startswith("Historical asking price only:")
            and not w.startswith("Unverified price scale:")
        ]
        if specific_warnings:
            st.markdown("**Applicable Coverage & Range Warnings:**")
            for warn in specific_warnings:
                st.warning(warn)

        with st.container(border=True):
            st.markdown("##### Selected Vehicle Summary")
            s1, s2 = st.columns(2)
            s1.markdown(
                f"- **Brand & Model:** `{inp['brand']} {inp['model']}`\n"
                f"- **Manufacture Year:** `{inp['manufacture_year']}`\n"
                f"- **Engine Capacity:** `{inp['engine_cc']:.1f} cc`\n"
                f"- **Transmission / Fuel:** `{inp['transmission']}` / `{inp['fuel_type']}`"
            )
            equip_enabled = [
                label
                for key, label in [
                    ("air_condition", "A/C"),
                    ("power_steering", "Power Steering"),
                    ("power_mirror", "Power Mirror"),
                    ("power_window", "Power Window"),
                ]
                if inp[key] == 1
            ]
            yr_train_cnt = res.get("manufacture_year_training_count")
            bmy_train_cnt = res.get("brand_model_year_training_count")
            bm_yr_rng = res.get("brand_model_observed_year_range")
            yr_cnt_str = f"{yr_train_cnt:,}" if yr_train_cnt is not None else "N/A"
            bmy_cnt_str = f"{bmy_train_cnt:,}" if bmy_train_cnt is not None else "N/A"
            rng_str = f" ({bm_yr_rng['min']}–{bm_yr_rng['max']})" if bm_yr_rng else ""
            s2.markdown(
                f"- **Town:** `{inp['town']}`\n"
                f"- **Equipment:** {', '.join(equip_enabled) if equip_enabled else 'None selected'}\n"
                f"- **Brand-Model Training Count:** `{res['brand_model_training_count']:,}`{rng_str}\n"
                f"- **Manufacture Year / Model-Year Counts:** `{yr_cnt_str}` / `{bmy_cnt_str}`\n"
                f"- **Town Training Count:** `{res['town_training_count']:,}`"
            )
