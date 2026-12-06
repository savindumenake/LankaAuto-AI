"""Streamlit AppTest integration tests for LankaAuto AI (Tasks 12–15)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.model_loader import _load_verified_catboost_cached, clear_model_cache
from ui.components import format_lakhs, format_lkr

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_lkr_and_lakhs_formatting_helpers() -> None:
    assert format_lkr(142.61) == "LKR 14,261,000"
    assert format_lakhs(142.61) == "142.61 Lakhs"
    assert format_lkr(6.1654) == "LKR 616,540"
    assert format_lakhs(6.1654) == "6.17 Lakhs"


def test_overview_page_and_cta_navigation() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert at.title[0].value == "LankaAuto AI"

    metric_values = [m.value for m in at.metric]
    assert "9,788" in metric_values
    assert "9,273" in metric_values
    assert "7,846" in metric_values
    assert "0.9262" in metric_values

    # Click primary CTA button -> navigates to Price Estimator
    at.button[0].click().run()
    assert not at.exception
    assert at.title[0].value == "Vehicle Price Estimator"


def test_all_four_pages_load_via_sidebar_navigation() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    expected_titles = {
        "Overview": "LankaAuto AI",
        "Price Estimator": "Vehicle Price Estimator",
        "Model Performance": "Model Performance Dashboard",
        "Dataset & Methodology": "Dataset & Methodology",
    }
    for page_name, expected_title in expected_titles.items():
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
        assert at.title[0].value == expected_title

    # Verify Model Performance page displays verified test metrics (LKR for MAE/RMSE; R² unconverted)
    at.sidebar.radio[0].set_value("Model Performance").run()
    perf_metric_values = [m.value for m in at.metric]
    assert "LKR 616,540" in perf_metric_values
    assert "LKR 1,268,810" in perf_metric_values
    assert "0.9262" in perf_metric_values
    assert "13.88%" in perf_metric_values


def test_price_estimator_dependent_brand_model_real_prediction_and_cache() -> None:
    clear_model_cache()
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.radio[0].set_value("Price Estimator").run()
    assert not at.exception

    # Default TOYOTA -> VITZ prediction
    at.button[0].click().run()
    assert not at.exception
    assert not at.error

    metric_vals = [m.value for m in at.metric]
    metric_deltas = [m.delta for m in at.metric]
    assert "LKR 7,869,160" in metric_vals
    assert "78.69 Lakhs" in metric_deltas

    # Mandatory historical & LKR lakhs working-assumption disclaimers visible
    info_text = " ".join(i.value for i in at.info)
    assert "3 December 2024 to 5 February 2025" in info_text
    assert "Currency conversion assumes the source dataset expresses prices in LKR lakhs." in info_text

    # Switch brand to SUZUKI -> dependent model options update cleanly
    at.selectbox(key="estimator_brand_select").set_value("SUZUKI").run()
    assert not at.exception
    suzuki_models = at.selectbox(key="estimator_model_select_SUZUKI").options
    assert "ALTO" in suzuki_models

    # Second prediction reuses cached model (cache hits >= 1)
    at.button[0].click().run()
    assert not at.exception
    cache_info = _load_verified_catboost_cached.cache_info()
    assert cache_info.hits >= 1


def test_price_estimator_unseen_model_warning_and_invalid_input_handling() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.radio[0].set_value("Price Estimator").run()

    # Select Custom / Unseen Model and leave empty -> validation error, no fake prediction
    at.selectbox(key="estimator_model_select_TOYOTA").set_value("Custom / Unseen Model...").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Input validation error" in at.error[0].value
    assert len(at.metric) == 0

    # Enter valid unseen model name -> real prediction + Unseen coverage warning
    at.text_input(key="estimator_custom_model").set_value("YARIS CROSS HYBRID GR").run()
    at.button[0].click().run()
    assert not at.exception
    assert any(m.value.startswith("LKR ") for m in at.metric)
    assert any("Lakhs" in m.delta for m in at.metric)
    assert any("Unseen" in e.value for e in at.error) or any("Unseen" in w.value for w in at.warning)


def test_missing_model_artifact_handled_without_fake_prediction(monkeypatch) -> None:
    import src.inference as inf_mod
    import ui.price_estimator as pe_mod

    orig_predict = inf_mod.predict_vehicle_price

    def _predict_with_missing_model(payload):
        return orig_predict(payload, model_path=Path("models/does_not_exist_test.cbm"))

    monkeypatch.setattr(pe_mod, "predict_vehicle_price", _predict_with_missing_model)
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.radio[0].set_value("Price Estimator").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "missing" in at.error[0].value.lower() or "not found" in at.error[0].value.lower()
    assert len(at.metric) == 0


def test_price_estimator_sparse_year_and_brand_model_year_warnings() -> None:
    """Verify UI renders manufacture-year and brand-model-year reliability warnings."""
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.radio[0].set_value("Price Estimator").run()

    at.number_input(key="estimator_year").set_value(2022).run()
    at.button[0].click().run()
    assert not at.exception
    assert any(m.value.startswith("LKR ") for m in at.metric)

    warn_text = " ".join(w.value for w in at.warning)
    assert "2020–2024" in warn_text
    assert "40 final training listings (47 in the full 9,273-row cleaned dataset)" in warn_text
    assert "outside the observed training year range" in warn_text
