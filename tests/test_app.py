from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_streamlit_cloud_entrypoint_initial_render() -> None:
    """Verifies the canonical streamlit_app.py entrypoint renders without exceptions."""
    at = AppTest.from_file(str(ROOT_DIR / "streamlit_app.py"), default_timeout=15).run()
    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[3].value in {"PASS", "FAIL"}


def test_sample_selection_and_strategy_switching() -> None:
    """Verifies sample preset callback and segmentation strategy switching in sidebar."""
    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=15).run()
    assert not at.exception

    # Click the clean reference surface button -> should result in PASS with 0 anomalies
    at.button(key="sample_btn_clean_reference").click().run()
    assert not at.exception
    assert at.metric[2].value == "0"
    assert at.metric[3].value == "PASS"

    # Switch segmentation strategy to Mahalanobis patch (unsupervised ML)
    at.selectbox(key="cfg_strategy").select("Mahalanobis patch (unsupervised ML)").run()
    assert not at.exception

    # Select dual polarity sample and verify preset sync
    at.button(key="sample_btn_dual_polarity_milled").click().run()
    assert not at.exception
    assert str(at.session_state["cfg_polarity"]).startswith("Both")


def test_dynamic_tabs_batch_and_benchmark() -> None:
    """Verifies lazy dynamic tab switching to Batch Lot Inspection and Strategy Benchmark."""
    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=15).run()
    assert not at.exception

    # Switch to Batch Lot Inspection tab via session_state key
    at.session_state["main_workflow_tab"] = ":material/inventory_2: Batch lot inspection"
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # Switch to Strategy Benchmark tab via session_state key
    at.session_state["main_workflow_tab"] = ":material/analytics: Strategy benchmark"
    at.run()
    assert not at.exception
    assert len(at.dataframe) == 1
    bench_df = at.dataframe[0].value
    assert len(bench_df) == 6
