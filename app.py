from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Literal

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.anomaly import MahalanobisPatchStrategy, OnnxAnomalyStrategy
from src.evaluate import benchmark_suite, evaluate_segmentation, summaries_to_records
from src.samples import SampleSurface, get_benchmark_pairs, load_sample_gallery
from src.vision import (
    AdaptiveThreshold,
    CannyEdgeStrategy,
    ColorImage,
    DefectDetectionPipeline,
    DefectPolarity,
    DifferenceOfGaussiansStrategy,
    GrayImage,
    HistogramArray,
    InspectionResult,
    ManualThreshold,
    OtsuThreshold,
    QualityGate,
    SegmentationStrategy,
    regions_to_records,
)


@st.cache_data(show_spinner=False, max_entries=32)
def decode_uploaded_image(raw_bytes: bytes) -> ColorImage:
    """Decodes raw image bytes into a validated BGR uint8 array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buffer.size == 0:
        raise ValueError("Uploaded file is empty.")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        raise ValueError("Uploaded file could not be decoded as a valid image.")
    return np.asarray(decoded, dtype=np.uint8)


@st.cache_data(show_spinner=False, max_entries=32)
def decode_uploaded_mask(raw_bytes: bytes) -> GrayImage:
    """Decodes raw ground-truth mask bytes into a validated 2D grayscale uint8 array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buffer.size == 0:
        raise ValueError("Uploaded mask file is empty.")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if decoded is None or decoded.size == 0:
        raise ValueError("Uploaded mask file could not be decoded.")
    return np.asarray(decoded, dtype=np.uint8)


@st.cache_resource(show_spinner=False, max_entries=8)
def load_cached_onnx_strategy(
    raw_bytes: bytes,
    score_threshold: float,
    output_mode: Literal["anomaly_map", "reconstruction"],
) -> OnnxAnomalyStrategy:
    """Caches compiled ONNX Runtime sessions across Streamlit reruns."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        return OnnxAnomalyStrategy(
            model_path=tmp_path,
            score_threshold=score_threshold,
            output_mode=output_mode,
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


POLARITY_LABELS: dict[DefectPolarity, str] = {
    DefectPolarity.BRIGHT_ON_DARK: "Bright on dark (scratches)",
    DefectPolarity.DARK_ON_LIGHT: "Dark on light (pits / cracks)",
    DefectPolarity.BOTH: "Both (dual polarity)",
}


def _select_sample(idx: int, polarity: DefectPolarity, use_tophat: bool) -> None:
    """Callback updating active sample index and syncing recommended sidebar presets."""
    st.session_state["selected_sample_idx"] = idx
    st.session_state["cfg_polarity"] = POLARITY_LABELS[polarity]
    st.session_state["cfg_tophat"] = use_tophat


@st.cache_data(show_spinner=False, max_entries=2)
def cached_sample_gallery() -> list[SampleSurface]:
    """Caches the sample gallery across Streamlit reruns."""
    return load_sample_gallery()


@st.cache_data(show_spinner=False, max_entries=6)
def cached_benchmark_pairs(polarity_value: str) -> list[tuple[ColorImage, GrayImage]]:
    """Caches synthetic ground-truth benchmark pairs per polarity."""
    return get_benchmark_pairs(polarity=DefectPolarity(polarity_value))


def build_histogram_chart(
    histogram: HistogramArray,
    applied_threshold: float | None,
) -> alt.Chart | alt.LayerChart | alt.FacetChart:
    """Builds an interactive Altair intensity histogram with optional threshold rule."""
    df = pd.DataFrame(
        {
            "Intensity": np.arange(256, dtype=np.int32),
            "Pixels": histogram.astype(np.float64),
        }
    )
    area: alt.Chart = (
        alt.Chart(df)
        .mark_area(opacity=0.65, color="#3b82f6", line={"color": "#1d4ed8"})
        .encode(
            x=alt.X(
                "Intensity:Q",
                scale=alt.Scale(domain=[0, 255]),
                title="Pixel intensity (0–255)",
            ),
            y=alt.Y("Pixels:Q", title="Pixel count"),
            tooltip=["Intensity:Q", alt.Tooltip("Pixels:Q", format=",.0f")],
        )
        .properties(height=240)
    )
    if applied_threshold is None or not (0.0 <= applied_threshold <= 255.0):
        return area

    rule_df = pd.DataFrame({"Threshold": [applied_threshold]})
    rule = (
        alt.Chart(rule_df)
        .mark_rule(color="#ef4444", strokeDash=[6, 4], size=2)
        .encode(
            x="Threshold:Q",
            tooltip=[alt.Tooltip("Threshold:Q", title="Applied threshold", format=".1f")],
        )
    )
    return alt.layer(area, rule)


def render_single_inspection(
    image: ColorImage,
    pipeline: DefectDetectionPipeline,
    strategy: SegmentationStrategy,
    gate: QualityGate,
    ground_truth_mask: GrayImage | None = None,
) -> None:
    """Executes pipeline on one image and renders KPIs, stage visuals, regions, and exports."""
    results: InspectionResult = pipeline.process(image, strategy)
    verdict = gate.evaluate(results)

    st.subheader("Analysis metrics", icon=":material/analytics:")
    m1, m2, m3, m4 = st.columns(4)

    area_subtitle = (
        f"{results.total_defect_area_mm2:.3f} mm² total"
        if results.total_defect_area_mm2 is not None
        else None
    )
    with m1.container(border=True):
        st.metric(
            "Defect area (%)",
            f"{results.defect_percentage:.2f}%",
            delta=area_subtitle,
            delta_color="off",
        )

    thresh_display = (
        f"{results.applied_threshold:.1f}"
        if results.applied_threshold is not None
        else "Local (adaptive)"
    )
    with m2.container(border=True):
        st.metric("Applied threshold", thresh_display)

    with m3.container(border=True):
        st.metric("Anomalies detected", results.contours_found)

    margin = results.defect_percentage - gate.max_defect_percentage
    status = "PASS" if verdict.passed else "FAIL"
    delta_color: Literal["off", "inverse"] = (
        "off" if (margin == 0.0 and verdict.passed) else "inverse"
    )
    delta_text = (
        f"{margin:+.2f}% vs. area limit" if verdict.passed or margin > 0.0 else verdict.reasons[0]
    )
    with m4.container(border=True):
        st.metric("Quality status", status, delta=delta_text, delta_color=delta_color)

    if not verdict.passed:
        st.warning("QC gate triggered: " + " | ".join(verdict.reasons), icon=":material/warning:")

    if ground_truth_mask is not None and ground_truth_mask.shape == results.threshold_mask.shape:
        seg_metrics = evaluate_segmentation(results.threshold_mask, ground_truth_mask)
        st.caption(
            f"**Ground-truth evaluation:** IoU = `{seg_metrics.iou:.3f}` · "
            f"Dice (F1) = `{seg_metrics.dice:.3f}` · "
            f"Precision = `{seg_metrics.precision:.3f}` · "
            f"Recall = `{seg_metrics.recall:.3f}`"
        )

    # Vision Pipeline Stages
    st.subheader("Vision pipeline stages", icon=":material/visibility:")
    show_heatmap = results.anomaly_heatmap is not None
    cols = st.columns(4 if show_heatmap else 3)

    with cols[0]:
        st.image(
            image,
            channels="BGR",
            caption="1. Original surface",
            alt="Original metallic surface input image",
            width="stretch",
        )
    with cols[1]:
        st.image(
            results.threshold_mask,
            caption="2. Filtered binary mask",
            alt="Filtered binary defect segmentation mask",
            width="stretch",
        )
    if show_heatmap and results.anomaly_heatmap is not None:
        with cols[2]:
            st.image(
                results.anomaly_heatmap,
                channels="BGR",
                caption="3. Anomaly score heatmap",
                alt="Inferno color-mapped pixel anomaly score heatmap",
                width="stretch",
            )
        final_col = cols[3]
        final_caption = "4. Classified anomalies"
    else:
        final_col = cols[2]
        final_caption = "3. Classified anomalies"

    with final_col:
        st.image(
            results.result_image,
            channels="BGR",
            caption=final_caption,
            alt="Surface image overlaid with color-coded classified defect contours",
            width="stretch",
        )

    st.caption(
        "Overlay legend: :orange-badge[Scratch] · "
        ":blue-badge[Pit / Dent] · :violet-badge[Irregular]"
    )

    # Per-Defect Geometric Table & Export
    with st.expander(
        f"Detected anomaly regions ({len(results.regions)})",
        icon=":material/layers:",
        expanded=True,
    ):
        if results.regions:
            records = regions_to_records(results.regions)
            df_regions = pd.DataFrame(records)
            if pipeline.mm_per_pixel is None and "area_mm2" in df_regions.columns:
                df_regions = df_regions.drop(columns=["area_mm2"])

            st.dataframe(
                df_regions,
                column_config={
                    "id": st.column_config.NumberColumn("ID", format="%d"),
                    "class": st.column_config.TextColumn("Defect class"),
                    "area_px": st.column_config.NumberColumn("Area (px)", format="%d"),
                    "area_mm2": st.column_config.NumberColumn("Area (mm²)", format="%.4f"),
                    "aspect_ratio": st.column_config.NumberColumn("Aspect ratio", format="%.2f"),
                    "circularity": st.column_config.NumberColumn("Circularity", format="%.3f"),
                    "solidity": st.column_config.NumberColumn("Solidity", format="%.3f"),
                    "mean_intensity": st.column_config.NumberColumn(
                        "Mean intensity", format="%.1f"
                    ),
                },
                width="stretch",
                hide_index=True,
                alt="Detected surface anomaly regions with geometric descriptors",
            )

            report_payload = {
                "passed": verdict.passed,
                "reasons": list(verdict.reasons),
                "defect_percentage": round(results.defect_percentage, 4),
                "anomalies_detected": results.contours_found,
                "regions": records,
            }
            with st.container(horizontal=True):
                st.download_button(
                    "Download defect report (CSV)",
                    icon=":material/download:",
                    data=df_regions.to_csv(index=False).encode("utf-8"),
                    file_name="defect_regions_report.csv",
                    mime="text/csv",
                )
                st.download_button(
                    "Download full QC report (JSON)",
                    icon=":material/download:",
                    data=json.dumps(report_payload, indent=2).encode("utf-8"),
                    file_name="qc_inspection_report.json",
                    mime="application/json",
                )
        else:
            st.success(
                "No anomalies above minimum area threshold detected.",
                icon=":material/check_circle:",
            )

    # Lazy Interactive Altair Histogram (computed only when opened)
    hist_expander = st.expander(
        "Pixel intensity distribution",
        icon=":material/bar_chart:",
        expanded=False,
        on_change="rerun",
    )
    if hist_expander.open:
        with hist_expander:
            chart = build_histogram_chart(results.histogram, results.applied_threshold)
            st.altair_chart(
                chart,
                width="stretch",
                alt="Grayscale pixel intensity distribution with applied segmentation threshold",
            )


def render_batch_inspection(
    named_images: list[tuple[str, ColorImage]],
    pipeline: DefectDetectionPipeline,
    strategy: SegmentationStrategy,
    gate: QualityGate,
) -> None:
    """Runs batch quality inspection across multiple images and summarizes lot yield."""
    batch_rows: list[dict[str, str | int | float]] = []
    class_totals: dict[str, int] = {"Scratch": 0, "Pit / Dent": 0, "Irregular": 0}

    for filename, img in named_images:
        res = pipeline.process(img, strategy)
        verdict = gate.evaluate(res)
        for reg in res.regions:
            class_totals[reg.defect_type.value] = class_totals.get(reg.defect_type.value, 0) + 1

        row: dict[str, str | int | float] = {
            "Part / File": filename,
            "Status": "PASS" if verdict.passed else "FAIL",
            "Defect Area (%)": round(res.defect_percentage, 3),
            "Anomalies": res.contours_found,
            "Scratches": sum(1 for r in res.regions if r.defect_type.value == "Scratch"),
            "Pits / Dents": sum(1 for r in res.regions if r.defect_type.value == "Pit / Dent"),
            "Irregular": sum(1 for r in res.regions if r.defect_type.value == "Irregular"),
            "QC Notes": "OK" if verdict.passed else "; ".join(verdict.reasons),
        }
        if res.total_defect_area_mm2 is not None:
            row["Defect Area (mm²)"] = round(res.total_defect_area_mm2, 4)
        batch_rows.append(row)

    total_parts = len(batch_rows)
    passed_parts = sum(1 for r in batch_rows if r["Status"] == "PASS")
    yield_pct = (float(passed_parts) / float(total_parts)) * 100.0 if total_parts > 0 else 0.0
    mean_area = (
        sum(float(r["Defect Area (%)"]) for r in batch_rows) / float(total_parts)
        if total_parts > 0
        else 0.0
    )

    st.subheader("Batch lot summary", icon=":material/inventory_2:")
    b1, b2, b3, b4 = st.columns(4)
    with b1.container(border=True):
        st.metric("Parts inspected", total_parts)
    with b2.container(border=True):
        st.metric("First-pass yield", f"{yield_pct:.1f}%")
    with b3.container(border=True):
        st.metric("Failed parts", total_parts - passed_parts)
    with b4.container(border=True):
        st.metric("Mean defect area", f"{mean_area:.2f}%")

    df_batch = pd.DataFrame(batch_rows)
    st.dataframe(
        df_batch,
        column_config={
            "Defect Area (%)": st.column_config.NumberColumn(format="%.3f%%"),
        },
        width="stretch",
        hide_index=True,
        alt="Batch inspection results per part with quality gate status and defect counts",
    )

    c_dl, c_dist = st.columns([1, 2])
    with c_dl:
        st.download_button(
            "Export batch lot summary (CSV)",
            icon=":material/download:",
            data=df_batch.to_csv(index=False).encode("utf-8"),
            file_name="batch_inspection_summary.csv",
            mime="text/csv",
        )
    with c_dist:
        if sum(class_totals.values()) > 0:
            dist_df = pd.DataFrame(
                [{"Defect Class": k, "Count": v} for k, v in class_totals.items()]
            )
            bar = (
                alt.Chart(dist_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Defect Class:N", sort=None, title="Defect class"),
                    y=alt.Y("Count:Q", title="Total anomalies across batch"),
                    color=alt.Color("Defect Class:N", legend=None),
                    tooltip=["Defect Class:N", "Count:Q"],
                )
                .properties(height=180)
            )
            st.altair_chart(
                bar,
                width="stretch",
                alt="Distribution of detected defect classes across the inspected batch",
            )


def render_benchmark_tab(pipeline: DefectDetectionPipeline) -> None:
    """Renders quantitative IoU / Dice evaluation across classical & unsupervised strategies."""
    st.subheader("Quantitative strategy benchmark (IoU & Dice)", icon=":material/analytics:")
    st.caption(
        "Compare all built-in classical and unsupervised anomaly detection strategies against "
        "pixel-accurate ground-truth masks using your current preprocessing settings."
    )

    bench_options = [
        "Built-in synthetic ground-truth suite",
        "Custom image + ground-truth mask upload",
    ]
    bench_source = (
        st.segmented_control(
            "Benchmark dataset",
            bench_options,
            default=bench_options[0],
            selection_mode="single",
            required=True,
            key="bench_dataset_mode",
        )
        or bench_options[0]
    )

    pairs: list[tuple[ColorImage, GrayImage]] = []
    if bench_source.startswith("Built-in"):
        pairs = cached_benchmark_pairs(pipeline.polarity.value)
    else:
        u1, u2 = st.columns(2)
        img_files = u1.file_uploader(
            "Upload test images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="bench_imgs",
        )
        mask_files = u2.file_uploader(
            "Upload matching ground-truth masks (same filenames)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="bench_masks",
        )
        if img_files and mask_files:
            masks_by_stem = {
                Path(mf.name).stem: decode_uploaded_mask(mf.getvalue()) for mf in mask_files
            }
            for imf in img_files:
                gt = masks_by_stem.get(Path(imf.name).stem)
                if gt is not None:
                    img = decode_uploaded_image(imf.getvalue())
                    if img.shape[:2] == gt.shape:
                        pairs.append((img, gt))

    if not pairs:
        st.info("Upload matching image and binary mask files (matching filename stems) to run.")
        return

    summaries = benchmark_suite(pairs, pipeline)
    df_bench = pd.DataFrame(summaries_to_records(summaries))
    st.dataframe(
        df_bench,
        column_config={
            "Mean IoU": st.column_config.NumberColumn(format="%.4f"),
            "Mean Dice (F1)": st.column_config.NumberColumn(format="%.4f"),
            "Mean Precision": st.column_config.NumberColumn(format="%.4f"),
            "Mean Recall": st.column_config.NumberColumn(format="%.4f"),
            "Mean Specificity": st.column_config.NumberColumn(format="%.4f"),
            "Pixel Accuracy": st.column_config.NumberColumn(format="%.4f"),
        },
        width="stretch",
        hide_index=True,
        alt="Leaderboard of segmentation strategies ranked by mean Dice F1 score",
    )

    chart = (
        alt.Chart(df_bench)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Mean Dice (F1):Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Strategy:N", sort="-x"),
            color=alt.Color("Mean IoU:Q", scale=alt.Scale(scheme="blues")),
            tooltip=[
                "Strategy:N",
                "Mean Dice (F1):Q",
                "Mean IoU:Q",
                "Mean Precision:Q",
                "Mean Recall:Q",
            ],
        )
        .properties(height=240)
    )
    st.altair_chart(
        chart,
        width="stretch",
        alt="Horizontal bar chart comparing mean Dice and IoU across segmentation strategies",
    )

    st.download_button(
        "Download benchmark leaderboard (CSV)",
        icon=":material/download:",
        data=df_bench.to_csv(index=False).encode("utf-8"),
        file_name="strategy_benchmark_results.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        layout="wide",
        page_title="Industrial vision: surface defect detector",
        page_icon=":material/search:",
    )

    st.title("Industrial vision: surface defect detector")
    st.caption(
        "Automated visual inspection and anomaly analytics for metallic surfaces — combining "
        "illumination normalization, classical computer vision, unsupervised ML, and QC gating."
    )

    st.session_state.setdefault("selected_sample_idx", 0)
    st.session_state.setdefault(
        "cfg_polarity",
        POLARITY_LABELS[DefectPolarity.BRIGHT_ON_DARK],
    )
    st.session_state.setdefault("cfg_tophat", True)

    # Legacy session value migration if needed
    if st.session_state.get("cfg_polarity") not in POLARITY_LABELS.values():
        st.session_state["cfg_polarity"] = POLARITY_LABELS[DefectPolarity.BRIGHT_ON_DARK]

    # --- SIDEBAR CONFIGURATION ---
    with st.sidebar:
        st.header("Pipeline configuration", icon=":material/tune:")

        with st.expander("Preprocessing & illumination", icon=":material/wb_sunny:", expanded=True):
            polarity_label = str(
                st.selectbox(
                    "Defect polarity",
                    list(POLARITY_LABELS.values()),
                    key="cfg_polarity",
                    help="Select whether anomalies appear brighter, darker, or both on surface.",
                )
            )
            if polarity_label.startswith("Bright"):
                polarity = DefectPolarity.BRIGHT_ON_DARK
            elif polarity_label.startswith("Dark"):
                polarity = DefectPolarity.DARK_ON_LIGHT
            else:
                polarity = DefectPolarity.BOTH

            blur_kernel = st.slider(
                "Gaussian blur kernel",
                min_value=1,
                max_value=21,
                value=5,
                step=2,
                help="Suppresses high-frequency grain noise prior to segmentation.",
            )

            use_clahe = st.checkbox(
                "Enable CLAHE contrast equalization",
                value=False,
                help="Contrast-limited adaptive histogram equalization against reflections.",
            )
            clahe_clip = 2.0
            if use_clahe:
                clahe_clip = st.slider("CLAHE clip limit", 0.5, 8.0, 2.0, step=0.5)

            use_tophat = bool(
                st.checkbox(
                    "Enable Top-Hat / Black-Hat illumination removal",
                    key="cfg_tophat",
                    help="Morphologically subtracts uneven background lighting gradients.",
                )
            )
            tophat_size = 15
            if use_tophat:
                tophat_size = st.slider("Top-Hat structuring kernel", 5, 51, 17, step=2)

        with st.expander("Segmentation strategy", icon=":material/contrast:", expanded=True):
            thresh_method = st.selectbox(
                "Strategy",
                [
                    "Adaptive (local Gaussian)",
                    "Otsu (global auto)",
                    "Manual (global fixed)",
                    "Canny edge + bridging",
                    "Difference of Gaussians (DoG)",
                    "Mahalanobis patch (unsupervised ML)",
                    "ONNX anomaly model (.onnx)",
                ],
                index=0,
                key="cfg_strategy",
            )

            strategy: SegmentationStrategy | None = None
            if thresh_method == "Manual (global fixed)":
                thresh_val = st.slider("Threshold value", 0, 255, 150)
                strategy = ManualThreshold(threshold_value=thresh_val)
            elif thresh_method == "Otsu (global auto)":
                st.caption("Otsu's method determines the optimal global threshold statistically.")
                strategy = OtsuThreshold()
            elif thresh_method == "Adaptive (local Gaussian)":
                block_size = st.slider("Neighborhood size", 3, 99, 15, step=2)
                c_constant = st.slider(
                    "Contrast offset (C)",
                    -50,
                    50,
                    8,
                    help="Higher values require stronger local contrast to suppress noise.",
                )
                strategy = AdaptiveThreshold(block_size=block_size, c_constant=c_constant)
            elif thresh_method == "Canny edge + bridging":
                low_t = st.slider("Canny low threshold", 5, 200, 45)
                high_t = st.slider(
                    "Canny high threshold", max(low_t + 5, 20), 255, max(130, low_t + 10)
                )
                dilate_it = st.slider("Edge bridging iterations", 0, 4, 1)
                strategy = CannyEdgeStrategy(
                    low_threshold=low_t,
                    high_threshold=high_t,
                    dilate_iterations=dilate_it,
                )
            elif thresh_method == "Difference of Gaussians (DoG)":
                sigma_s = st.slider("Small sigma", 0.5, 5.0, 1.0, step=0.5)
                sigma_l = st.slider(
                    "Large sigma", sigma_s + 0.5, 15.0, max(4.5, sigma_s + 1.0), step=0.5
                )
                dog_thresh = st.slider("Bandpass threshold", 1, 100, 12)
                strategy = DifferenceOfGaussiansStrategy(
                    sigma_small=sigma_s,
                    sigma_large=sigma_l,
                    threshold_value=dog_thresh,
                )
            elif thresh_method == "Mahalanobis patch (unsupervised ML)":
                patch_sz = st.slider("Patch kernel size", 3, 21, 7, step=2)
                z_thresh = st.slider("Anomaly Z-score threshold (σ)", 1.5, 8.0, 3.5, step=0.25)
                strategy = MahalanobisPatchStrategy(patch_size=patch_sz, z_threshold=z_thresh)
            else:
                onnx_file = st.file_uploader("Upload .onnx anomaly model", type=["onnx"])
                onnx_score_t = st.slider("Anomaly score threshold", 0.05, 0.95, 0.5, step=0.05)
                onnx_mode: Literal["anomaly_map", "reconstruction"] = (
                    "reconstruction"
                    if st.checkbox("Autoencoder reconstruction mode", value=False)
                    else "anomaly_map"
                )
                if onnx_file is not None:
                    try:
                        strategy = load_cached_onnx_strategy(
                            raw_bytes=onnx_file.getvalue(),
                            score_threshold=onnx_score_t,
                            output_mode=onnx_mode,
                        )
                    except (RuntimeError, OSError, ValueError) as exc:
                        st.error(str(exc), icon=":material/warning:")

        with st.expander("Post-processing & QC gate", icon=":material/verified:", expanded=False):
            morph_size = st.slider(
                "Morphology kernel",
                1,
                15,
                3,
                step=2,
                help="Opening removes salt specs; closing bridges fragmented scratches.",
            )
            min_area = st.number_input("Min. defect area (px)", min_value=0.0, value=5.0, step=1.0)
            mm_per_px_val = st.number_input(
                "Spatial calibration (mm / pixel, 0 = off)",
                min_value=0.0,
                value=0.0,
                step=0.01,
                format="%.4f",
            )
            mm_per_pixel = float(mm_per_px_val) if mm_per_px_val > 0.0 else None

            max_defect_pct = st.number_input(
                "Max. allowed defect area (%)",
                min_value=0.0,
                max_value=100.0,
                value=1.0,
                step=0.1,
            )
            enable_single_limit = st.checkbox("Limit max. single defect size", value=False)
            max_single_area: float | None = None
            if enable_single_limit:
                unit_lbl = "mm²" if mm_per_pixel is not None else "px"
                max_single_area = float(
                    st.number_input(
                        f"Max. single defect ({unit_lbl})",
                        min_value=0.001,
                        value=1.0 if mm_per_pixel is not None else 250.0,
                    )
                )

            enable_count_limit = st.checkbox("Limit max. anomaly count", value=False)
            max_count: int | None = None
            if enable_count_limit:
                max_count = int(
                    st.number_input("Max. allowed anomalies", min_value=0, value=3, step=1)
                )

    pipeline = DefectDetectionPipeline(
        blur_kernel=blur_kernel,
        morph_kernel_size=morph_size,
        min_defect_area=float(min_area),
        polarity=polarity,
        use_clahe=use_clahe,
        clahe_clip_limit=clahe_clip,
        use_tophat=use_tophat,
        tophat_kernel_size=tophat_size,
        mm_per_pixel=mm_per_pixel,
    )
    gate = QualityGate(
        max_defect_percentage=float(max_defect_pct),
        max_single_defect_area=max_single_area,
        max_defect_count=max_count,
        area_in_mm2=mm_per_pixel is not None,
    )

    tab_inspect, tab_batch, tab_bench = st.tabs(
        [
            ":material/search: Single surface inspection",
            ":material/inventory_2: Batch lot inspection",
            ":material/analytics: Strategy benchmark",
        ],
        key="main_workflow_tab",
        on_change="rerun",
    )

    if tab_inspect.open:
        with tab_inspect:
            source_options = [
                ":material/photo_library: 1-click sample gallery",
                ":material/upload_file: Upload image file",
            ]
            source_mode = (
                st.segmented_control(
                    "Image source",
                    source_options,
                    default=source_options[0],
                    selection_mode="single",
                    required=True,
                    key="single_source_mode",
                )
                or source_options[0]
            )
            if strategy is None:
                st.info("Upload a valid `.onnx` model in the sidebar or select another strategy.")
            elif source_mode == source_options[0]:
                samples = cached_sample_gallery()
                active_idx = int(st.session_state.get("selected_sample_idx", 0))
                if active_idx >= len(samples):
                    active_idx = 0

                st.markdown("##### Choose a sample surface")
                thumb_cols = st.columns(len(samples))
                for idx, sample in enumerate(samples):
                    with thumb_cols[idx]:
                        st.image(
                            sample.image,
                            channels="BGR",
                            alt=f"Sample surface thumbnail: {sample.name}",
                            width="stretch",
                        )
                        is_selected = idx == active_idx
                        btn_label = "Active" if is_selected else "Inspect"
                        btn_icon = ":material/check_circle:" if is_selected else None
                        btn_type: Literal["primary", "secondary"] = (
                            "primary" if is_selected else "secondary"
                        )
                        st.button(
                            btn_label,
                            key=f"sample_btn_{sample.key}",
                            icon=btn_icon,
                            type=btn_type,
                            width="stretch",
                            help=f"{sample.name}: {sample.description}",
                            on_click=_select_sample,
                            args=(idx, sample.recommended_polarity, sample.recommended_tophat),
                        )
                        st.caption(f"**{sample.name}**")

                chosen = samples[active_idx]
                st.caption(f"**Active sample:** {chosen.name} — {chosen.description}")
                render_single_inspection(
                    image=chosen.image,
                    pipeline=pipeline,
                    strategy=strategy,
                    gate=gate,
                    ground_truth_mask=chosen.ground_truth_mask,
                )
            else:
                uploaded_file = st.file_uploader(
                    "Upload surface image (JPG, PNG, JPEG)",
                    type=["jpg", "png", "jpeg"],
                )
                if uploaded_file is not None:
                    try:
                        img = decode_uploaded_image(uploaded_file.getvalue())
                        render_single_inspection(img, pipeline, strategy, gate)
                    except (ValueError, cv2.error) as exc:
                        st.error(f"Inspection error: {exc}", icon=":material/warning:")
                else:
                    st.info("Upload a surface image or switch to the 1-click sample gallery above.")

    if tab_batch.open:
        with tab_batch:
            if strategy is None:
                st.info("Upload a valid `.onnx` model in the sidebar or select another strategy.")
            else:
                batch_options = [
                    "Run on sample gallery batch",
                    "Upload multiple surface images",
                ]
                batch_source = (
                    st.segmented_control(
                        "Batch input",
                        batch_options,
                        default=batch_options[0],
                        selection_mode="single",
                        required=True,
                        key="batch_source_mode",
                    )
                    or batch_options[0]
                )
                if batch_source == batch_options[0]:
                    gallery = cached_sample_gallery()
                    render_batch_inspection(
                        [(s.name, s.image) for s in gallery],
                        pipeline,
                        strategy,
                        gate,
                    )
                else:
                    batch_files = st.file_uploader(
                        "Upload batch of surface images",
                        type=["jpg", "png", "jpeg"],
                        accept_multiple_files=True,
                        key="batch_uploader",
                    )
                    if batch_files:
                        decoded_batch: list[tuple[str, ColorImage]] = []
                        for bf in batch_files:
                            try:
                                decoded_batch.append(
                                    (bf.name, decode_uploaded_image(bf.getvalue()))
                                )
                            except ValueError as exc:
                                st.warning(f"Skipped `{bf.name}`: {exc}", icon=":material/warning:")
                        if decoded_batch:
                            render_batch_inspection(decoded_batch, pipeline, strategy, gate)
                    else:
                        st.info("Select multiple image files or run on the sample gallery batch.")

    if tab_bench.open:
        with tab_bench:
            render_benchmark_tab(pipeline)


if __name__ == "__main__":
    main()
