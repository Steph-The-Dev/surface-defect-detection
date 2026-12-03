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


@st.cache_data(show_spinner=False)
def decode_uploaded_image(raw_bytes: bytes) -> ColorImage:
    """Decodes raw image bytes into a validated BGR uint8 array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buffer.size == 0:
        raise ValueError("Uploaded file is empty.")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        raise ValueError("Uploaded file could not be decoded as a valid image.")
    return np.asarray(decoded, dtype=np.uint8)


@st.cache_data(show_spinner=False)
def decode_uploaded_mask(raw_bytes: bytes) -> GrayImage:
    """Decodes raw ground-truth mask bytes into a validated 2D grayscale uint8 array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buffer.size == 0:
        raise ValueError("Uploaded mask file is empty.")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if decoded is None or decoded.size == 0:
        raise ValueError("Uploaded mask file could not be decoded.")
    return np.asarray(decoded, dtype=np.uint8)


POLARITY_LABELS: dict[DefectPolarity, str] = {
    DefectPolarity.BRIGHT_ON_DARK: "Bright on Dark (Scratches)",
    DefectPolarity.DARK_ON_LIGHT: "Dark on Light (Pits / Cracks)",
    DefectPolarity.BOTH: "Both (Dual Polarity)",
}


def _select_sample(idx: int, polarity: DefectPolarity, use_tophat: bool) -> None:
    """Callback updating active sample index and syncing recommended sidebar presets."""
    st.session_state["selected_sample_idx"] = idx
    st.session_state["cfg_polarity"] = POLARITY_LABELS[polarity]
    st.session_state["cfg_tophat"] = use_tophat


@st.cache_data(show_spinner=False)
def cached_sample_gallery() -> list[SampleSurface]:
    """Caches the sample gallery across Streamlit reruns."""
    return load_sample_gallery()


def build_histogram_chart(
    histogram: HistogramArray,
    applied_threshold: float | None,
) -> alt.Chart | alt.LayerChart:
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
                title="Pixel Intensity (0–255)",
            ),
            y=alt.Y("Pixels:Q", title="Pixel Count"),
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
            tooltip=[alt.Tooltip("Threshold:Q", title="Applied Threshold", format=".1f")],
        )
    )
    layered: alt.LayerChart = alt.layer(area, rule)
    return layered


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

    st.subheader("📊 Analysis Metrics")
    m1, m2, m3, m4 = st.columns(4)

    area_subtitle = (
        f"{results.total_defect_area_mm2:.3f} mm² total"
        if results.total_defect_area_mm2 is not None
        else None
    )
    m1.metric(
        "Defect Area (%)",
        f"{results.defect_percentage:.2f}%",
        delta=area_subtitle,
        delta_color="off",
    )

    thresh_display = (
        f"{results.applied_threshold:.1f}"
        if results.applied_threshold is not None
        else "Local (Adaptive)"
    )
    m2.metric("Applied Threshold", thresh_display)
    m3.metric("Anomalies Detected", results.contours_found)

    margin = results.defect_percentage - gate.max_defect_percentage
    status = "PASS" if verdict.passed else "FAIL"
    delta_color: Literal["off", "inverse"] = (
        "off" if (margin == 0.0 and verdict.passed) else "inverse"
    )
    delta_text = (
        f"{margin:+.2f}% vs. area limit" if verdict.passed or margin > 0.0 else verdict.reasons[0]
    )
    m4.metric("Quality Status", status, delta=delta_text, delta_color=delta_color)

    if not verdict.passed:
        st.warning("QC Gate Triggered: " + " | ".join(verdict.reasons))

    if ground_truth_mask is not None and ground_truth_mask.shape == results.threshold_mask.shape:
        seg_metrics = evaluate_segmentation(results.threshold_mask, ground_truth_mask)
        st.caption(
            f"**Ground-Truth Evaluation:** IoU = `{seg_metrics.iou:.3f}` · "
            f"Dice (F1) = `{seg_metrics.dice:.3f}` · "
            f"Precision = `{seg_metrics.precision:.3f}` · "
            f"Recall = `{seg_metrics.recall:.3f}`"
        )

    st.markdown("---")

    # Vision Pipeline Stages
    st.subheader("👁️ Vision Pipeline Stages")
    show_heatmap = results.anomaly_heatmap is not None
    cols = st.columns(4 if show_heatmap else 3)

    with cols[0]:
        st.image(image, channels="BGR", caption="1. Original Surface", width="stretch")
    with cols[1]:
        st.image(results.threshold_mask, caption="2. Filtered Binary Mask", width="stretch")
    if show_heatmap and results.anomaly_heatmap is not None:
        with cols[2]:
            heatmap_rgb = cv2.cvtColor(results.anomaly_heatmap, cv2.COLOR_BGR2RGB)
            st.image(heatmap_rgb, caption="3. Anomaly Score Heatmap", width="stretch")
        final_col = cols[3]
        final_caption = "4. Classified Anomalies"
    else:
        final_col = cols[2]
        final_caption = "3. Classified Anomalies"

    with final_col:
        result_rgb = cv2.cvtColor(results.result_image, cv2.COLOR_BGR2RGB)
        st.image(result_rgb, caption=final_caption, width="stretch")

    st.caption(
        "Overlay Legend: **Orange-Red** = Scratch · "
        "**Cyan-Blue** = Pit / Dent · **Magenta** = Irregular"
    )

    # Per-Defect Geometric Table & Export
    with st.expander(f"🔎 Detected Anomaly Regions ({len(results.regions)})", expanded=True):
        if results.regions:
            records = regions_to_records(results.regions)
            df_regions = pd.DataFrame(records)
            if pipeline.mm_per_pixel is None and "area_mm2" in df_regions.columns:
                df_regions = df_regions.drop(columns=["area_mm2"])
            st.dataframe(df_regions, width="stretch", hide_index=True)

            exp_c1, exp_c2 = st.columns(2)
            csv_bytes = df_regions.to_csv(index=False).encode("utf-8")
            exp_c1.download_button(
                "⬇️ Download Defect Report (CSV)",
                data=csv_bytes,
                file_name="defect_regions_report.csv",
                mime="text/csv",
            )
            report_payload = {
                "passed": verdict.passed,
                "reasons": list(verdict.reasons),
                "defect_percentage": round(results.defect_percentage, 4),
                "anomalies_detected": results.contours_found,
                "regions": records,
            }
            exp_c2.download_button(
                "⬇️ Download Full QC Report (JSON)",
                data=json.dumps(report_payload, indent=2).encode("utf-8"),
                file_name="qc_inspection_report.json",
                mime="application/json",
            )
        else:
            st.success("No anomalies above minimum area threshold detected.")

    # Interactive Altair Histogram
    with st.expander("📈 Pixel Intensity Distribution", expanded=False):
        chart = build_histogram_chart(results.histogram, results.applied_threshold)
        st.altair_chart(chart, width="stretch")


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

    st.subheader("📦 Batch Lot Summary")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Parts Inspected", total_parts)
    b2.metric("First-Pass Yield", f"{yield_pct:.1f}%")
    b3.metric("Failed Parts", total_parts - passed_parts)
    b4.metric("Mean Defect Area", f"{mean_area:.2f}%")

    df_batch = pd.DataFrame(batch_rows)
    st.dataframe(df_batch, width="stretch", hide_index=True)

    c_dl, c_dist = st.columns([1, 2])
    with c_dl:
        st.download_button(
            "⬇️ Export Batch Lot Summary (CSV)",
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
                    x=alt.X("Defect Class:N", sort=None),
                    y=alt.Y("Count:Q", title="Total Anomalies Across Batch"),
                    color=alt.Color("Defect Class:N", legend=None),
                    tooltip=["Defect Class:N", "Count:Q"],
                )
                .properties(height=180)
            )
            st.altair_chart(bar, width="stretch")


def render_benchmark_tab(pipeline: DefectDetectionPipeline) -> None:
    """Renders quantitative IoU / Dice evaluation across classical & unsupervised strategies."""
    st.subheader("🔬 Quantitative Strategy Benchmark (IoU & Dice)")
    st.markdown(
        "Compare all built-in classical and unsupervised anomaly detection strategies against "
        "pixel-accurate ground-truth masks using your current preprocessing settings."
    )

    bench_source = st.radio(
        "Benchmark Dataset",
        [
            "Built-in Synthetic Ground-Truth Suite",
            "Custom Image + Ground-Truth Mask Upload",
        ],
        horizontal=True,
    )

    pairs: list[tuple[ColorImage, GrayImage]] = []
    if bench_source.startswith("Built-in"):
        pairs = get_benchmark_pairs(polarity=pipeline.polarity)
    else:
        u1, u2 = st.columns(2)
        img_files = u1.file_uploader(
            "Upload Test Images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="bench_imgs",
        )
        mask_files = u2.file_uploader(
            "Upload Matching Ground-Truth Masks (same filenames)",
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
    st.dataframe(df_bench, width="stretch", hide_index=True)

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
    st.altair_chart(chart, width="stretch")

    st.download_button(
        "⬇️ Download Benchmark Leaderboard (CSV)",
        data=df_bench.to_csv(index=False).encode("utf-8"),
        file_name="strategy_benchmark_results.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        layout="wide",
        page_title="Industrial Vision: Defect Detector",
        page_icon="🔍",
    )

    st.title("Industrial Vision: Surface Defect Detector")
    st.markdown(
        "Automated visual inspection & anomaly analytics for metallic surfaces — combining "
        "illumination normalization, classical CV, unsupervised ML, and QC gating."
    )

    st.session_state.setdefault("selected_sample_idx", 0)
    st.session_state.setdefault(
        "cfg_polarity",
        POLARITY_LABELS[DefectPolarity.BRIGHT_ON_DARK],
    )
    st.session_state.setdefault("cfg_tophat", True)

    # --- SIDEBAR CONFIGURATION ---
    with st.sidebar:
        st.header("⚙️ Pipeline Configuration")

        with st.expander("🛡️ Preprocessing & Illumination", expanded=True):
            polarity_label = str(
                st.selectbox(
                    "Defect Polarity",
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
                "Gaussian Blur Kernel",
                min_value=1,
                max_value=21,
                value=5,
                step=2,
                help="Suppresses high-frequency grain noise prior to segmentation.",
            )

            use_clahe = st.checkbox(
                "Enable CLAHE Contrast Equalization",
                value=False,
                help="Contrast-Limited Adaptive Histogram Equalization against reflections.",
            )
            clahe_clip = 2.0
            if use_clahe:
                clahe_clip = st.slider("CLAHE Clip Limit", 0.5, 8.0, 2.0, step=0.5)

            use_tophat = bool(
                st.checkbox(
                    "Enable Top-Hat / Black-Hat Illumination Removal",
                    key="cfg_tophat",
                    help="Morphologically subtracts uneven background lighting gradients.",
                )
            )
            tophat_size = 15
            if use_tophat:
                tophat_size = st.slider("Top-Hat Structuring Kernel", 5, 51, 17, step=2)

        with st.expander("🌓 Segmentation Strategy", expanded=True):
            thresh_method = st.selectbox(
                "Strategy",
                [
                    "Adaptive (Local Gaussian)",
                    "Otsu (Global Auto)",
                    "Manual (Global Fixed)",
                    "Canny Edge + Bridging",
                    "Difference of Gaussians (DoG)",
                    "Mahalanobis Patch (Unsupervised ML)",
                    "ONNX Anomaly Model (.onnx)",
                ],
                index=0,
            )

            strategy: SegmentationStrategy | None = None
            if thresh_method == "Manual (Global Fixed)":
                thresh_val = st.slider("Threshold Value", 0, 255, 150)
                strategy = ManualThreshold(threshold_value=thresh_val)
            elif thresh_method == "Otsu (Global Auto)":
                st.info("Otsu's method determines the optimal global threshold statistically.")
                strategy = OtsuThreshold()
            elif thresh_method == "Adaptive (Local Gaussian)":
                block_size = st.slider("Neighborhood Size", 3, 99, 15, step=2)
                c_constant = st.slider(
                    "Contrast Offset (C)",
                    -50,
                    50,
                    8,
                    help="Higher values require stronger local contrast to suppress noise.",
                )
                strategy = AdaptiveThreshold(block_size=block_size, c_constant=c_constant)
            elif thresh_method == "Canny Edge + Bridging":
                low_t = st.slider("Canny Low Threshold", 5, 200, 45)
                high_t = st.slider(
                    "Canny High Threshold", max(low_t + 5, 20), 255, max(130, low_t + 10)
                )
                dilate_it = st.slider("Edge Bridging Iterations", 0, 4, 1)
                strategy = CannyEdgeStrategy(
                    low_threshold=low_t,
                    high_threshold=high_t,
                    dilate_iterations=dilate_it,
                )
            elif thresh_method == "Difference of Gaussians (DoG)":
                sigma_s = st.slider("Small Sigma", 0.5, 5.0, 1.0, step=0.5)
                sigma_l = st.slider(
                    "Large Sigma", sigma_s + 0.5, 15.0, max(4.5, sigma_s + 1.0), step=0.5
                )
                dog_thresh = st.slider("Bandpass Threshold", 1, 100, 12)
                strategy = DifferenceOfGaussiansStrategy(
                    sigma_small=sigma_s,
                    sigma_large=sigma_l,
                    threshold_value=dog_thresh,
                )
            elif thresh_method == "Mahalanobis Patch (Unsupervised ML)":
                patch_sz = st.slider("Patch Kernel Size", 3, 21, 7, step=2)
                z_thresh = st.slider("Anomaly Z-Score Threshold (σ)", 1.5, 8.0, 3.5, step=0.25)
                strategy = MahalanobisPatchStrategy(patch_size=patch_sz, z_threshold=z_thresh)
            else:
                onnx_file = st.file_uploader("Upload .onnx Anomaly Model", type=["onnx"])
                onnx_score_t = st.slider("Anomaly Score Threshold", 0.05, 0.95, 0.5, step=0.05)
                onnx_mode: Literal["anomaly_map", "reconstruction"] = (
                    "reconstruction"
                    if st.checkbox("Autoencoder Reconstruction Mode", value=False)
                    else "anomaly_map"
                )
                if onnx_file is not None:
                    tmp_path: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
                            tmp.write(onnx_file.getvalue())
                            tmp_path = Path(tmp.name)
                        strategy = OnnxAnomalyStrategy(
                            model_path=tmp_path,
                            score_threshold=onnx_score_t,
                            output_mode=onnx_mode,
                        )
                    except (RuntimeError, OSError, ValueError) as exc:
                        st.error(str(exc))
                    finally:
                        if tmp_path is not None:
                            tmp_path.unlink(missing_ok=True)

        with st.expander("🧹 Post-Processing & QC Gate", expanded=False):
            morph_size = st.slider(
                "Morphology Kernel",
                1,
                15,
                3,
                step=2,
                help="Opening removes salt specs; Closing bridges fragmented scratches.",
            )
            min_area = st.number_input("Min. Defect Area (px)", min_value=0.0, value=5.0, step=1.0)
            mm_per_px_val = st.number_input(
                "Spatial Calibration (mm / pixel, 0 = off)",
                min_value=0.0,
                value=0.0,
                step=0.01,
                format="%.4f",
            )
            mm_per_pixel = float(mm_per_px_val) if mm_per_px_val > 0.0 else None

            max_defect_pct = st.number_input(
                "Max. Allowed Defect Area (%)",
                min_value=0.0,
                max_value=100.0,
                value=1.0,
                step=0.1,
            )
            enable_single_limit = st.checkbox("Limit Max. Single Defect Size", value=False)
            max_single_area: float | None = None
            if enable_single_limit:
                unit_lbl = "mm²" if mm_per_pixel is not None else "px"
                max_single_area = float(
                    st.number_input(
                        f"Max. Single Defect ({unit_lbl})",
                        min_value=0.001,
                        value=1.0 if mm_per_pixel is not None else 250.0,
                    )
                )

            enable_count_limit = st.checkbox("Limit Max. Anomaly Count", value=False)
            max_count: int | None = None
            if enable_count_limit:
                max_count = int(
                    st.number_input("Max. Allowed Anomalies", min_value=0, value=3, step=1)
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
        ["🔍 Single Surface Inspection", "📦 Batch Lot Inspection", "🔬 Strategy Benchmark"]
    )

    with tab_inspect:
        source_mode = st.radio(
            "Image Source",
            ["1-Click Sample Gallery", "Upload Image File"],
            horizontal=True,
        )
        if strategy is None:
            st.info("Upload a valid `.onnx` model in the sidebar or select another strategy.")
        elif source_mode == "1-Click Sample Gallery":
            samples = cached_sample_gallery()
            active_idx = int(st.session_state.get("selected_sample_idx", 0))
            if active_idx >= len(samples):
                active_idx = 0

            st.markdown("##### 🖼️ Choose a Sample Surface")
            thumb_cols = st.columns(len(samples))
            for idx, sample in enumerate(samples):
                with thumb_cols[idx]:
                    thumb_rgb = cv2.cvtColor(sample.image, cv2.COLOR_BGR2RGB)
                    st.image(thumb_rgb, width="stretch")
                    is_selected = idx == active_idx
                    btn_label = "✓ Active" if is_selected else "Inspect"
                    btn_type: Literal["primary", "secondary"] = (
                        "primary" if is_selected else "secondary"
                    )
                    st.button(
                        btn_label,
                        key=f"sample_btn_{sample.key}",
                        type=btn_type,
                        width="stretch",
                        help=f"{sample.name}: {sample.description}",
                        on_click=_select_sample,
                        args=(idx, sample.recommended_polarity, sample.recommended_tophat),
                    )
                    st.caption(f"**{sample.name}**")

            chosen = samples[active_idx]
            st.info(f"**Active Sample:** {chosen.name} — {chosen.description}")
            render_single_inspection(
                image=chosen.image,
                pipeline=pipeline,
                strategy=strategy,
                gate=gate,
                ground_truth_mask=chosen.ground_truth_mask,
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload Surface Image (jpg, png, jpeg)...",
                type=["jpg", "png", "jpeg"],
            )
            if uploaded_file is not None:
                try:
                    img = decode_uploaded_image(uploaded_file.getvalue())
                    render_single_inspection(img, pipeline, strategy, gate)
                except (ValueError, cv2.error) as exc:
                    st.error(f"Inspection error: {exc}")
            else:
                st.info("Upload a surface image or switch to the 1-Click Sample Gallery above.")

    with tab_batch:
        if strategy is None:
            st.info("Upload a valid `.onnx` model in the sidebar or select another strategy.")
        else:
            batch_source = st.radio(
                "Batch Input",
                ["Upload Multiple Surface Images", "Run on Sample Gallery Batch"],
                horizontal=True,
            )
            if batch_source.startswith("Run on Sample"):
                gallery = cached_sample_gallery()
                render_batch_inspection(
                    [(s.name, s.image) for s in gallery],
                    pipeline,
                    strategy,
                    gate,
                )
            else:
                batch_files = st.file_uploader(
                    "Upload Batch of Surface Images",
                    type=["jpg", "png", "jpeg"],
                    accept_multiple_files=True,
                    key="batch_uploader",
                )
                if batch_files:
                    decoded_batch: list[tuple[str, ColorImage]] = []
                    for bf in batch_files:
                        try:
                            decoded_batch.append((bf.name, decode_uploaded_image(bf.getvalue())))
                        except ValueError as exc:
                            st.warning(f"Skipped `{bf.name}`: {exc}")
                    if decoded_batch:
                        render_batch_inspection(decoded_batch, pipeline, strategy, gate)
                else:
                    st.info("Select multiple image files or run on the Sample Gallery Batch.")

    with tab_bench:
        render_benchmark_tab(pipeline)


if __name__ == "__main__":
    main()
