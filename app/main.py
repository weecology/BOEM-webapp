import streamlit as st
from pathlib import Path
import pandas as pd
import plotly.express as px
import sys
import os
from PIL import Image
from utils.annotations import load_annotations, apply_annotations, ensure_human_labeled
from utils.indices import EFFECTIVE_PREDICTIONS_PATH
from utils.styling import inject_landing_css
from utils.nav import render_sidebar_nav

st.set_page_config(
    page_title="Bureau of Ocean Energy Management - Gulf of America Biodiversity Survey",
    page_icon="🦅",
    layout="wide"
)

render_sidebar_nav()
inject_landing_css()

# Species name preference: common (default) vs scientific
if "use_common_names" not in st.session_state:
    st.session_state.use_common_names = True

# Add the app directory to Python path
app_dir = Path(__file__).parent
if str(app_dir) not in sys.path:
    sys.path.append(str(app_dir))

data_path = Path(__file__).parent / "data" / "most_recent_all_flight_predictions.csv"
if not data_path.exists():
    st.error(f"File not found: {data_path}")
    st.stop()


@st.cache_data
def _load_effective_predictions():
    if Path(EFFECTIVE_PREDICTIONS_PATH).exists():
        return pd.read_csv(EFFECTIVE_PREDICTIONS_PATH)
    return None


@st.cache_data
def _load_predictions_with_annotations():
    df = pd.read_csv("app/data/most_recent_all_flight_predictions.csv")
    ann = load_annotations("app/data/annotations.csv")
    df = apply_annotations(df, ann, id_col="crop_image_id", label_col="cropmodel_label", set_col="set")
    return ensure_human_labeled(df, set_col="set")


# Read the data (prefer effective CSV when available)
_effective = _load_effective_predictions()
if _effective is not None:
    df = _effective.copy()
else:
    df = _load_predictions_with_annotations().copy()

def _latest_metrics(path):
    """Metrics for ONE experiment: the newest Comet run tagged 'production'.

    Falls back to the newest run not tagged 'smoke' when nothing is tagged
    production (e.g. metrics fetched before tags were recorded). Returns
    (metrics indexed by metricName, last row, is_production).
    """
    try:
        m = pd.read_csv(path)
    except Exception:
        return None, None, False
    if m.empty:
        return None, None, False
    m = m.sort_values("timestamp")
    tags = m["tags"].fillna("").str.split(";") if "tags" in m.columns else pd.Series([[]] * len(m), index=m.index)
    is_prod = tags.apply(lambda t: "production" in t)
    is_smoke = tags.apply(lambda t: "smoke" in t)
    pool = m[is_prod] if is_prod.any() else m[~is_smoke]
    if pool.empty:
        return None, None, False
    exp = pool.iloc[-1]["experiment"]
    run = pool[pool["experiment"] == exp]
    return run.groupby("metricName").last(), run.iloc[-1], bool(is_prod.any())


def _pct(latest, *names):
    for n in names:
        if latest is not None and n in latest.index:
            return latest.loc[n, "metricValue"] * 100
    return None


det_latest, det_last, det_is_prod = _latest_metrics("app/data/detection_model_metrics.csv")
cls_latest, cls_last, cls_is_prod = _latest_metrics("app/data/classification_model_metrics.csv")


# One score gate for the whole landing page: the production detector's predict.min_score, logged
# to its Comet run by BOEM scripts/log_production_metrics.py. Observations and detection metrics
# both use it, so the numbers describe what the pipeline actually keeps.
if det_latest is None or "production_score_gate" not in det_latest.index:
    st.error("The production detection run has no production_score_gate metric. Run BOEM "
             "scripts/log_production_metrics.py for it, then prepare.py.")
    st.stop()
gate = det_latest.loc["production_score_gate", "metricValue"]
iou = det_latest.loc["production_iou_threshold", "metricValue"]
df = df.loc[df.score >= gate]
df = df[df["cropmodel_label"] != "FalsePositive"]
df = df[df["cropmodel_label"].str.count(" ") == 1]

st.title("Bureau of Ocean Energy Management Biodiversity Survey")
st.markdown("*Visualize biodiversity from aerial surveys of offshore energy areas—AI-assisted detection and classification of marine wildlife to support environmental assessment.*")

# Toggle: show species as common names (default) or scientific names app-wide
st.session_state.use_common_names = st.toggle(
    "Show species as common names",
    value=st.session_state.use_common_names,
    help="When on, species are shown in English (e.g. Spotted Sandpiper). When off, scientific names are used (e.g. Actitis macularius). This setting applies across the app.",
    key="species_name_toggle",
)
use_common = st.session_state.use_common_names

with st.expander("About this tool"):
    st.markdown("Use this tool to explore biodiversity data from airborne surveys. The pipeline using AI vision models to detect and classify marine species in aerial imagery. The outputs of these models inform offshore project development with rapid, cost-effective biological monitoring. The viewer provides interactive maps, species analysis, and image galleries of detections. The tool was developed by the University of Florida in collaboration with the Bureau of Ocean Energy Management, US Fish and Wildlife Service, and USGS")

# Conceptual figure (hero): highlight workflow
_conceptual_path = app_dir / "www" / "conceptual_figure.png"
if not _conceptual_path.exists():
    _conceptual_path = Path("app/www/conceptual_figure.png")
if _conceptual_path.exists():
    conceptual_figure = Image.open(_conceptual_path)
    st.image(conceptual_figure, caption="**Figure 1.** Raw flight image with detections and classifications overlaid (e.g. bottlenose dolphins).", use_container_width=True)

# ----- Progress + model performance (compact stat cards) -----
df_labeled = ensure_human_labeled(df, "set")
progress_cards = [
    ("Observations", f"{len(df):,}", f"detections with confidence ≥ {gate:.2f}"),
    ("Human-reviewed", f"{int(df_labeled['human_labeled'].sum()):,}", f"{df_labeled['human_labeled'].mean() * 100:.0f}% of observations"),
    ("Species", f"{df['cropmodel_label'].nunique()}", "distinct taxa observed"),
    ("Aerial surveys", f"{df['flight_name'].nunique()}", "flights processed"),
]


detection_rows = [
    ("Recall", "share of true objects detected", _pct(det_latest, "validation_gate_box_recall")),
    ("Precision", "share of detections that are correct", _pct(det_latest, "validation_gate_box_precision")),
    ("Empty-frame accuracy", "images with no animals and no detections", _pct(det_latest, "validation_gate_empty_frame_accuracy")),
    ("Recall on new flights", "share detected on flights never used in training", _pct(det_latest, "zero_shot_gate_box_recall")),
]
classification_rows = [
    ("Micro-average accuracy", "share of all crops labeled correctly", _pct(cls_latest, "Micro-Average Accuracy", "Accuracy")),
    ("Macro-average precision", "precision averaged across species", _pct(cls_latest, "Macro-Average Precision", "Macro-Average Accuracy")),
]

def _comet_id(last):
    """Comet experiment key (unique) when present, else the run name."""
    key = last.get("experimentKey", None)
    return key if (key is not None and pd.notna(key) and str(key).strip()) else last["experiment"]


det_link = None
if det_last is not None:
    det_link = ("View experiment in Comet →", f"https://www.comet.com/bw4sz/boem/{_comet_id(det_last)}")
cls_link = None
if cls_last is not None:
    cls_link = ("Confusion matrix →", f"https://www.comet.com/bw4sz/boem/{_comet_id(cls_last)}?experiment-tab=confusionMatrix")


def _perf_panel(title, rows, link, last=None, is_prod=False):
    body = "".join(
        f'''<div class="perf-row">
              <div><div class="perf-name">{name}</div><div class="perf-desc">{desc}</div></div>
              <div class="perf-val">{value:.1f}%</div>
              <div class="perf-bar"><span style="width:{min(max(value, 0), 100):.1f}%"></span></div>
            </div>'''
        for name, desc, value in rows if value is not None
    )
    if not body:
        return ""
    foot = f'<a class="perf-link" href="{link[1]}" target="_blank">{link[0]}</a>' if link else ""
    src = ""
    if last is not None:
        status = "production model" if is_prod else "latest run · no production tag"
        src = f'<div class="perf-src">{last["experiment"]} · {status}</div>'
    return f'<div class="perf-panel"><div class="perf-title">{title}</div>{src}{body}{foot}</div>'


stat_html = "".join(
    f'<div class="stat-card"><div class="stat-label">{label}</div>'
    f'<div class="stat-value">{value}</div><div class="stat-sub">{sub}</div></div>'
    for label, value, sub in progress_cards
)
perf_html = (_perf_panel("Detection", detection_rows, det_link, det_last, det_is_prod)
             + _perf_panel("Classification", classification_rows, cls_link, cls_last, cls_is_prod))

st.markdown(
    f'''
<style>
.boem-section {{ font-family: 'Georgia','Cambria',serif; color:#1b3a57; font-size:1.3rem; font-weight:600;
  margin:1.25rem 0 0.6rem; }}
.stat-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:0.75rem; }}
.stat-card {{ background:#fff; border:1px solid #e3e8ef; border-top:3px solid #1b3a57; border-radius:8px;
  padding:0.75rem 1rem; box-shadow:0 1px 3px rgba(27,58,87,0.06); }}
.stat-label {{ font-size:0.75rem; text-transform:uppercase; letter-spacing:0.05em; color:#5b6b7d; font-weight:600; }}
.stat-value {{ font-size:1.9rem; font-weight:700; color:#1b3a57; line-height:1.15; margin-top:0.15rem;
  font-variant-numeric:tabular-nums; }}
.stat-sub {{ font-size:0.8rem; color:#6b7785; }}
.perf-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:0.75rem; }}
.perf-panel {{ background:#fff; border:1px solid #e3e8ef; border-radius:8px; padding:0.85rem 1rem 0.75rem;
  box-shadow:0 1px 3px rgba(27,58,87,0.06); }}
.perf-title {{ font-size:0.8rem; text-transform:uppercase; letter-spacing:0.05em; color:#1b3a57; font-weight:700;
  padding-bottom:0.4rem; border-bottom:1px solid #eef1f5; margin-bottom:0.2rem; }}
.perf-row {{ display:grid; grid-template-columns:1fr auto; column-gap:1rem; align-items:center;
  padding:0.5rem 0; border-bottom:1px solid #f2f4f7; }}
.perf-name {{ font-weight:600; color:#1f2937; font-size:0.95rem; }}
.perf-desc {{ font-size:0.78rem; color:#6b7785; }}
.perf-val {{ font-size:1.35rem; font-weight:700; color:#1b3a57; font-variant-numeric:tabular-nums; }}
.perf-bar {{ grid-column:1 / -1; height:5px; background:#eef1f5; border-radius:3px; margin-top:0.35rem; overflow:hidden; }}
.perf-bar span {{ display:block; height:100%; background:#2f6f9f; border-radius:3px; }}
.perf-link {{ display:inline-block; margin-top:0.55rem; font-size:0.85rem; color:#2f6f9f; text-decoration:none; }}
.perf-link:hover {{ text-decoration:underline; }}
.perf-src {{ font-size:0.75rem; color:#6b7785; margin:0.1rem 0 0.2rem; font-family:ui-monospace,monospace; }}
.perf-note {{ font-size:0.8rem; color:#6b7785; margin-top:0.5rem; }}
</style>
<div class="boem-section">Progress</div>
<div class="stat-grid">{stat_html}</div>
<div class="boem-section">Model performance</div>
<div class="perf-grid">{perf_html}</div>
<div class="perf-note">Evaluated on held-out data for the model currently in production. Detection counts every box with confidence ≥ {gate:.2f}, matched to human boxes at overlap (IoU) ≥ {iou:.1f}, pooled over all boxes.</div>
''',
    unsafe_allow_html=True,
)

# ----- Pointer to the login-only tools -----
st.markdown("---")
st.markdown("#### Explore the data")
st.markdown(
    "The observations map, species analysis, predictions viewer, flight reports and flight videos "
    "are internal tools for project partners. Sign in from any of them to filter and download data."
)
c1, c2, c3 = st.columns(3)
with c1:
    st.page_link("pages/Observations.py", label="Observations Map", icon="🗺️")
with c2:
    st.page_link("pages/Analysis.py", label="Species Analysis", icon="📊")
with c3:
    st.page_link("pages/Image_viewer.py", label="Predictions Viewer", icon="🖼️")
