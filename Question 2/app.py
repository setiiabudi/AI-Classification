
import gradio as gr
import joblib
import pandas as pd

from pathlib import Path


# ==================================================
# 1. PROJECT DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

UNSUPERVISED_OUTPUT_DIR = BASE_DIR / "outputs" / "unsupervised"


# ==================================================
# 2. LOAD TRAINED MODELS
# ==================================================

# Supervised models
perceptron_model = joblib.load(
    MODEL_DIR / "perceptron_model.pkl"
)

knn_model = joblib.load(
    MODEL_DIR / "knn_model.pkl"
)

# Unsupervised models
kmeans_scaler = joblib.load(
    MODEL_DIR / "kmeans_scaler.pkl"
)

kmeans_models = {
    3: joblib.load(MODEL_DIR / "kmeans_k3.pkl"),
    4: joblib.load(MODEL_DIR / "kmeans_k4.pkl"),
    5: joblib.load(MODEL_DIR / "kmeans_k5.pkl")
}


# ==================================================
# 3. STUDENT GRADUATION PREDICTION
# ==================================================

def predict_status(
    jam_belajar,
    kehadiran,
    tugas_selesai,
    model_name
):

    if None in [
        jam_belajar,
        kehadiran,
        tugas_selesai
    ]:
        return "Please complete all input fields."

    if jam_belajar < 0 or tugas_selesai < 0:
        return "Study hours and assignments cannot be negative."

    if not 0 <= kehadiran <= 100:
        return "Attendance must be between 0 and 100."

    input_data = pd.DataFrame(
        [[jam_belajar, kehadiran, tugas_selesai]],
        columns=["JamBelajar", "Kehadiran", "TugasSelesai"]
    )

    # Select model
    if model_name == "Perceptron":
        model = perceptron_model
    else:
        model = knn_model

    # Make prediction
    prediction = model.predict(input_data)[0]

    return f"Predicted Graduation Status: {prediction}"


# ==================================================
# 4. CUSTOMER SEGMENTATION PREDICTION
# ==================================================

def predict_customer_cluster(age, spending, k):

    if age is None or spending is None:
        return (
            "Please complete all input fields.",
            None,
            None,
            "No evaluation data available."
        )

    if age < 0 or spending < 0:
        return (
            "Age and monthly spending cannot be negative.",
            None,
            None,
            "No evaluation data available."
        )

    k = int(k)

    # Prepare customer input
    input_data = pd.DataFrame(
        [[age, spending]],
        columns=[
            "Umur",
            "Pembelian_per_bulan"
        ]
    )

    # Scale input using the original scaler
    input_scaled = kmeans_scaler.transform(input_data)

    # Predict cluster
    model = kmeans_models[k]

    cluster = model.predict(input_scaled)[0]

    prediction = (
        f"Customer belongs to Cluster {cluster}"
    )

    # Load cluster summary
    summary_path = (
        UNSUPERVISED_OUTPUT_DIR /
        f"cluster_detail_k{k}.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Cluster summary not found: {summary_path}"
        )

    summary_df = pd.read_csv(summary_path)

    # Load evaluation results
    evaluation_path = (
        UNSUPERVISED_OUTPUT_DIR /
        "kmeans_evaluation.csv"
    )

    if not evaluation_path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {evaluation_path}"
        )

    evaluation_df = pd.read_csv(evaluation_path)

    score_row = evaluation_df[
        evaluation_df["K"] == k
    ].iloc[0]

    score_text = (
        f"Silhouette Score: "
        f"{score_row['Silhouette Score']:.4f}\n"
        f"Inertia: {score_row['Inertia']:.4f}"
    )

    # Load cluster visualization
    visualization_path = (
        UNSUPERVISED_OUTPUT_DIR /
        f"kmeans_k{k}_visualization.png"
    )

    if not visualization_path.exists():
        raise FileNotFoundError(
            f"Visualization not found: {visualization_path}"
        )

    return (
        prediction,
        summary_df,
        str(visualization_path),
        score_text
    )


def format_cluster_summary(source):
    """Format a copy for display; leave the experiment CSV untouched."""
    display = source.rename(columns={
        "Total": "Customers",
        "Umur_mean": "Mean Age (years)",
        "Umur_min": "Youngest Age",
        "Umur_max": "Oldest Age",
        "Pembelian_mean": "Mean Spending (Rp)",
        "Pembelian_min": "Spending Min (Rp)",
        "Pembelian_max": "Spending Max (Rp)",
    }).copy()
    display["Mean Age (years)"] = display["Mean Age (years)"].map(lambda age: f"{age:.1f}")
    for column in ("Mean Spending (Rp)", "Spending Min (Rp)", "Spending Max (Rp)"):
        display[column] = display[column].map(lambda amount: f"Rp{round(amount):,}".replace(",", "."))
    return display


def predict_customer_for_ui(age, spending, k):
    """Preserve the original prediction and reveal display-only results."""
    prediction, summary, image, evaluation = predict_customer_cluster(age, spending, k)
    if summary is None:
        return (
            prediction, gr.update(value=None, visible=False),
            gr.update(value=None, visible=False), evaluation,
            gr.update(visible=True),
        )
    return (
        prediction,
        gr.update(value=format_cluster_summary(summary), visible=True),
        gr.update(value=image, visible=True),
        evaluation,
        gr.update(visible=False),
    )


def slider_position(value, minimum, maximum):
    """Keep a slider in range without changing the value typed in its number box."""
    if value is None:
        return gr.skip()
    return max(minimum, min(maximum, value))


def link_number_and_slider(number, slider, maximum):
    number.input(
        fn=lambda value: slider_position(value, 0, maximum),
        inputs=number, outputs=slider, queue=False, show_progress="hidden",
    )
    slider.input(
        fn=lambda value: value,
        inputs=slider, outputs=number, queue=False, show_progress="hidden",
    )


# ==================================================
# 6. DASHBOARD CONFIGURATION
# ==================================================

CUSTOM_CSS = """
.gradio-container {
    box-sizing: border-box !important;
    width: min(100vw, 1200px) !important;
    min-width: 0 !important;
    max-width: 1200px !important;
    margin: auto !important;
}

.responsive-table,
.responsive-table .table-container,
.responsive-table .table-wrap {
    min-width: 0 !important;
    max-width: 100% !important;
}

.responsive-table .table-wrap,
.responsive-table .virtual-table-viewport {
    overflow-x: auto !important;
}

.responsive-table .virtual-table-viewport {
    max-width: 100% !important;
}

.dashboard-title {
    text-align: center;
    margin-bottom: 5px;
}

.dashboard-subtitle {
    text-align: center;
    color: gray;
}

@media (max-width: 640px) {
    .stack-on-mobile { flex-direction: column !important; flex-wrap: nowrap !important; }
    .stack-on-mobile > .column { flex: 0 0 auto !important; width: 100% !important; min-width: 0 !important; }
    img { max-width: 100% !important; height: auto !important; }
}

:root {
    --page: #f4f7fc; --surface: #ffffff; --surface-tint: #f1f6fd; --surface-highlight: #fafcff;
    --ink: #142a4d; --body: #354a65; --muted: #526781; --line: #d6e1ee;
    --accent: #1e56c8; --accent-hover: #1746aa; --accent-soft: #eaf2ff; --accent-ink: #ffffff;
    --control-line: #7c91aa; --panel-line: #d9e6f5; --focus-ring: rgba(30,86,200,.18);
    --font-display: "Aptos Display","Segoe UI Variable Display","Segoe UI",sans-serif;
    --font-body: "Aptos","Segoe UI Variable","Segoe UI",sans-serif;
    --space-xs: 8px; --space-s: 12px; --space-m: 16px; --space-l: 24px; --space-xl: 32px;
    --card-radius: 18px; --control-radius: 11px;
    --shadow-soft: 0 18px 48px rgba(20,42,77,.065);
    --shadow-contact: 0 2px 8px rgba(20,42,77,.055);
    --body-background-fill: var(--page); --body-text-color: var(--body);
    --block-background-fill: var(--surface); --block-border-color: var(--line);
    --input-background-fill: var(--surface); --input-border-color: var(--control-line);
    --input-placeholder-color: var(--muted); --button-primary-background-fill: var(--accent);
    --button-primary-background-fill-hover: var(--accent-hover); --button-primary-text-color: var(--accent-ink);
}
html, body, #root, .gradio-container, .gradio-container main,
.gradio-container .wrap, .gradio-container .contain,
.gradio-container > .main.fillable.app {
    box-sizing: border-box !important; width: 100% !important; max-width: none !important;
    min-width: 0 !important; background: var(--page) !important; color: var(--body) !important;
}
html, body { min-height: 100vh !important; min-height: 100dvh !important; }
.gradio-container, .gradio-container .wrap, .gradio-container > .main.fillable.app { margin: 0 !important; padding: 0 !important; }
.gradio-container footer, .gradio-container .footer { display: none !important; }
.page-shell {
    --primary-100: var(--accent-soft); --primary-500: var(--accent); --primary-600: var(--accent-hover);
    --color-accent: var(--accent); --block-label-text-color: var(--accent);
    --block-label-background-fill: var(--accent-soft);
    --button-primary-border-color: var(--accent); --button-primary-border-color-hover: var(--accent-hover);
    box-sizing: border-box !important; width: 100% !important; min-height: 100dvh !important;
    padding: clamp(24px,4.4vw,68px) clamp(22px,5.2vw,88px) 48px !important;
    background: radial-gradient(ellipse at 88% 0%,rgba(225,236,252,.55),transparent 38%),var(--page) !important;
    color: var(--body) !important; font-family: var(--font-body) !important;
}
.page-shell * { font-family: var(--font-body); }
.product-header { display:flex; align-items:center; justify-content:space-between; gap:var(--space-l); padding:0 0 var(--space-xl); border-bottom:1px solid var(--line); }
.brand-lockup { display:flex; align-items:center; gap:var(--space-m); min-width:0; }
.brand-mark { display:grid; place-items:center; width:50px; height:50px; flex:0 0 50px; border-radius:16px; color:var(--accent-ink); background:linear-gradient(145deg,var(--accent),var(--accent-hover)); box-shadow:0 8px 20px rgba(30,86,200,.16); }
.brand-mark svg { width:25px; height:25px; }
.brand-kicker,.panel-kicker { margin:0 0 6px; color:var(--muted); font-size:11px; font-weight:700; letter-spacing:.13em; line-height:1.3; text-transform:uppercase; }
.brand-copy h1 { margin:0; color:var(--ink); font-family:var(--font-display); font-size:clamp(26px,2.3vw,34px); font-weight:700; letter-spacing:-.04em; line-height:1.12; text-wrap:balance; }
.brand-description { margin:var(--space-xs) 0 0; color:var(--muted); font-size:15px; line-height:1.55; }
.header-status { flex:0 0 auto; padding:10px 15px; border:1px solid var(--line); border-radius:999px; background:var(--surface); color:var(--muted); font-size:12px; font-weight:650; letter-spacing:.03em; }
.workspace-tabs { margin-top:28px !important; }
.workspace-tabs > .tab-nav { gap:8px !important; border:0 !important; background:transparent !important; }
.workspace-tabs .tab-nav button,
.workspace-tabs [role="tab"] { min-height:46px; border:1px solid var(--line) !important; border-radius:999px !important; background:var(--surface) !important; color:var(--body) !important; opacity:1 !important; font-weight:650 !important; }
.workspace-tabs .tab-nav button:hover,
.workspace-tabs [role="tab"]:hover { border-color:var(--accent) !important; background:var(--accent-soft) !important; color:var(--ink) !important; }
.workspace-tabs .tab-nav button.selected,
.workspace-tabs [role="tab"][aria-selected="true"] { border-color:var(--accent) !important; background:var(--accent) !important; color:var(--accent-ink) !important; }
.workspace-tabs .tab-nav button.selected span,
.workspace-tabs [role="tab"][aria-selected="true"] span { color:var(--accent-ink) !important; }
.workspace-tabs > .tabitem { padding:4px 0 0 !important; border:0 !important; background:transparent !important; }
.section-heading { margin:28px 0 22px; }
.section-heading .panel-kicker { margin-bottom:9px; color:var(--accent); }
.section-heading h2 { margin:0; color:var(--ink); font-family:var(--font-display); font-size:clamp(24px,2vw,30px); font-weight:700; letter-spacing:-.035em; line-height:1.2; text-wrap:balance; }
.section-heading p:last-child { margin:9px 0 0; color:var(--muted); font-size:15px; line-height:1.55; }
.workspace-grid { display:grid !important; grid-template-columns:minmax(0,1fr) minmax(0,1fr) !important; gap:clamp(22px,2.8vw,42px) !important; align-items:start !important; width:100% !important; margin:0 !important; }
.workspace-grid > .output-panel { align-self:start !important; height:fit-content !important; flex-grow:0 !important; }
.input-panel,.output-panel { box-sizing:border-box !important; width:100% !important; min-width:0 !important; border-radius:var(--card-radius) !important; }
.input-panel { padding:clamp(26px,3vw,44px) !important; border:1px solid var(--line) !important; background:var(--surface) !important; box-shadow:var(--shadow-soft) !important; }
.output-panel { position:relative; overflow:hidden; padding:clamp(28px,3.2vw,48px) !important; border:1px solid var(--panel-line) !important; background:linear-gradient(155deg,var(--surface-highlight) 0%,var(--surface-tint) 100%) !important; }
.supervised-output-panel { padding:clamp(26px,3vw,44px) !important; justify-content:flex-start !important; align-content:flex-start !important; gap:0 !important; }
.supervised-output-panel > .block { flex:0 0 auto !important; }
.panel-heading { position:relative; z-index:1; margin-bottom:26px; }
.supervised-output-panel .panel-heading { margin-bottom:10px; }
.supervised-output-panel .panel-heading p:last-child { margin-top:6px; }
.panel-kicker { color:var(--accent); margin-bottom:9px; }
.panel-heading h3 { margin:0; color:var(--ink); font-family:var(--font-display); font-size:clamp(22px,1.8vw,27px); font-weight:700; letter-spacing:-.035em; line-height:1.2; text-wrap:balance; }
.panel-heading p:last-child { margin:9px 0 0; color:var(--muted); font-size:15px; line-height:1.55; }
.input-panel .block,.output-panel .block,.input-panel .form,.output-panel .form,.input-panel .input-container,.output-panel .input-container { width:100% !important; max-width:100% !important; min-width:0 !important; background:transparent !important; color:var(--body) !important; }
.input-panel label,.output-panel label { margin-bottom:var(--space-xs) !important; padding:0 !important; border:0 !important; background:transparent !important; color:var(--ink) !important; font-size:14px !important; font-weight:650 !important; }
.input-panel label span,.output-panel label span { padding:0 !important; background:transparent !important; color:var(--ink) !important; }
.input-panel input:not([type="range"]),.output-panel input:not([type="range"]),.input-panel textarea,.output-panel textarea,.input-panel select,.output-panel select { box-sizing:border-box !important; width:100% !important; min-height:48px; color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; background:var(--surface) !important; border:1px solid var(--control-line) !important; border-radius:var(--control-radius) !important; box-shadow:var(--shadow-contact) !important; opacity:1 !important; font-size:15px !important; font-variant-numeric:tabular-nums; }
.input-panel input[type="range"] { accent-color:var(--accent) !important; }
.input-panel .value-slider { --slider-color:var(--accent); margin-top:-16px !important; margin-bottom:10px !important; padding-top:6px !important; }
.input-panel .value-slider .tab-like-container { display:none !important; }
.input-panel .value-slider .wrap,.input-panel .plain-select .wrap { background:transparent !important; }
.input-panel .value-slider .min_value,.input-panel .value-slider .max_value { color:var(--muted) !important; font-variant-numeric:tabular-nums; }
.input-panel .plain-select [data-testid="block-info"] { padding:0 !important; background:transparent !important; color:var(--ink) !important; }
.input-panel input::placeholder,.output-panel input::placeholder { color:var(--muted) !important; -webkit-text-fill-color:var(--muted) !important; opacity:1 !important; }
.input-panel input:not([type="range"]):focus,.input-panel textarea:focus,.input-panel select:focus { border-color:var(--accent) !important; box-shadow:0 0 0 4px var(--focus-ring) !important; }
.input-panel button.primary { box-sizing:border-box !important; width:100% !important; min-height:54px !important; margin-top:12px !important; border:0 !important; border-radius:var(--control-radius) !important; background:var(--accent) !important; color:var(--accent-ink) !important; font-size:15px !important; font-weight:680 !important; box-shadow:0 8px 20px rgba(30,86,200,.16) !important; transition:background-color 160ms ease,box-shadow 160ms ease,transform 160ms ease; }
.input-panel button.primary:hover { background:var(--accent-hover) !important; box-shadow:0 10px 22px rgba(30,86,200,.2) !important; transform:translateY(-1px); }
.input-panel button.primary:active { transform:translateY(0); }
.input-panel button.primary:disabled,.input-panel button.primary[aria-busy="true"] { cursor:progress !important; background:var(--muted) !important; box-shadow:none !important; transform:none; }
.page-shell button:focus-visible,.page-shell input:focus-visible,.page-shell select:focus-visible { outline:3px solid var(--accent) !important; outline-offset:3px; }
.result-box { min-height:128px; padding:var(--space-l); border:1px solid var(--panel-line); border-radius:var(--control-radius); background:var(--surface); color:var(--ink); font-size:19px; font-weight:650; line-height:1.5; }
.output-panel .result-box textarea { min-height:120px !important; height:auto !important; padding:18px !important; border:0 !important; background:transparent !important; box-shadow:none !important; resize:none !important; font-size:19px !important; font-weight:650 !important; line-height:1.5 !important; }
.supervised-output-panel .result-box { min-height:0; padding:0; border:0; border-radius:0; background:transparent; }
.supervised-output-panel .result-box textarea { min-height:80px !important; height:80px !important; padding:var(--space-s) var(--space-m) !important; border:1px solid var(--panel-line) !important; border-radius:var(--control-radius) !important; background:var(--surface) !important; box-shadow:var(--shadow-contact) !important; font-size:18px !important; }
.supervised-output-panel .result-box label { margin-bottom:6px !important; }
.customer-output-panel { justify-content:flex-start !important; align-content:flex-start !important; gap:12px !important; }
.customer-output-panel > .block { flex:0 0 auto !important; }
.customer-output-panel .panel-heading { margin-bottom:0; }
.customer-output-panel .panel-heading p:last-child { margin-top:6px; }
.customer-output-panel .cluster-result { min-height:0; padding:4px var(--space-s); overflow:hidden !important; border:1px solid var(--panel-line) !important; border-radius:var(--control-radius) !important; background:var(--surface) !important; box-shadow:var(--shadow-contact); }
.customer-output-panel .cluster-result label { gap:4px !important; margin-bottom:0 !important; }
.customer-output-panel .cluster-result textarea { min-height:48px !important; height:48px !important; padding:6px 10px !important; border:0 !important; background:transparent !important; box-shadow:none !important; resize:none !important; font-size:18px !important; font-weight:650 !important; }
.customer-output-panel .secondary-output label { margin-bottom:4px !important; }
.customer-output-panel .secondary-output textarea { min-height:64px !important; height:64px !important; padding:var(--space-xs) var(--space-s) !important; border:1px solid var(--panel-line) !important; background:var(--surface) !important; line-height:1.45 !important; resize:none !important; }
.responsive-table,.responsive-table .table-container,.responsive-table .table-wrap { box-sizing:border-box !important; min-width:0 !important; max-width:100% !important; }
.responsive-table .table-wrap,.responsive-table .virtual-table-viewport { max-width:100% !important; overflow-x:auto !important; }
.output-panel img { max-width:100% !important; height:auto !important; }
.helper-copy { margin:0 0 20px; color:var(--muted); font-size:14px; line-height:1.6; }
@media (max-width:900px) { .page-shell { padding:30px 28px 36px !important; } .workspace-grid { gap:20px !important; } .input-panel,.output-panel { padding:26px !important; } }
@media (max-width:700px) {
    .page-shell { padding:24px 18px 32px !important; }
    .product-header { align-items:flex-start; padding-bottom:23px; }
    .brand-lockup { gap:12px; }
    .brand-mark { width:43px; height:43px; flex-basis:43px; border-radius:14px; }
    .brand-mark svg { width:22px; height:22px; }
    .brand-copy h1 { font-size:25px; }
    .brand-description { max-width:280px; font-size:14px; }
    .header-status { display:none; }
    .workspace-tabs { margin-top:20px !important; }
    .workspace-tabs > .tab-nav { display:grid !important; grid-template-columns:1fr 1fr !important; }
    .workspace-tabs .tab-nav button,.workspace-tabs [role="tab"] { min-width:0 !important; padding:9px 8px !important; white-space:normal !important; font-size:13px !important; }
    .workspace-grid { grid-template-columns:minmax(0,1fr) !important; gap:18px !important; }
    .input-panel,.output-panel { padding:23px !important; }
    .section-heading { margin:23px 0 18px; }
}
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto !important; transition-duration:.01ms !important; } }
"""


# ==================================================
# 7. MAIN DASHBOARD
# ==================================================

with gr.Blocks(title="Question 2 | Learning Analytics") as demo:
    with gr.Column(elem_classes="page-shell", variant="default"):
        gr.HTML("""<header class="product-header"><div class="brand-lockup"><div class="brand-mark" aria-hidden="true"><svg viewBox="0 0 28 28" fill="none"><path d="M4 20V9m7 11V5m7 15v-8m6 8V8" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/><path d="M2.5 23.5h23" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></div><div class="brand-copy"><p class="brand-kicker">LEARNING ANALYTICS</p><h1>Student &amp; Customer Analytics</h1><p class="brand-description">Student graduation prediction and customer segmentation.</p></div></div><div class="header-status">SUPERVISED &amp; UNSUPERVISED</div></header>""")

        with gr.Tabs(elem_classes="workspace-tabs"):
            with gr.Tab("Supervised Learning"):
                gr.HTML('<section class="section-heading"><p class="panel-kicker">01 / STUDENT OUTCOMES</p><h2>Graduation prediction</h2><p>Enter student details and choose a trained model to predict graduation status.</p></section>')
                with gr.Row(equal_height=False, elem_classes="workspace-grid"):
                    with gr.Column(elem_classes="input-panel", variant="default"):
                        gr.HTML('<div class="panel-heading"><p class="panel-kicker">INPUT</p><h3>Student information</h3><p>Provide the three features used by the prediction model.</p></div>')
                        jam_belajar = gr.Number(label="Study hours", value=5, precision=0)
                        jam_slider = gr.Slider(minimum=0, maximum=24, step=1, label="Adjust study hours", show_label=False, value=5, elem_classes="value-slider")
                        link_number_and_slider(jam_belajar, jam_slider, 24)
                        kehadiran = gr.Number(label="Attendance (%)", value=80)
                        kehadiran_slider = gr.Slider(minimum=0, maximum=100, step=1, label="Adjust attendance", show_label=False, value=80, elem_classes="value-slider")
                        link_number_and_slider(kehadiran, kehadiran_slider, 100)
                        tugas_selesai = gr.Number(label="Completed assignments", value=5, precision=0)
                        tugas_slider = gr.Slider(minimum=0, maximum=20, step=1, label="Adjust completed assignments", show_label=False, value=5, elem_classes="value-slider")
                        link_number_and_slider(tugas_selesai, tugas_slider, 20)
                        model_name = gr.Dropdown(choices=["Perceptron", "KNN"], value="KNN", label="Prediction model", elem_classes="plain-select")
                        predict_button = gr.Button("Predict graduation status", variant="primary", size="lg")
                    with gr.Column(elem_classes=["output-panel", "supervised-output-panel"], variant="default"):
                        gr.HTML('<div class="panel-heading"><p class="panel-kicker">OUTPUT</p><h3>Prediction result</h3><p>The predicted graduation status will appear here.</p></div>')
                        prediction_output = gr.Textbox(label="Prediction result", placeholder="Your result will appear here after prediction.", interactive=False, lines=3, elem_classes="result-box")
                predict_button.click(fn=predict_status, inputs=[jam_belajar, kehadiran, tugas_selesai, model_name], outputs=prediction_output)

            with gr.Tab("Unsupervised Learning"):
                gr.HTML('<section class="section-heading"><p class="panel-kicker">02 / CUSTOMER INSIGHTS</p><h2>Customer segmentation</h2><p>Explore customer groups using age and monthly spending with the existing K-Means models.</p></section>')
                gr.Markdown("**Dataset: 1,000 customers — 900 original lecturer records + 100 transparently generated synthetic records.** Cluster details show original and synthetic counts separately.", elem_classes="helper-copy")
                with gr.Row(equal_height=False, elem_classes="workspace-grid"):
                    with gr.Column(elem_classes="input-panel", variant="default"):
                        gr.HTML('<div class="panel-heading"><p class="panel-kicker">INPUT</p><h3>Customer information</h3><p>Enter customer features and select the cluster count to use.</p></div>')
                        customer_age = gr.Number(label="Customer age", value=30, precision=0)
                        age_slider = gr.Slider(minimum=0, maximum=100, step=1, label="Adjust customer age", show_label=False, value=30, elem_classes="value-slider")
                        link_number_and_slider(customer_age, age_slider, 100)
                        customer_spending = gr.Number(label="Monthly spending (Rp)", value=500000)
                        spending_slider = gr.Slider(minimum=0, maximum=2000000, step=1000, label="Adjust monthly spending", show_label=False, value=500000, elem_classes="value-slider")
                        link_number_and_slider(customer_spending, spending_slider, 2000000)
                        selected_k = gr.Dropdown(choices=["3", "4", "5"], value="3", label="Number of clusters (K)", elem_classes="plain-select")
                        cluster_button = gr.Button("Analyze customer", variant="primary", size="lg")
                    with gr.Column(elem_classes=["output-panel", "customer-output-panel"], variant="default"):
                        gr.HTML('<div class="panel-heading"><p class="panel-kicker">OUTPUT</p><h3>Clustering result</h3><p>Cluster assignment and experiment context appear here.</p></div>')
                        cluster_output = gr.Textbox(label="Customer cluster", placeholder="Your cluster will appear here after analysis.", interactive=False, lines=2, elem_classes=["result-box", "cluster-result"])
                        evaluation_output = gr.Textbox(label="Clustering evaluation", placeholder="Silhouette score and inertia will appear here.", interactive=False, lines=2, elem_classes="secondary-output")
                gr.HTML('<section class="section-heading"><p class="panel-kicker">RESULT DETAILS</p><h2>Cluster characteristics</h2><p>Review the cluster summary and the saved experiment visualization.</p></section>')
                cluster_hint = gr.Markdown("Choose K and press **Analyze customer** to display the cluster table and visualization.")
                cluster_summary_output = gr.Dataframe(label="Customer cluster summary", interactive=False, visible=False, elem_id="cluster-summary", elem_classes="responsive-table")
                cluster_visualization_output = gr.Image(label="K-Means visualization", visible=False)
                cluster_button.click(fn=predict_customer_for_ui, inputs=[customer_age, customer_spending, selected_k], outputs=[cluster_output, cluster_summary_output, cluster_visualization_output, evaluation_output, cluster_hint])


# ==================================================
# 8. LAUNCH APPLICATION
# ==================================================

if __name__ == "__main__":

    demo.launch(theme=gr.themes.Soft(), css=CUSTOM_CSS)
