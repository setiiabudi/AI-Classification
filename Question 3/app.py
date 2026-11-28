import logging
import os

import gradio as gr
import joblib

from src.prediction import InputError, SAMPLE_VALUES, predict_class


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

logger = logging.getLogger(__name__)
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception:
    logger.exception("Gagal memuat model klasifikasi")
    model = scaler = None

CUSTOM_CSS = """
:root {
    --page: #0d2134;
    --surface: #17374a;
    --surface-raised: #203f52;
    --navy: #f0f7f8;
    --ink: #f0f7f8;
    --input-ink: #f0f7f8;
    --muted: #c5dbe2;
    --secondary: #a7c3cf;
    --line: #7ca9bb;
    --info: #203f52;
    --accent: #8fe2d3;
    --accent-ink: #102a37;
    --accent-hover: #b0ebdf;
    --error-bg: #4c303b;
    --error-ink: #ffe6db;
    --moon: #f9deae;
    --cloud: #d6e7ec;
    --space-1: 8px;
    --space-2: 16px;
    --space-3: 24px;
    --space-4: 32px;
    --radius: 14px;
    --shadow: 0 10px 26px rgba(1, 13, 25, .13);
    --focus-ring: 0 0 0 3px rgba(143, 226, 211, .3);
    --step-0: 1rem;
    --step-1: 1.25rem;
    --step-2: 1.563rem;
    --step-3: 1.953rem;
    --dur-fast: 120ms;
    --dur: 220ms;
}

html, body { min-height: 100%; background: var(--page) !important; }
body { min-height: 100dvh; }
body { margin: 0 !important; }
.gradio-container {
    width: 100% !important;
    max-width: none !important;
    min-height: 100dvh;
    margin: 0 !important;
    padding: 0 clamp(16px, 3.333vw, 48px) clamp(24px, 3.333vw, 48px) !important;
    box-sizing: border-box !important;
    background: var(--page) !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink);
}
.gradio-container :where(p, span, small, li, dt, dd, th, td) {
    color: var(--muted);
    -webkit-text-fill-color: currentColor;
    opacity: 1;
}
.gradio-container.gradio-container .contain.contain {
    width: 100% !important;
    max-width: none !important;
    box-sizing: border-box !important;
}
.gradio-container.gradio-container .main.main {
    width: 100% !important;
    max-width: none !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}
.block.weather-hero {
    margin: var(--space-3) 0 var(--space-4) !important;
    padding: 0 !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    background: var(--surface) !important;
    box-shadow: var(--shadow);
    overflow: hidden;
}
.prose.weather-hero {
    margin: 0 !important;
    border: 0 !important;
    border-radius: 0 !important;
    background: transparent !important;
    box-shadow: none;
}
.weather-header {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    min-height: 228px;
    padding: var(--space-4);
    background: linear-gradient(120deg, var(--page), var(--surface-raised));
}
.weather-eyebrow {
    color: var(--accent) !important;
    -webkit-text-fill-color: var(--accent) !important;
    font-family: "Segoe UI", sans-serif;
    font-size: .8rem;
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
}
.weather-header h1 {
    color: var(--navy) !important;
    -webkit-text-fill-color: var(--navy) !important;
    font-family: "Trebuchet MS", "Segoe UI", sans-serif;
    font-size: clamp(var(--step-2), 3vw, 2.5rem);
    letter-spacing: -.035em;
    line-height: 1.17;
    margin: var(--space-4) 0 var(--space-1);
    max-width: 580px;
    position: relative;
    z-index: 1;
}
.weather-header p {
    color: var(--muted) !important;
    -webkit-text-fill-color: var(--muted) !important;
    font-size: var(--step-0);
    line-height: 1.6;
    max-width: 600px;
    margin: 0;
    position: relative;
    z-index: 1;
}
.weather-art { position: absolute; right: var(--space-4); top: var(--space-2); width: 206px; height: 145px; }
.weather-art .moon { fill: var(--moon); }
.weather-art .cloud { fill: var(--cloud); }
.weather-art .star { fill: var(--accent); }
.section-intro { color: var(--muted) !important; }
.range-note { color: var(--secondary) !important; }
.range-note p, .section-intro p {
    color: var(--muted) !important;
    -webkit-text-fill-color: var(--muted) !important;
    opacity: 1 !important;
}
div.prose.section-intro p {
    color: var(--muted) !important;
    -webkit-text-fill-color: var(--muted) !important;
    opacity: 1 !important;
}
.gradio-container .section-intro .md h2,
.gradio-container .dashboard-card > .md h2 {
    color: var(--navy) !important;
    -webkit-text-fill-color: var(--navy) !important;
}
div.prose.range-note p {
    color: var(--muted) !important;
    -webkit-text-fill-color: var(--muted) !important;
    opacity: 1 !important;
}
.dashboard-layout { align-items: flex-start !important; gap: 24px !important; }
.section-kicker, .section-kicker p {
    color: var(--accent) !important;
    -webkit-text-fill-color: var(--accent) !important;
    font-size: .8rem !important;
    font-weight: 700;
    letter-spacing: .12em;
    margin: 0 0 var(--space-1) !important;
}
.dashboard-card {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius);
    box-shadow: none;
    padding: var(--space-3);
    min-width: 0;
    box-sizing: border-box;
}
.dashboard-card h2 { color: var(--navy) !important; margin-top: 0; margin-bottom: 6px; }
.dashboard-card .md h2 { font-family: "Trebuchet MS", "Segoe UI", sans-serif; font-size: var(--step-1); }
.section-intro { margin-bottom: var(--space-2); }
.gradio-container .dashboard-card .feature-grid {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    align-items: start !important;
    gap: var(--space-2) !important;
}
.gradio-container .dashboard-card .feature-grid > .column {
    width: auto !important;
    min-width: 0 !important;
}
.dashboard-card .wrap,
.dashboard-card .input-container,
.dashboard-card .form {
    background: transparent !important;
}
.dashboard-card .feature-grid .form > .block {
    background: transparent !important;
}
.dashboard-card label {
    color: var(--ink) !important;
    background: transparent !important;
    border: 0 !important;
    padding-left: 0 !important;
    font-weight: 600 !important;
}
.dashboard-card label span, .dashboard-card label span * {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    opacity: 1 !important;
}
.gradio-container .dashboard-card label span {
    color: var(--ink) !important;
    background: transparent !important;
    padding: 0 !important;
}
.dashboard-card :is(input, textarea) {
    min-height: 48px;
    background: var(--surface-raised) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    color: var(--input-ink) !important;
    -webkit-text-fill-color: var(--input-ink) !important;
    opacity: 1 !important;
    box-shadow: none !important;
    resize: none;
}
.dashboard-card :is(input, textarea)::placeholder {
    color: var(--secondary) !important;
    -webkit-text-fill-color: var(--secondary) !important;
    opacity: 1 !important;
}
.dashboard-card :is(input, textarea):hover { border-color: var(--accent) !important; }
.dashboard-card :is(input, textarea):focus-visible {
    border-color: var(--accent) !important;
}
.block.range-note {
    line-height: 1.6;
    font-size: .9rem;
    margin: var(--space-2) 0 var(--space-3);
    padding: var(--space-2);
    border-left: 2px solid var(--accent);
    background: var(--surface-raised) !important;
    border-radius: 0 var(--radius) var(--radius) 0;
}
.prose.range-note {
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
}
.gradio-container .dashboard-layout > .result-card {
    display: flex;
    flex-direction: column;
    align-self: flex-start !important;
    height: auto !important;
    gap: 16px;
}
.result-card h2 { margin-bottom: 0; }
.result-weather, .result-error {
    box-sizing: border-box; width: 100%; border-radius: var(--radius);
    padding: 18px 20px; border: 1px solid var(--line);
}
.result-weather { color: var(--navy) !important; background: var(--info) !important; border-color: var(--line); }
.result-weather * { color: var(--navy) !important; -webkit-text-fill-color: var(--navy) !important; opacity: 1 !important; }
.result-weather.placeholder { color: var(--muted) !important; font-size: .98rem; }
.result-weather.placeholder * { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; }
.result-error {
    color: var(--error-ink) !important;
    -webkit-text-fill-color: var(--error-ink) !important;
    background: var(--error-bg) !important;
    border-color: var(--error-ink);
    line-height: 1.6;
}
.result-error * { color: var(--error-ink) !important; -webkit-text-fill-color: var(--error-ink) !important; opacity: 1 !important; }
.result-weather h2, .result-weather h3 { margin: 0 0 8px; color: var(--navy) !important; }
.result-weather strong { display: block; font-size: 1.6rem; margin: 0 0 20px; }
.result-weather p { margin: 0; color: var(--ink) !important; font-weight: 400; line-height: 1.6; }
.result-note, .result-note p { color: var(--muted) !important; line-height: 1.5; }
footer button.show-api,
footer button.settings,
footer :where(a, span, p) {
    color: var(--muted) !important;
    -webkit-text-fill-color: var(--muted) !important;
    opacity: 1 !important;
}
:is(input, textarea) { border-radius: var(--radius) !important; }
button.primary {
    min-height: 48px !important; background: var(--accent) !important;
    border: 0 !important; border-radius: var(--radius) !important;
    color: var(--accent-ink) !important; -webkit-text-fill-color: var(--accent-ink) !important;
    opacity: 1 !important;
    font-weight: 700 !important;
    transition: background-color var(--dur-fast) ease, box-shadow var(--dur-fast) ease, transform var(--dur-fast) ease;
}
button.primary :where(span, div) { color: var(--accent-ink) !important; -webkit-text-fill-color: var(--accent-ink) !important; opacity: 1 !important; }
button.primary:hover { background: var(--accent-hover) !important; }
button.primary:active { transform: translateY(1px); }
button.primary:disabled { opacity: 1 !important; cursor: wait !important; }
button.primary[aria-busy="true"], button.primary:disabled {
    background: var(--accent-hover) !important;
    box-shadow: inset 0 0 0 1px var(--accent-ink);
}
button.secondary {
    min-height: 48px !important;
    background: var(--surface-raised) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    font-weight: 600 !important;
}
button.secondary :where(span, div) { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
button.secondary:hover { border-color: var(--accent) !important; background: var(--surface) !important; }
button.secondary:active { transform: translateY(1px); }
button:focus-visible, input:focus-visible, textarea:focus-visible {
    outline: 3px solid var(--accent) !important; outline-offset: 2px;
    box-shadow: var(--focus-ring) !important;
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        scroll-behavior: auto !important;
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .01ms !important;
    }
}
@media (max-width: 760px) {
    .dashboard-layout { width: 100% !important; }
    .weather-hero { margin: var(--space-2) 0 var(--space-3) !important; }
    .weather-header { padding: var(--space-3); }
    .weather-eyebrow { display: inline-block; max-width: 185px; line-height: 1.5; }
    .weather-header h1 { font-size: var(--step-2); margin-top: 90px; }
    .weather-art { width: 124px; height: 87px; right: var(--space-1); top: var(--space-2); }
    .dashboard-card { padding: 20px; width: 100% !important; }
    .dashboard-layout { flex-direction: column !important; gap: 16px !important; }
    .dashboard-layout.dashboard-layout > .column.column {
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
    }
    .dashboard-card.dashboard-card .feature-grid.feature-grid { grid-template-columns: minmax(0, 1fr) !important; gap: 0 !important; }
    .dashboard-card.dashboard-card .feature-grid > .column.column {
        grid-column: 1 / -1 !important;
        width: 100% !important;
        min-width: 0 !important;
    }
}
@media (max-width: 350px) {
    .weather-art { width: 96px; height: 68px; }
}
"""


HERO_HTML = """
<section class="weather-header" aria-label="Pengantar klasifikasi cuaca">
    <span class="weather-eyebrow">RUANG CUACA / KLASIFIKASI DATA</span>
    <svg class="weather-art" viewBox="0 0 206 145" aria-hidden="true" focusable="false">
        <path class="moon" d="M130 21c-20 5-32 20-32 40 0 23 17 39 40 40 10 0 20-3 27-9-8 17-26 29-48 29-29 0-51-21-51-50 0-27 25-49 52-49 4 0 8 0 12-1Z"/>
        <path class="cloud" d="M27 115c-12 0-20-8-20-18 0-11 9-19 20-19 3-18 17-30 35-30 16 0 29 10 33 25 3-2 8-3 13-3 13 0 23 10 23 22 0 13-11 23-25 23H27Z"/>
        <circle class="star" cx="36" cy="29" r="2"/>
        <circle class="star" cx="182" cy="48" r="2"/>
        <circle class="star" cx="174" cy="112" r="1.6"/>
    </svg>
    <h1>Setiap pengukuran punya pola.</h1>
    <p>Amati bagaimana model mengklasifikasikan data cuaca yang Anda masukkan. Ini bukan prakiraan cuaca.</p>
</section>
"""

EMPTY_RESULT = '<div class="result-weather placeholder">Hasil klasifikasi akan muncul di sini.</div>'


def render_prediction(*values):
    if model is None or scaler is None:
        return (
            '<div class="result-error" role="alert">Model belum tersedia. '
            'Silakan coba lagi nanti.</div>'
        )
    try:
        label, explanation = predict_class(values, model, scaler)
    except InputError as exc:
        return f'<div class="result-error" role="alert">{exc}</div>'
    except Exception:
        logger.exception("Prediksi gagal")
        return (
            '<div class="result-error" role="alert">Klasifikasi belum dapat '
            'dilakukan. Silakan coba lagi.</div>'
        )
    return (
        '<div class="result-weather" role="status">'
        '<h2>Hasil:</h2>'
        f'<strong>kelas {label}</strong>'
        '<h3>penjelasan :</h3>'
        f'<p>{explanation}</p></div>'
    )


def fill_example():
    return (*SAMPLE_VALUES, EMPTY_RESULT)


with gr.Blocks(title="Klasifikasi Data Cuaca") as app:
    gr.HTML(HERO_HTML, elem_classes="weather-hero")

    with gr.Row(equal_height=False, elem_classes="dashboard-layout"):
        with gr.Column(scale=11, elem_classes="dashboard-card"):
            gr.Markdown("01 / PENGUKURAN", elem_classes="section-kicker")
            gr.Markdown(
                "## Masukkan data pengukuran\n\nIsi tujuh nilai berikut atau gunakan contoh data.",
                elem_classes="section-intro",
            )
            with gr.Row(elem_classes="feature-grid"):
                with gr.Column():
                    pressure = gr.Textbox(label="Tekanan udara", value="")
                    global_radiation = gr.Textbox(label="Radiasi matahari", value="")
                    temp_mean = gr.Textbox(label="Suhu rata-rata (°C)", value="")
                    temp_min = gr.Textbox(label="Suhu minimum (°C)", value="")
                with gr.Column():
                    temp_max = gr.Textbox(label="Suhu maksimum (°C)", value="")
                    wind_speed = gr.Textbox(label="Kecepatan angin", value="")
                    wind_bearing = gr.Textbox(label="Arah angin (°)", value="")

            gr.Markdown(
                "Rentang pada dataset sebagai panduan: tekanan udara 971,5–1015; radiasi 0,03–3,60; "
                "suhu rata-rata −11,1–28,6 °C; suhu minimum −16–22 °C; suhu maksimum "
                "−8,5–37 °C; kecepatan angin 0–47,53; arah angin 0–359°. "
                "Rentang ini bukan batas keras model.",
                elem_classes="range-note",
            )
            example_button = gr.Button("Isi contoh data", variant="secondary")
            predict_button = gr.Button("Klasifikasikan", variant="primary", size="lg")

        with gr.Column(scale=9, elem_classes=["dashboard-card", "result-card"]):
            gr.Markdown("02 / HASIL MODEL", elem_classes="section-kicker")
            gr.Markdown("## Hasil klasifikasi")
            prediction_output = gr.HTML(EMPTY_RESULT, label="Hasil klasifikasi")
            gr.Markdown(
                "Kelas 0–3 adalah kode kategori pada dataset. Dataset tidak memberikan "
                "arti kondisi cuaca untuk tiap kelas.",
                elem_classes="result-note",
            )

    inputs = [
        pressure, global_radiation, temp_mean, temp_min, temp_max,
        wind_speed, wind_bearing,
    ]
    example_button.click(
        fill_example, inputs=[], outputs=[*inputs, prediction_output], queue=False
    )
    for field in inputs:
        field.change(
            lambda: EMPTY_RESULT, inputs=[], outputs=prediction_output, queue=False
        )
    predict_button.click(
        render_prediction, inputs=inputs, outputs=prediction_output,
        trigger_mode="once",
    )


if __name__ == "__main__":
    app.launch(css=CUSTOM_CSS, theme=gr.themes.Soft(), footer_links=[])
