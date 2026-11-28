"""Gradio interface for the local bilingual SMS spam classifier."""

import json
import logging
from pathlib import Path

import gradio as gr

from src.bilingual_predict import load_models, predict_message as predict_bilingual_message
from ui_translations import TRANSLATIONS, normalize_ui_language


logger = logging.getLogger(__name__)
CUSTOM_CSS = (Path(__file__).resolve().parent / "assets" / "app.css").read_text(encoding="utf-8")

EMPTY_ICON = '<svg viewBox="0 0 32 32" fill="none"><path d="M6 8a4 4 0 0 1 4-4h12a4 4 0 0 1 4 4v10a4 4 0 0 1-4 4h-7l-6 5v-5a4 4 0 0 1-3-4V8Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M11 11h10m-10 5h7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>'


def copy_for(ui_language):
    return TRANSLATIONS[normalize_ui_language(ui_language)]


def render_empty(ui_language="id"):
    words = copy_for(ui_language)
    return (
        '<div class="empty-state" role="status">'
        f'<div class="empty-illustration" aria-hidden="true">{EMPTY_ICON}</div>'
        f'<h3>{words["empty_title"]}</h3><p>{words["empty_description"]}</p></div>'
    )


def render_loading(ui_language="id"):
    words = copy_for(ui_language)
    return (
        '<div class="loading-state" role="status" aria-live="polite">'
        '<span class="loading-spinner" aria-hidden="true"></span>'
        f'<h3>{words["loading_title"]}</h3><p>{words["loading_description"]}</p></div>'
    )


COUNTER_COPY = {
    language: {"unit": copy_for(language)["counter_unit"],
               "over": copy_for(language)["counter_over"],
               "empty": render_empty(language)}
    for language in TRANSLATIONS
}
COUNTER_JS = """
(message, uiLanguage) => {
  const copy = __COUNTER_COPY__[uiLanguage === 'en' ? 'en' : 'id'];
  const length = Array.from(message || '').length;
  const formatted = new Intl.NumberFormat(uiLanguage === 'en' ? 'en-US' : 'id-ID').format(length);
  const maximum = uiLanguage === 'en' ? '2,000' : '2.000';
  const count = length > 2000
    ? `<span class="counter-over">${formatted} / ${maximum} ${copy.unit} · ${copy.over}</span>`
    : `<span>${formatted} / ${maximum} ${copy.unit}</span>`;
  return [count, copy.empty, {kind: 'empty'}];
}
""".replace("__COUNTER_COPY__", json.dumps(COUNTER_COPY, ensure_ascii=False))


def character_count(message, ui_language="id"):
    length = len(message) if isinstance(message, str) else 0
    words = copy_for(ui_language)
    is_english = normalize_ui_language(ui_language) == "en"
    label = f"{length:,}" if is_english else f"{length:,}".replace(",", ".")
    maximum = "2,000" if is_english else "2.000"
    if length > 2000:
        return f'<span class="counter-over">{label} / {maximum} {words["counter_unit"]} · {words["counter_over"]}</span>'
    return f'<span>{label} / {maximum} {words["counter_unit"]}</span>'


def begin_check(ui_language="id"):
    return render_loading(ui_language), {"kind": "loading"}, gr.update(interactive=False)


def classify_message(message, sms_language):
    if sms_language not in ("id", "en"):
        return {"kind": "error", "code": "error_invalid_language"}
    if not isinstance(message, str) or not message.strip():
        return {"kind": "error", "code": "error_empty"}
    if len(message) > 2000:
        return {"kind": "error", "code": "error_too_long"}
    try:
        return {"kind": "prediction", "result": predict_bilingual_message(message, sms_language)}
    except Exception as exc:
        logger.error("Prediction unavailable: %s", type(exc).__name__)
        return {"kind": "error", "code": "error_unavailable"}


def finish_check(state, ui_language):
    return render_state(state, ui_language), gr.update(interactive=True)


def render_result(result, ui_language="id"):
    words = copy_for(ui_language)
    if result["label"] == "ham":
        return (
            '<div class="result-state ham" role="status">'
            f'<span class="result-badge"><span class="badge-text">{words["ham_badge"]}</span></span>'
            f'<h3 class="result-headline">{words["ham_title"]}</h3>'
            f'<p class="result-description">{words["ham_description"]}</p></div>'
        )
    subtype = result.get("detail") if result.get("detail") in ("promo", "penipuan") else "unknown"
    prefix = {"promo": "promo", "penipuan": "fraud", "unknown": "unknown"}[subtype]
    return (
        '<div class="result-state spam" role="status">'
        f'<span class="result-badge"><span class="badge-text">{words["spam_badge"]}</span></span>'
        f'<h3 class="result-headline">{words["spam_title"]}</h3>'
        f'<p class="result-description">{words["spam_description"]}</p>'
        f'<div class="result-detail"><strong>{words[f"detail_{prefix}_title"]}</strong>'
        f'{words[f"detail_{prefix}_description"]}</div></div>'
    )


def render_error(code, ui_language="id"):
    words = copy_for(ui_language)
    if code not in ("error_invalid_language", "error_empty", "error_too_long", "error_unavailable"):
        code = "error_unavailable"
    return (
        '<div class="result-state error" role="alert">'
        f'<span class="result-badge"><span class="badge-text">{words["error_badge"]}</span></span>'
        f'<h3 class="result-headline">{words["error_title"]}</h3>'
        f'<p class="result-description">{words[code]}</p></div>'
    )


def render_state(state, ui_language="id"):
    if not isinstance(state, dict):
        return render_empty(ui_language)
    if state.get("kind") == "prediction":
        return render_result(state["result"], ui_language)
    if state.get("kind") == "loading":
        return render_loading(ui_language)
    if state.get("kind") == "error":
        return render_error(state.get("code"), ui_language)
    return render_empty(ui_language)


def detect_spam(message, language, ui_language="id"):
    return render_state(classify_message(message, language), ui_language)


def check_model_ready():
    try:
        load_models()
    except Exception as exc:
        logger.warning("Model unavailable at startup: %s", type(exc).__name__)
        return False
    return True


MODEL_READY = check_model_ready()


def model_status(ui_language="id"):
    words = copy_for(ui_language)
    status = "model_ready" if MODEL_READY else "model_unavailable"
    modifier = "" if MODEL_READY else " unavailable"
    return f'<span class="header-status{modifier}"><span class="status-dot"></span>{words[status]}</span>'


def render_header(ui_language="id"):
    words = copy_for(ui_language)
    return (
        '<header class="product-header"><div class="brand-lockup">'
        '<div class="brand-mark" aria-hidden="true">'
        '<svg viewBox="0 0 28 28" fill="none"><path d="M5 7.5A3.5 3.5 0 0 1 8.5 4h11A3.5 3.5 0 0 1 23 7.5v8a3.5 3.5 0 0 1-3.5 3.5H14l-6 4v-4A3.5 3.5 0 0 1 5 15.5v-8Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M10 10h8m-8 4h6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>'
        '</div><div class="brand-copy">'
        f'<p class="brand-kicker">{words["app_kicker"]}</p>'
        f'<h1>{words["app_title"]}</h1>'
        f'<p class="brand-description">{words["app_description"]}</p>'
        '</div></div></header>'
    )


def render_panel_heading(ui_language, panel):
    words = copy_for(ui_language)
    return (
        '<div class="panel-heading">'
        f'<p class="panel-kicker">{words[f"{panel}_kicker"]}</p>'
        f'<h2>{words[f"{panel}_title"]}</h2>'
        f'<p>{words[f"{panel}_description"]}</p></div>'
    )


def render_helper(ui_language="id"):
    return (
        '<div class="field-note"><svg viewBox="0 0 20 20" fill="none" aria-hidden="true">'
        '<path d="M10 2.5 16 5v4.2c0 3.8-2.6 6.7-6 8.3-3.4-1.6-6-4.5-6-8.3V5l6-2.5Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>'
        '</svg><span>' + copy_for(ui_language)["helper_text"] + '</span></div>'
    )


STORAGE_KEY = "sms-spam-detector-ui-language"
PERSIST_UI_JS = """
(language, smsLanguage, message, state) => {
  const selected = language === 'en' ? 'en' : 'id';
  try { localStorage.setItem(__STORAGE_KEY__, selected); } catch (error) { /* storage may be disabled */ }
  document.documentElement.lang = selected;
  return [selected, smsLanguage, message, state];
}
""".replace("__STORAGE_KEY__", json.dumps(STORAGE_KEY))

RESTORE_UI_JS = """
(language, smsLanguage, message, state) => {
  let saved = 'id';
  try { saved = localStorage.getItem(__STORAGE_KEY__) === 'en' ? 'en' : 'id'; }
  catch (error) { /* default to Indonesian */ }
  document.documentElement.lang = saved;
  return [saved, smsLanguage, message, state];
}
""".replace("__STORAGE_KEY__", json.dumps(STORAGE_KEY))


def apply_ui_language(ui_language, sms_language, message, state):
    selected = normalize_ui_language(ui_language)
    words = copy_for(selected)
    return (
        gr.update(value=selected, label=words["ui_language_label"],
                  choices=[(words["ui_choice_id"], "id"), (words["ui_choice_en"], "en")]),
        render_header(selected), model_status(selected),
        render_panel_heading(selected, "input"),
        gr.update(label=words["sms_language_label"], value=sms_language,
                  choices=[(words["sms_choice_id"], "id"), (words["sms_choice_en"], "en")]),
        gr.update(label=words["sms_input_label"], placeholder=words["sms_input_placeholder"]),
        character_count(message, selected),
        gr.update(value=words["check_button"]),
        render_helper(selected), render_panel_heading(selected, "output"),
        f'<p class="output-label">{words["output_label"]}</p>',
        render_state(state, selected),
    )


def initialize_ui(ui_language, sms_language, message, state):
    updates = list(apply_ui_language(ui_language, sms_language, message, state))
    for index in (0, 4, 5, 7):
        updates[index]["interactive"] = True
    return tuple(updates)


def reset_sms_result(ui_language):
    return render_empty(ui_language), {"kind": "empty"}


with gr.Blocks(title="SMS Spam Detector") as demo:
    with gr.Column(elem_classes="page-shell", variant="default"):
        with gr.Row(elem_classes="header-row"):
            header_html = gr.HTML(render_header("id"), elem_classes="header-brand")
            with gr.Column(elem_classes="header-actions"):
                ui_language = gr.Dropdown(
                    choices=[("Bahasa Indonesia", "id"), ("English", "en")],
                    value="id", label=copy_for("id")["ui_language_label"],
                    interactive=False, elem_classes="ui-language",
                )
                status_html = gr.HTML(model_status("id"), elem_classes="model-status")

        with gr.Row(elem_classes="workspace-grid"):
            with gr.Column(elem_classes="input-panel", variant="default"):
                input_heading = gr.HTML(render_panel_heading("id", "input"))
                sms_language = gr.Radio(
                    choices=[(copy_for("id")["sms_choice_id"], "id"),
                             (copy_for("id")["sms_choice_en"], "en")],
                    value="id", label=copy_for("id")["sms_language_label"],
                    interactive=False, elem_classes="language-choice",
                )
                message_input = gr.Textbox(
                    label=copy_for("id")["sms_input_label"],
                    placeholder=copy_for("id")["sms_input_placeholder"],
                    lines=8, max_lines=12, container=True,
                    interactive=False, elem_classes="sms-input",
                )
                count_output = gr.HTML(character_count(""), elem_classes="character-counter")
                predict_button = gr.Button(
                    copy_for("id")["check_button"], variant="primary", size="lg", interactive=False,
                )
                helper_html = gr.HTML(render_helper("id"))

            with gr.Column(elem_classes="output-panel", variant="default"):
                output_heading = gr.HTML(render_panel_heading("id", "output"))
                output_label = gr.HTML(f'<p class="output-label">{copy_for("id")["output_label"]}</p>')
                prediction_output = gr.HTML(render_empty("id"), elem_classes="prediction-output")

    result_state = gr.State({"kind": "empty"})
    ui_inputs = [ui_language, sms_language, message_input, result_state]
    ui_outputs = [ui_language, header_html, status_html, input_heading, sms_language,
                  message_input, count_output, predict_button, helper_html,
                  output_heading, output_label, prediction_output]
    demo.load(
        fn=initialize_ui, inputs=ui_inputs, outputs=ui_outputs,
        js=RESTORE_UI_JS, queue=False, show_progress="hidden",
    )
    ui_language.input(
        fn=apply_ui_language, inputs=ui_inputs, outputs=ui_outputs,
        js=PERSIST_UI_JS, queue=False, show_progress="hidden",
    )
    for text_event in (message_input.input, message_input.change):
        text_event(
            fn=None, inputs=[message_input, ui_language],
            outputs=[count_output, prediction_output, result_state],
            js=COUNTER_JS, queue=False, show_progress="hidden",
        )
    sms_language.input(
        fn=reset_sms_result, inputs=ui_language,
        outputs=[prediction_output, result_state], queue=False, show_progress="hidden",
    )
    for submit_event in (predict_button.click, message_input.submit):
        submit_event(
            fn=begin_check, inputs=ui_language,
            outputs=[prediction_output, result_state, predict_button],
            queue=False, show_progress="hidden",
        ).then(
            fn=classify_message, inputs=[message_input, sms_language],
            outputs=result_state, show_progress="hidden",
        ).then(
            fn=finish_check, inputs=[result_state, ui_language],
            outputs=[prediction_output, predict_button], show_progress="hidden",
        )


if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS, theme=gr.themes.Base())
