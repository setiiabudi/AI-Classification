"""Manual browser smoke: run with Windows `py tests/browser_smoke.py`."""

import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:7865"
SCREENSHOT = Path(r"C:\Users\User\AppData\Local\Temp\opencode\sms-detector-mobile.png")
DESKTOP_SCREENSHOT = SCREENSHOT.with_name("sms-detector-desktop.png")
TABLET_SCREENSHOT = SCREENSHOT.with_name("sms-detector-tablet.png")
DARK_SCREENSHOT = SCREENSHOT.with_name("sms-detector-dark-preference.png")
DARK_MENU_SCREENSHOT = SCREENSHOT.with_name("sms-detector-dark-menu.png")
ENGLISH_SCREENSHOT = SCREENSHOT.with_name("sms-detector-english.png")
ENGLISH_MOBILE_SCREENSHOT = SCREENSHOT.with_name("sms-detector-english-mobile.png")
AXE_QUERY = """async () => (await axe.run(document, {
    runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']}
})).violations.map(v => ({id: v.id, impact: v.impact, count: v.nodes.length}))"""


def wait_for_server():
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(URL, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    raise TimeoutError("Local Gradio server did not become available")


def select_ui_language(page, language):
    selector_label = "Bahasa tampilan" if language == "en" else "Interface language"
    option_label = "English" if language == "en" else "Indonesian"
    page.get_by_role("combobox", name=selector_label).click()
    page.get_by_role("option", name=option_label).click()


def main():
    command = (
        "import app,time; original=app.predict_bilingual_message; "
        "app.predict_bilingual_message=lambda text,language:(time.sleep(1.2),original(text,language))[1]; "
        "app.demo.launch(server_name='127.0.0.1', server_port=7865, "
        "prevent_thread_lock=True, css=app.CUSTOM_CSS, theme=app.gr.themes.Base()); "
        "time.sleep(240); app.demo.close()"
    )
    server = subprocess.Popen(
        ["wsl", "--exec", ".venv-linux/bin/python3", "-c", command], cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("response", lambda response: errors.append(f"HTTP {response.status} {response.url}")
                    if "gradio_api" in response.url and response.status >= 400 else None)
            page.goto(URL, wait_until="domcontentloaded")
            # Gradio keeps a heartbeat request open, so networkidle never settles.
            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").wait_for()
            expect(page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)")).to_be_enabled()
            page.add_script_tag(url="https://cdn.jsdelivr.net/npm/axe-core@4.10.3/axe.min.js")
            assert not page.evaluate(AXE_QUERY), "Accessibility violations in empty state"
            sms = "[PROMO] Diskon paket internet untuk pelanggan"
            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").press_sequentially(sms, delay=1)
            expect(page.locator(".character-counter").last).to_contain_text(f"{len(sms)} / 2.000")
            page.evaluate("""() => {
                window.loadingSeen = false;
                window.disabledSeen = false;
                window.loadingObserver = new MutationObserver(() => {
                    if (document.body.innerText.includes('Sedang memeriksa pesan')) window.loadingSeen = true;
                    if (document.querySelector('.input-panel button.primary')?.disabled) window.disabledSeen = true;
                });
                window.loadingObserver.observe(document.body, {childList: true, subtree: true, attributes: true});
            }""")
            page.get_by_role("button", name="Periksa SMS").click()
            page.get_by_role("heading", name="Spam", exact=True).wait_for(timeout=30000)
            assert page.evaluate("window.loadingSeen && window.disabledSeen"), "Loading/disabled feedback was not shown"
            assert page.get_by_text("Promo", exact=False).count() > 0
            expect(page.locator(".character-counter").last).to_contain_text(f"{len(sms)} / 2.000")
            expect(page.get_by_role("button", name="Periksa SMS")).to_be_enabled()
            page.wait_for_function("""() => [...document.querySelectorAll('.result-state.spam')]
                .every(el => el.getAnimations().every(animation => animation.playState !== 'running'))""")
            assert not page.evaluate(AXE_QUERY), "Accessibility violations in spam state"
            assert page.locator(".result-badge").last.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(163, 57, 48)"
            page.screenshot(path=str(DESKTOP_SCREENSHOT), full_page=True, animations="disabled", caret="hide")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            metrics = page.evaluate("""() => {
                const input = document.querySelector('.input-panel').getBoundingClientRect();
                const output = document.querySelector('.output-panel').getBoundingClientRect();
                const label = document.querySelector('.output-label').getBoundingClientRect();
                const card = document.querySelector('.result-state').getBoundingClientRect();
                const radio = document.querySelector('.language-choice > .wrap:not([data-testid="status-tracker"])').getBoundingClientRect();
                const active = document.querySelector('.language-choice label:has(input:checked)');
                return {leftMargin: input.x, inputWidth: input.width, outputWidth: output.width,
                    cardWidth: card.width, resultGap: card.y - label.bottom, radioWidth: radio.width,
                    activeBackground: getComputedStyle(active).backgroundColor,
                    counterSize: parseFloat(getComputedStyle(document.querySelector('.character-counter')).fontSize),
                    helperSize: parseFloat(getComputedStyle(document.querySelector('.field-note')).fontSize)};
            }""")
            assert metrics["leftMargin"] <= 48 and metrics["inputWidth"] >= 620, metrics
            assert abs(metrics["inputWidth"] - metrics["outputWidth"]) < 4, metrics
            assert metrics["cardWidth"] >= metrics["outputWidth"] - 80 and metrics["resultGap"] <= 20, metrics
            assert metrics["radioWidth"] >= metrics["inputWidth"] - 80, metrics
            assert metrics["activeBackground"] == "rgb(49, 91, 234)", metrics
            assert metrics["counterSize"] >= 14 and metrics["helperSize"] >= 14, metrics
            print("Desktop UI metrics:", metrics)

            select_ui_language(page, "en")
            expect(page.get_by_role("heading", name="Check an SMS")).to_be_visible()
            expect(page.get_by_role("button", name="Check SMS")).to_be_visible()
            expect(page.get_by_role("radio", name="Indonesian")).to_be_checked()
            expect(page.get_by_text("SPAM DETECTED")).to_be_visible()
            expect(page.get_by_text("Promotion", exact=True)).to_be_visible()
            expect(page.locator(".character-counter").last).to_contain_text("45 / 2,000 characters")
            expect(page.get_by_text("The app does not keep a message history.", exact=False)).to_be_visible()
            expect(page.get_by_text("MODEL READY")).to_be_visible()
            expect(page.get_by_role("combobox", name="Interface language")).to_be_visible()
            english_input = page.get_by_role("textbox", name="SMS text (maximum 2,000 characters)")
            expect(english_input).to_have_attribute("placeholder", "Example: Congratulations! You have won a prize. Follow this link to claim it…")
            english_text = page.locator("body").inner_text()
            for stale in ("Bahasa tampilan", "Periksa sebuah SMS", "Bahasa SMS", "Isi SMS", "karakter",
                          "Hasil pemeriksaan", "KLASIFIKASI PESAN", "Hasil adalah", "SPAM TERDETEKSI"):
                assert stale not in english_text, stale
            page.screenshot(path=str(ENGLISH_SCREENSHOT), full_page=True, animations="disabled", caret="hide")
            select_ui_language(page, "id")
            expect(page.get_by_role("heading", name="Periksa sebuah SMS")).to_be_visible()
            expect(page.get_by_text("SPAM TERDETEKSI")).to_be_visible()

            # Switching the UI while a model request is pending keeps the SMS model selection.
            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").fill(
                "Halo, bagaimana kabarmu hari ini?"
            )
            page.evaluate("document.querySelector('.input-panel button.primary').click()")
            page.get_by_text("Sedang memeriksa pesan…").wait_for(timeout=10000)
            select_ui_language(page, "en")
            page.get_by_role("heading", name="Ham", exact=True).wait_for(timeout=30000)
            expect(page.get_by_text("MESSAGE LOOKS SAFE")).to_be_visible()
            expect(page.get_by_role("radio", name="Indonesian")).to_be_checked()
            select_ui_language(page, "id")

            page.get_by_role("radio", name="Inggris").check()
            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").fill(
                "Claim your free prize now by calling this number"
            )
            page.get_by_role("button", name="Periksa SMS").click()
            page.get_by_text("Jenis belum diketahui", exact=False).wait_for(timeout=30000)
            select_ui_language(page, "en")
            expect(page.get_by_role("radio", name="English")).to_be_checked()
            expect(page.get_by_text("Type unknown", exact=True)).to_be_visible()
            select_ui_language(page, "id")

            page.get_by_role("radio", name="Indonesia").check()
            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").fill("")
            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").press_sequentially(
                "Halo, bagaimana kabarmu hari ini?", delay=1
            )
            page.get_by_role("button", name="Periksa SMS").click()
            page.get_by_role("heading", name="Ham", exact=True).wait_for(timeout=30000)
            expect(page.get_by_text("PESAN AMAN")).to_be_visible()
            expect(page.get_by_role("button", name="Periksa SMS")).to_be_enabled()
            page.wait_for_function("""() => [...document.querySelectorAll('.result-state.ham')]
                .every(el => el.getAnimations().every(animation => animation.playState !== 'running'))""")
            assert not page.evaluate(AXE_QUERY), "Accessibility violations in ham state"
            assert page.locator(".result-badge").last.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(23, 102, 74)"

            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").fill("Pesan baru")
            page.get_by_role("heading", name="Hasil pemeriksaan", exact=True).click()
            page.get_by_role("heading", name="Belum ada hasil pemeriksaan").wait_for(timeout=10000)
            expect(page.locator(".character-counter").last).to_contain_text("10 / 2.000")

            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").fill(" ")
            page.get_by_role("button", name="Periksa SMS").click()
            page.get_by_text("Masukkan pesan SMS terlebih dahulu.").wait_for(timeout=30000)
            expect(page.get_by_role("button", name="Periksa SMS")).to_be_enabled()
            expect(page.locator(".character-counter").last).to_contain_text("1 / 2.000")

            page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)").fill("x" * 2001)
            page.get_by_role("button", name="Periksa SMS").click()
            page.get_by_text("Pesan maksimal 2.000 karakter.", exact=False).wait_for(timeout=30000)
            expect(page.locator(".counter-over")).to_contain_text("2.001 / 2.000")
            expect(page.get_by_role("button", name="Periksa SMS")).to_be_enabled()
            page.wait_for_function("""() => [...document.querySelectorAll('.result-state.error')]
                .every(el => el.getAnimations().every(animation => animation.playState !== 'running'))""")
            assert not page.evaluate(AXE_QUERY), "Accessibility violations in error state"
            page.emulate_media(reduced_motion="reduce")
            assert page.locator(".result-state.error").evaluate(
                "el => parseFloat(getComputedStyle(el).animationDuration)"
            ) < .01
            page.emulate_media(reduced_motion="no-preference")
            page.get_by_role("button", name="Periksa SMS").focus()
            page.keyboard.press("Shift+Tab")
            focus = page.evaluate("""() => ({tag: document.activeElement.tagName,
                outline: getComputedStyle(document.activeElement).outlineStyle,
                shadow: getComputedStyle(document.activeElement).boxShadow})""")
            assert focus["tag"] == "TEXTAREA" and (focus["outline"] != "none" or focus["shadow"] != "none"), focus
            page.get_by_role("radio", name="Inggris").focus()
            page.keyboard.press("Space")
            expect(page.get_by_role("radio", name="Inggris")).to_be_checked()
            page.get_by_role("radio", name="Indonesia").focus()
            page.keyboard.press("Space")
            expect(page.get_by_role("radio", name="Indonesia")).to_be_checked()

            page.set_viewport_size({"width": 768, "height": 1024})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            page.screenshot(path=str(TABLET_SCREENSHOT), full_page=True, animations="disabled", caret="hide")

            page.set_viewport_size({"width": 390, "height": 844})
            for name in ("Indonesia", "Inggris"):
                box = page.get_by_test_id(f"{name}-radio-label").bounding_box()
                assert box and box["x"] >= 0 and box["x"] + box["width"] <= 390, name
            page.screenshot(path=str(SCREENSHOT), full_page=True, animations="disabled", caret="hide")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            page.set_viewport_size({"width": 320, "height": 740})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")

            select_ui_language(page, "en")
            assert page.evaluate("localStorage.getItem('sms-spam-detector-ui-language')") == "en"
            page.reload(wait_until="domcontentloaded")
            expect(page.get_by_role("textbox", name="SMS text (maximum 2,000 characters)")).to_be_enabled()
            expect(page.get_by_role("heading", name="Check an SMS")).to_be_visible()
            expect(page.get_by_text("No message checked yet")).to_be_visible()
            expect(page.get_by_role("radio", name="Indonesian")).to_be_checked()
            expect(page.get_by_text("MODEL READY")).to_be_visible()
            assert page.evaluate("localStorage.getItem('sms-spam-detector-ui-language')") == "en"
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            for name in ("Indonesian", "English"):
                box = page.get_by_test_id(f"{name}-radio-label").bounding_box()
                assert box and box["x"] >= 0 and box["x"] + box["width"] <= 320, name
            page.screenshot(path=str(ENGLISH_MOBILE_SCREENSHOT), full_page=True, animations="disabled", caret="hide")
            page.get_by_role("button", name="Check SMS").click()
            page.get_by_text("Enter an SMS message first.").wait_for(timeout=30000)
            page.get_by_role("textbox", name="SMS text (maximum 2,000 characters)").fill("x" * 2001)
            page.get_by_role("button", name="Check SMS").click()
            page.get_by_text("Messages are limited to 2,000 characters.", exact=False).wait_for(timeout=30000)
            expect(page.locator(".counter-over")).to_contain_text("2,001 / 2,000 characters")

            fresh_context = browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark")
            fresh_page = fresh_context.new_page()
            fresh_page.goto(URL, wait_until="domcontentloaded")
            expect(fresh_page.get_by_role("textbox", name="Isi SMS (maksimal 2.000 karakter)")).to_be_enabled()
            expect(fresh_page.get_by_role("heading", name="Periksa sebuah SMS")).to_be_visible()
            assert fresh_page.evaluate("localStorage.getItem('sms-spam-detector-ui-language')") is None
            fresh_page.wait_for_function("""() =>
                getComputedStyle(document.querySelector('.panel-heading h2')).fontSize === '28px'""", timeout=30000)
            colors = fresh_page.evaluate("""() => ({
                page: getComputedStyle(document.querySelector('.page-shell')).backgroundColor,
                selector: getComputedStyle(document.querySelector('.language-choice > .wrap:not([data-testid="status-tracker"])')).backgroundColor,
                active: getComputedStyle(document.querySelector('.language-choice label:has(input:checked)')).backgroundColor,
                headingSize: getComputedStyle(document.querySelector('.panel-heading h2')).fontSize,
                helperIcon: getComputedStyle(document.querySelector('.field-note svg')).color,
                emptyIcon: getComputedStyle(document.querySelector('.empty-illustration svg')).color,
                dropdownBorder: getComputedStyle(document.querySelector('.ui-language')).borderColor,
                dropdownBackground: getComputedStyle(document.querySelector('.ui-language')).backgroundColor,
                dropdownParent: getComputedStyle(document.querySelector('.ui-language').parentElement).backgroundColor,
                dropdownWrap: getComputedStyle(document.querySelector('.ui-language .wrap')).backgroundColor
            })""")
            assert colors == {
                "page": "rgb(247, 249, 252)", "selector": "rgb(242, 245, 250)",
                "active": "rgb(49, 91, 234)", "headingSize": "28px",
                "helperIcon": "rgb(49, 91, 234)", "emptyIcon": "rgb(49, 91, 234)",
                "dropdownBorder": "rgb(219, 227, 238)",
                "dropdownBackground": "rgb(255, 255, 255)",
                "dropdownParent": "rgba(0, 0, 0, 0)",
                "dropdownWrap": "rgb(255, 255, 255)",
            }, colors
            fresh_page.screenshot(path=str(DARK_SCREENSHOT), full_page=True, animations="disabled", caret="hide")
            fresh_page.get_by_role("combobox", name="Bahasa tampilan").click()
            dark_option = fresh_page.get_by_role("option", name="English")
            expect(dark_option).to_be_visible()
            option_colors = dark_option.evaluate("""el => {
                let node = el, backgrounds = [];
                for (let i = 0; i < 4 && node; i++, node = node.parentElement) {
                    const s = getComputedStyle(node);
                    backgrounds.push({className: String(node.className), background: s.backgroundColor, color: s.color});
                }
                return backgrounds;
            }""")
            assert option_colors[2]["background"] == "rgb(255, 255, 255)", option_colors
            assert option_colors[0]["color"] == "rgb(22, 37, 61)", option_colors
            fresh_page.add_script_tag(url="https://cdn.jsdelivr.net/npm/axe-core@4.10.3/axe.min.js")
            assert not fresh_page.evaluate(AXE_QUERY), "Accessibility violations in dark-preference language menu"
            fresh_page.screenshot(path=str(DARK_MENU_SCREENSHOT), full_page=True, animations="disabled", caret="hide")
            fresh_context.close()
            assert not errors, errors
            browser.close()
        print("Browser smoke OK: loading, Indonesian spam/ham, English spam, validation, keyboard, axe, mobile layout")
        print("Screenshot:", SCREENSHOT)
        print("Desktop screenshot:", DESKTOP_SCREENSHOT)
        print("Tablet screenshot:", TABLET_SCREENSHOT)
        print("Dark-preference screenshot:", DARK_SCREENSHOT)
        print("English screenshot:", ENGLISH_SCREENSHOT)
        print("English mobile screenshot:", ENGLISH_MOBILE_SCREENSHOT)
        print("Dark menu screenshot:", DARK_MENU_SCREENSHOT)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()
