# UI Observatorium Malam Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mengubah aplikasi edukasi cuaca ke gaya observatorium malam dengan bulan dan awan tanpa mengubah klasifikasi.

**Architecture:** `app.py` tetap memuat antarmuka Gradio, ilustrasi statis yang tidak menerima input pengguna, dan CSS. `src/prediction.py` serta `models/` tidak diubah. Uji alur nyata dengan Playwright dan uji Python yang sudah ada.

**Tech Stack:** Python, Gradio 6, CSS, SVG inline dekoratif, Playwright, unittest.

---

## Peta berkas dan baseline

- Ubah `app.py`: hero, ilustrasi bulan-awan, sistem warna dan komponen responsif.
- Pertahankan `src/prediction.py`, `tests/test_app.py`, `tests/test_prediction.py`, model, scaler dan dataset.
- Buat satu skrip browser sementara di `C:\Users\User\AppData\Local\Temp\opencode\weather-night-ui-flow.py` untuk memeriksa hasil UI; tidak perlu mengubah tes Python untuk perubahan visual.
- Cadangan `app.py` versi sebelum restyle: `C:\Users\User\AppData\Local\Temp\opencode\weather-night-ui-backup\app.py`, SHA256 `08F8F5AF9051D3B6EFEE60B48A4DE1016FDBD3FA17D967C91E01AD419BCEB28B`. Folder ini bukan repo Git; jangan membuat worktree atau commit.

## Token yang dikunci sebelum membuat komponen

```css
:root {
  --page: #0d2134; --surface: #17374a; --surface-raised: #203f52;
  --navy: #f0f7f8; --ink: #f0f7f8; --input-ink: #f0f7f8;
  --muted: #c5dbe2; --secondary: #a7c3cf; --line: #7ca9bb;
  --info: #203f52; --accent: #8fe2d3; --accent-ink: #102a37;
  --error-bg: #4c303b; --error-ink: #ffe6db;
  --moon: #f9deae; --cloud: #d6e7ec;
  --space-1: 8px; --space-2: 16px; --space-3: 24px; --space-4: 32px;
  --radius: 14px; --shadow: 0 10px 26px rgba(1,13,25,.13);
  --step-0: 1rem; --step-1: 1.25rem; --step-2: 1.563rem; --step-3: 1.953rem;
  --dur-fast: 120ms; --dur: 220ms;
}
```

Kontras telah dicek: `--navy` pada `--surface` 11.51:1, `--muted` pada `--surface` 8.68:1, `--accent` pada `--accent-ink` 9.93:1, `--line` pada `--surface` 4.91:1. Warna hanya ditempatkan di token; komponen memakai `var()`.

### Task 1: Pemeriksaan awal yang gagal untuk hero baru

**Files:** Create temporary browser script `C:\Users\User\AppData\Local\Temp\opencode\weather-night-ui-flow.py`.

- [x] Step 1: Tulis skrip Playwright yang memuat `http://127.0.0.1:7860/`, menunggu `networkidle`, memeriksa judul hero baru, ilustrasi `<svg aria-hidden="true">`, dan 7 form. Kegagalan awal: heading hero belum ada.

Inti pengujian sebelum dan sesudah:

```python
from playwright.sync_api import sync_playwright, expect
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto("http://127.0.0.1:7860/")
    page.wait_for_load_state("networkidle")
    expect(page.get_by_role("heading", name="Setiap pengukuran punya pola.")).to_be_visible()
    assert page.locator(".weather-hero svg[aria-hidden='true']").count() == 1
    assert page.locator("textarea").count() == 7
    browser.close()
```
- [x] Step 2: Simpan tangkapan layar lama pada lebar 1440 dan 390 px untuk pembanding.

### Task 2: Restyle hero dan kartu

**Files:** Modify `app.py`.

- [x] Step 1: Ubah hero Markdown menjadi intro Gradio yang berisi heading `Setiap pengukuran punya pola.` dan keterangan `Amati bagaimana model mengklasifikasikan data cuaca yang Anda masukkan. Ini bukan prakiraan cuaca.`.
- [x] Step 2: Tambahkan `gr.HTML` berisi SVG dekoratif bulan sabit dan satu awan di dalam wadah hero; tempatkan di kanan atas menggunakan CSS. Jangan gunakan lingkaran radar.

Gunakan satu `gr.HTML(HERO_HTML, elem_classes="weather-hero")` menggantikan Markdown lama. `HERO_HTML` statis berisi `<section class="weather-header">`, eyebrow `RUANG CUACA / KLASIFIKASI DATA`, `<h1>Setiap pengukuran punya pola.</h1>`, `<p>Amati bagaimana model mengklasifikasikan data cuaca yang Anda masukkan. Ini bukan prakiraan cuaca.</p>`, dan `<svg class="weather-art" viewBox="0 0 206 145" aria-hidden="true" focusable="false">` dengan lintasan bulan dan awan dari mockup `observatory-moon-v2.html` di direktori pratinjau sementara. Jangan gunakan SVG dari jaringan atau ikon yang menandai kelas.
- [x] Step 3: Ganti palet lama di `CUSTOM_CSS` dengan token warna malam; tingkatkan ukuran font dan keterbacaan panel, input, teks bantuan, status, fokus, dan tombol.

Ubah blok `:root` pada `CUSTOM_CSS` menjadi token di atas. Perbarui aturan berikut agar warna hardcoded putih/biru lama tidak tersisa di komponen; sesuaikan warna teks tombol dan bentuk kartu:

```css
html, body, .gradio-container { background: var(--page) !important; }
.weather-hero { margin: var(--space-3) 0 var(--space-4); padding: 0 !important;
  border: 1px solid var(--line) !important; border-radius: var(--radius);
  overflow: hidden; background: var(--surface) !important; }
.weather-header { position: relative; overflow: hidden; min-height: 230px;
  padding: var(--space-4); background: linear-gradient(125deg,var(--page),var(--surface-raised)); }
.weather-header h1 { font-size: var(--step-3); max-width: 540px; line-height: 1.16; }
.weather-header p { max-width: 550px; color: var(--muted) !important; }
.weather-art { position: absolute; width: 206px; height: 145px; right: var(--space-4); top: var(--space-2); }
.dashboard-card { background: var(--surface) !important; border: 1px solid var(--line) !important; }
.dashboard-card :is(input,textarea) { background: var(--surface-raised) !important;
  border: 1px solid var(--line) !important; color: var(--input-ink) !important; }
.result-weather { background: var(--info) !important; color: var(--ink) !important; }
.result-error { background: var(--error-bg) !important; color: var(--error-ink) !important; }
button.primary { background: var(--accent) !important; color: var(--accent-ink) !important; }
button.secondary { background: var(--surface-raised) !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; }
```

Hapus CSS `.dashboard-header` yang tidak terpakai. Ubah semua aturan lama yang memakai warna hardcoded dalam `.dashboard-card`, `.result-error`, `button.primary`, `button.primary :where(span,div)`, `button.secondary`, hover tombol, dan ring fokus; jangan biarkan `-webkit-text-fill-color` lama memaksa teks putih pada tombol aksen terang. Pertahankan selektor Gradio dengan spesifisitas cukup tinggi agar tema bawaan tidak menimpa token. Warna hover, active, busy, focus dan disabled harus jelas dan tetap bisa dibaca.
- [x] Step 4: Sesuaikan breakpoint ponsel agar hero, ilustrasi, form, dan hasil tidak saling tumpang tindih; hormati `prefers-reduced-motion`.

Pada `@media(max-width:760px)`, gunakan padding hero `var(--space-3)`, lebar ilustrasi `124px` dengan `right:var(--space-1)`, beri ruang judul agar tidak menabrak bulan/awan, dan pertahankan aturan grid form satu kolom. Kurangi ilustrasi lagi atau sembunyikan bila layar sangat sempit (<360px), tetapi teks tidak boleh tertutup. Media reduced-motion yang sudah ada tetap berlaku.

### Task 3: Verifikasi dan pemulihan

**Files:** Verify `app.py`, `src/prediction.py`, `tests/test_app.py`, `tests/test_prediction.py`.

- [x] Step 1: Jalankan `py -m unittest discover -s tests -v` (8 tes lulus).
- [x] Step 2: Mulai ulang aplikasi; pastikan `http://127.0.0.1:7860/` merespons HTTP 200.
- [x] Step 3: Jalankan skrip browser: contoh mengisi input, hasil berstruktur `Hasil: / kelas X / penjelasan :`, perubahan input membersihkan hasil, error menjaga input; tidak ada overflow pada 390 px atau error konsol.
- [x] Step 4: Audit aksesibilitas dengan axe pada keadaan kosong, hasil dan error (0 temuan); baca screenshot desktop/ponsel dan cek tidak ada overflow pada 320 px.
- [x] Step 5: Jalur pemulihan terdokumentasi: jika pengguna meminta pemulihan, salin kembali `app.py` dari cadangan SHA256 di atas dan mulai ulang aplikasi.

## Catatan pelaksanaan

Gradio menyalin `elem_classes` ke dua wrapper pada `gr.HTML` dan `gr.Markdown`, sehingga CSS border awal menggambar dua bingkai. Selector dipersempit ke `.block.weather-hero` dan `.block.range-note`; wrapper `.prose` dibuat transparan. Server dijalankan dengan `pythonw.exe` terpisah agar tetap hidup setelah perintah PowerShell berakhir.
