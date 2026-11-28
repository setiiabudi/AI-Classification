# Alat Edukasi Klasifikasi Cuaca Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Jadikan aplikasi Gradio alat edukasi klasifikasi dengan formulir sederhana, satu tombol contoh, dan hasil singkat sesuai teks yang disetujui pengguna.

**Architecture:** `src/prediction.py` memvalidasi input dan menyusun prediksi/penjelasan tanpa bergantung pada Gradio. `app.py` menangani tata letak, keadaan form, dan pemanggilan fungsi prediksi. Model/scaler yang ada hanya dibaca; tidak ada pelatihan ulang.

**Tech Stack:** Python 3.13, Gradio 6, pandas, scikit-learn, joblib, unittest bawaan Python.

---

## Peta file dan pemulihan

- Buat `src/prediction.py`: validasi tujuh angka, pemanggilan model, dan teks alasan kelas.
- Ubah `app.py`: bahasa Indonesia, satu contoh dataset, form tujuh nilai, hasil tunggal, keadaan kosong/sibuk/gagal.
- Ubah `README.md`: dokumentasikan alur dan keterbatasan label; buat salinan sebelum mengedit.
- Buat `tests/test_prediction.py` dan `tests/test_app.py`: uji validasi, keluaran, dan kecocokan skor dengan pilihan kelas.
- `docs/specs/2026-11-20-alat-edukasi-klasifikasi-cuaca-design.md` adalah acuan; jangan ubah model, scaler, atau dataset.
- Sebelum mengedit `app.py` dan `README.md`, salin keduanya ke `C:\Users\User\AppData\Local\Temp\opencode\weather-education-backup\` dan buat manifest daftar file yang dibuat. Verifikasi hash asli dan salinan. Jika rollback diminta, pulihkan kedua file dan hapus hanya file baru yang tercantum di manifest. Folder ini bukan repo Git; jangan berkomit.

### Task 1: Uji dan implementasikan logika prediksi

**Files:** Create `src/prediction.py`; Create `tests/test_prediction.py`.

- [x] Step 1: Tambahkan pengujian kegagalan dan jalankan `py -m unittest discover -s tests -v` (gagal karena `src.prediction` belum ada).

Isi `tests/test_prediction.py`:

```python
import unittest

from src.prediction import InputError, SAMPLE_VALUES, predict_class, validate_values


class FakeScaler:
    def transform(self, frame):
        assert list(frame.columns) == [
            "Pressure", "global_radiation", "temp_mean(c)", "temp_min(c)",
            "temp_max(c)", "Wind_Speed", "Wind_Bearing",
        ]
        return frame


class FakeModel:
    classes_ = [0, 1, 2, 3]

    def predict_proba(self, frame):
        return [[0.1, 0.2, 0.6, 0.1]]


class PredictionTests(unittest.TestCase):
    def test_valid_example(self):
        self.assertEqual(len(validate_values(SAMPLE_VALUES)), 7)

    def test_missing_or_invalid_input(self):
        for values in ([None, *SAMPLE_VALUES[1:]], [float("inf"), *SAMPLE_VALUES[1:]],
                       [*SAMPLE_VALUES[:6], 360], [*SAMPLE_VALUES[:2], 100, 7, 10.7, 0, 0]):
            with self.subTest(values=values), self.assertRaises(InputError):
                validate_values(values)

    def test_prediction_explains_selection_without_weather_names(self):
        label, explanation = predict_class(SAMPLE_VALUES, FakeModel(), FakeScaler())
        self.assertEqual(label, 2)
        self.assertEqual(explanation, (
            "Model membandingkan tujuh pengukuran yang Anda masukkan dengan pola "
            "yang dipelajarinya dari dataset. Skor Kelas 2 paling tinggi dibandingkan "
            "Kelas 0, 1, dan 3, sehingga model memilih Kelas 2."
        ))


if __name__ == "__main__":
    unittest.main()
```

- [x] Step 2: Implementasi konstanta fitur, contoh tervalidasi dari `datasets/weather.csv` baris pertama, dan validasi angka.

Awal `src/prediction.py`:

```python
import math

import pandas as pd


FEATURE_COLUMNS = [
    "Pressure", "global_radiation", "temp_mean(c)", "temp_min(c)",
    "temp_max(c)", "Wind_Speed", "Wind_Bearing",
]
SAMPLE_VALUES = (971.5, 0.25, 9, 7, 10.7, 0, 0)


class InputError(ValueError):
    pass


def validate_values(values):
    if len(values) != 7 or any(value is None for value in values):
        raise InputError("Lengkapi semua tujuh pengukuran sebelum melakukan klasifikasi.")
    try:
        numbers = [float(value) for value in values]
    except (ValueError, TypeError) as exc:
        raise InputError("Gunakan angka yang valid pada seluruh pengukuran.") from exc
    if not all(math.isfinite(value) for value in numbers):
        raise InputError("Gunakan angka yang valid dan bukan nilai tak terhingga.")
    pressure, radiation, mean, minimum, maximum, speed, bearing = numbers
    if pressure <= 0:
        raise InputError("Tekanan udara harus lebih besar dari 0.")
    if radiation < 0:
        raise InputError("Radiasi tidak boleh bernilai negatif.")
    if speed < 0:
        raise InputError("Kecepatan angin tidak boleh bernilai negatif.")
    if not 0 <= bearing <= 359:
        raise InputError("Arah angin harus berada pada rentang 0 sampai 359 derajat.")
    if not minimum <= mean <= maximum:
        raise InputError("Urutan suhu harus minimum ≤ rata-rata ≤ maksimum.")
    return numbers
```

- [x] Step 3: Jalankan pengujian; tambah fungsi prediksi dan pembuatan penjelasan, lalu ulangi sampai lulus.

Tambahkan ke `src/prediction.py`:

```python
def predict_class(values, model, scaler):
    numbers = validate_values(values)
    frame = pd.DataFrame([numbers], columns=FEATURE_COLUMNS)
    scores = model.predict_proba(scaler.transform(frame))[0]
    classes = [int(label) for label in model.classes_]
    if len(classes) != len(scores) or set(classes) != {0, 1, 2, 3}:
        raise ValueError("Label kelas model tidak sesuai dataset.")
    winner = classes[max(range(len(scores)), key=lambda index: scores[index])]
    others = sorted(label for label in classes if label != winner)
    explanation = (
        "Model membandingkan tujuh pengukuran yang Anda masukkan dengan pola "
        "yang dipelajarinya dari dataset. Skor Kelas "
        f"{winner} paling tinggi dibandingkan Kelas "
        f"{others[0]}, {others[1]}, dan {others[2]}, sehingga model memilih Kelas {winner}."
    )
    return winner, explanation
```

Jalankan `py -m unittest discover -s tests -v`; ekspektasi: ketiga tes lulus.

### Task 2: Perbarui antarmuka Gradio

**Files:** Modify `app.py`, `README.md`; Create `tests/test_app.py`.

- [x] Step 1: Cadangkan `app.py` dan `README.md` dan catat file baru; jangan mengubah model.
- [x] Step 1a: Tambah tes untuk bentuk HTML hasil dengan model sungguhan, error input kosong, model tidak tersedia, dan tombol contoh; jalankan `py -m unittest discover -s tests -v` untuk melihat fungsi UI baru belum ada. Gunakan `render_prediction(*SAMPLE_VALUES)` dan pastikan hasil memiliki `<h2>Hasil:</h2>`, `<strong>kelas N</strong>`, `<h3>penjelasan :</h3>` dan paragraf sesuai `predict_class`.
- [x] Step 2: Ganti logika validasi/prediksi duplikat dengan fungsi dalam `src/prediction.py` dan keluaran HTML tunggal.

Di `app.py`, ganti impor lama `math` dengan `logging`, hapus impor `pandas`, dan tambahkan `from src.prediction import InputError, SAMPLE_VALUES, predict_class`. Simpan `joblib` dan `gradio`. Muat berkas model dalam blok `try`:

```python
logger = logging.getLogger(__name__)
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception:
    logger.exception("Gagal memuat model klasifikasi")
    model = scaler = None
```

Hapus `FEATURE_COLUMNS`, `_validation_error`, dan `predict_weather` dari `app.py`. Setelah CSS, tambahkan:

```python
EMPTY_RESULT = '<div class="result-weather placeholder">Hasil klasifikasi akan muncul di sini.</div>'


def render_prediction(*values):
    if model is None or scaler is None:
        return ('<div class="result-error" role="alert">Model belum tersedia. '
                'Silakan coba lagi nanti.</div>')
    try:
        label, explanation = predict_class(values, model, scaler)
    except InputError as exc:
        return f'<div class="result-error" role="alert">{exc}</div>'
    except Exception:
        logger.exception("Prediksi gagal")
        return ('<div class="result-error" role="alert">Klasifikasi belum dapat '
                'dilakukan. Silakan coba lagi.</div>')
    return (
        '<div class="result-weather" role="status">'
        '<h2>Hasil:</h2>'
        f'<strong>kelas {label}</strong>'
        '<h3>penjelasan :</h3>'
        f'<p>{explanation}</p></div>'
    )
```

- [x] Step 3: Sesuaikan CSS area hasil, teks Indonesia, tujuh input kosong, satu tombol contoh, dan hasil sesuai struktur spesifikasi.

Pada `CUSTOM_CSS`, gunakan gaya hasil berikut menggantikan aturan `.result-weather strong` dan `.result-weather p` yang lama; hapus aturan `.confidence-panel` yang tak lagi dipakai:

```css
.result-weather h2, .result-weather h3 { margin: 0 0 8px; color: var(--navy) !important; }
.result-weather strong { display: block; font-size: 1.6rem; margin: 0 0 20px; }
.result-weather p { margin: 0; color: var(--ink) !important; font-weight: 400; line-height: 1.6; }
.result-note { color: var(--muted) !important; line-height: 1.5; }
```

Di blok `with gr.Blocks`, gunakan judul `Klasifikasi data cuaca` dan pengantar `Pelajari cara model mengelompokkan tujuh pengukuran. Ini bukan prakiraan cuaca.`. Gunakan `gr.Textbox(label="Tekanan udara", value="")` dan komponen yang sama untuk enam pengukuran lainnya, berlabel `Radiasi matahari`, `Suhu rata-rata (°C)`, `Suhu minimum (°C)`, `Suhu maksimum (°C)`, `Kecepatan angin`, `Arah angin (°)`. Gradio 6 menampilkan nilai `0` untuk `gr.Number(value=None)` di browser; Textbox memungkinkan form benar-benar kosong. Dalam `validate_values`, anggap string kosong/spasi sebagai pengukuran belum diisi. Simpan `elem_classes` dan tata letak dua kolom yang telah ada; ubah judul input menjadi `Masukkan data pengukuran`. Samakan CSS border, fokus dan tinggi untuk `textarea` dan `input`. Gunakan:

```python
example_button = gr.Button("Isi contoh data", variant="secondary")
predict_button = gr.Button("Klasifikasikan", variant="primary", size="lg")

# Di kolom hasil, gantikan gr.HTML lama dan gr.Label probability_output.
gr.Markdown("## Hasil klasifikasi")
prediction_output = gr.HTML(EMPTY_RESULT, label="Hasil klasifikasi")
gr.Markdown(
    "Kelas 0–3 adalah kode kategori pada dataset. Dataset tidak memberikan "
    "arti kondisi cuaca untuk tiap kelas.", elem_classes="result-note"
)
```

Ubah teks rentang menjadi bahasa Indonesia; tetap gunakan angka dari aplikasi saat ini sebagai panduan, jangan mengasumsikan satuan untuk tekanan, radiasi, atau kecepatan angin.
- [x] Step 4: Hubungkan event contoh (isi input, kosongkan hasil), perubahan input (kosongkan hasil usang), serta tombol klasifikasi (status sibuk, cegah klik ganda).

Di akhir blok `with gr.Blocks`, ganti event klik lama dengan:

```python
inputs = [pressure, global_radiation, temp_mean, temp_min, temp_max,
          wind_speed, wind_bearing]


def fill_example():
    return (*SAMPLE_VALUES, EMPTY_RESULT)


example_button.click(fill_example, inputs=[], outputs=[*inputs, prediction_output],
                     queue=False)
for field in inputs:
    field.change(lambda: EMPTY_RESULT, inputs=[], outputs=prediction_output,
                 queue=False)
predict_button.click(render_prediction, inputs=inputs, outputs=prediction_output,
                     trigger_mode="once")
```

Jika event `field.change` memicu reset saat pengguna mengedit, hasil lama hilang sampai tombol klasifikasi ditekan lagi. Kegagalan tidak mengubah nilai input. Gradio menampilkan status sibuk selama event klik dan `trigger_mode="once"` mencegah pengiriman paralel dari tombol yang sama.

### Task 3: Uji alur lokal

**Files:** Verify `src/prediction.py`, `app.py`, `tests/test_prediction.py`.

- [x] Step 1: Jalankan `py -m unittest discover -s tests -v` (delapan tes lulus).
- [x] Step 2: Jalankan `py -c "import app; print('App import OK')"` (sukses) dan mulai ulang server aplikasi agar versi baru dimuat.
- [x] Step 3: Cek halaman HTTP 200, tombol contoh mengisi nilai, prediksi menampilkan kelas 0–3 dan paragraf benar, validasi menjaga nilai, serta tata letak ponsel tetap dapat dipakai.

Gunakan browser untuk mengecek lebar desktop dan ponsel; periksa juga bahwa hasil tidak stale setelah nilai berubah. Contoh input hanya untuk eksplorasi, bukan bukti akurasi model. Tidak ada nama cuaca atau kelas 4 dalam antarmuka.
- [x] Step 4: Bandingkan output dengan spesifikasi dan catat URL aplikasi serta lokasi cadangan untuk rollback.
