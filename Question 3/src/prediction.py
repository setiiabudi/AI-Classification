"""Validate weather measurements and explain the model's class selection."""

import math

import pandas as pd


FEATURE_COLUMNS = [
    "Pressure",
    "global_radiation",
    "temp_mean(c)",
    "temp_min(c)",
    "temp_max(c)",
    "Wind_Speed",
    "Wind_Bearing",
]

# First measurement row in datasets/weather.csv, used for trying the interface.
SAMPLE_VALUES = (971.5, 0.25, 9, 7, 10.7, 0, 0)


class InputError(ValueError):
    """An input that the visitor can correct."""


def validate_values(values):
    if len(values) != 7 or any(
        value is None or isinstance(value, str) and not value.strip()
        for value in values
    ):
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


def predict_class(values, model, scaler):
    """Return the class with the highest model score and explain the choice."""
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
