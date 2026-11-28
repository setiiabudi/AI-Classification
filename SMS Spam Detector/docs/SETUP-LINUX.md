# Menjalankan pengujian di WSL Linux

Pengujian proyek disiapkan di Python 3.11 WSL, terpisah dari instalasi Python Windows. Jalankan perintah dari folder proyek; di PowerShell, tambahkan awalan `wsl --exec` pada setiap perintah Linux berikut.

```bash
python3 -m venv --copies .venv-linux
.venv-linux/bin/python3 -m pip install -r requirements-linux.lock
.venv-linux/bin/python3 -m pip check
.venv-linux/bin/python3 -m unittest discover -s tests -v
```

`requirements.txt` mencatat dependensi langsung dengan versi yang diuji; `requirements-linux.lock` mencatat seluruh paket terpasang dalam lingkungan Linux pengujian. Folder `.venv-linux/` diabaikan oleh Git. Menjalankan perintah di atas tidak mengubah paket Python Windows.

Semua CSV dalam `datasets/`, model dan manifest dalam `models/`, serta laporan dalam `outputs/` masih tersedia lokal tetapi sengaja dikecualikan dari Git. Data dapat memuat isi pesan nyata dan sumber/izin distribusi semua CSV belum diverifikasi. Tes integrasi dan aplikasi saat ini memerlukan dataset dan model lokal tersebut; salinan baru dari repo saja belum bisa menjalankannya sampai cara distribusi data serta artefak diputuskan. Untuk membuat ulang model dua bahasa dan laporannya, jalankan `wsl --exec .venv-linux/bin/python3 -m src.bilingual_train` lalu `wsl --exec .venv-linux/bin/python3 -m src.bilingual_evaluation` dari PowerShell di folder proyek.
