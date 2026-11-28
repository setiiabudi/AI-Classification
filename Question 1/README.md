# SMS Spam Detector — Indonesia dan Inggris

Aplikasi Gradio ini mengklasifikasikan SMS sebagai **Spam** atau **Ham**. Bila SMS Indonesia terdeteksi Spam, aplikasi memberi rincian **Promo**, **Penipuan**, atau **Jenis belum diketahui**. Untuk SMS Inggris, jenis spam selalu belum diketahui karena data Inggris hanya berlabel spam/ham. Hasil model adalah perkiraan, bukan jaminan keamanan pesan.

## Menjalankan secara lokal

Gunakan Python 3.11 di WSL Linux. Dari folder proyek:

```bash
python3 -m venv --copies .venv-linux
.venv-linux/bin/python3 -m pip install -r requirements-linux.lock
.venv-linux/bin/python3 -m src.bilingual_train
.venv-linux/bin/python3 -m src.bilingual_evaluation
.venv-linux/bin/python3 app.py
```

Buka alamat yang dicetak Gradio (biasanya `http://127.0.0.1:7860`). Pada PowerShell di `C:\AI\Question 1`, awali perintah Linux dengan `wsl --exec`; lingkungan `.venv-linux` yang sudah disiapkan tidak perlu dibuat atau diinstal ulang. Hentikan server dengan Ctrl+C. Python Windows di komputer ini belum dapat memuat DLL `scikit-learn` karena kebijakan sistem.

Di halaman aplikasi, pilih **Bahasa tampilan** (Indonesia/English) dan **Bahasa SMS** secara terpisah, masukkan SMS (maksimal 2.000 karakter), lalu tekan **Periksa SMS** atau **Check SMS**. Bahasa tampilan langsung memperbarui seluruh teks dan disimpan di `localStorage` untuk kunjungan berikutnya; pilihan ini tidak mengubah bahasa SMS yang dianalisis oleh model. Penghitung karakter dan indikator proses membantu saat mengetik dan menunggu hasil. Badge **PESAN AMAN** berarti model memilih Ham; badge ini **bukan** jaminan bahwa isi SMS benar-benar aman.

Untuk menjalankan tes:

```bash
.venv-linux/bin/python3 -m unittest discover -s tests -v
```

Detail lingkungan dan dependensi: `docs/SETUP-LINUX.md`, `requirements.txt` (dependensi langsung), dan `requirements-linux.lock` (versi seluruh paket pada WSL). Berkas dataset dan model tidak disertakan dalam Git; langkah di atas untuk salinan proyek lokal yang masih memiliki berkas-berkas tersebut.

## Sumber data dan keputusan pelatihan

| Berkas lokal | Peran |
| --- | --- |
| `datasets/mail_data.csv` | SMS Inggris awal; pemisahan lama tetap digunakan dan data uji lama tidak masuk pelatihan baru. |
| `datasets/sms_scam_detection_dataset_merged_with_lang.csv` | Hanya baris dengan bahasa `en`/`english`, label ham/spam, dan isi yang valid dipilih; pesan identik dengan data lama tidak digandakan. Banyak baris lain bukan SMS atau tidak memiliki penanda bahasa. |
| `datasets/dataset_sms_spam_v2.csv` | Data utama SMS Indonesia, berlabel normal/promo/penipuan. Normal menjadi Ham; promo dan penipuan menjadi Spam pada tahap utama. Tahap kedua mengenali Promo atau Penipuan dari SMS spam. |
| `datasets/spam.csv` | Email terjemahan berlabel spam/ham: dibandingkan sebagai tambahan pada validasi SMS **latih** dan digunakan sebagai uji luar domain terpisah. Pada pelatihan yang tercatat saat ini, data ini **tidak dipilih** untuk pelatihan model SMS karena tidak memberi manfaat sesuai kriteria validasi. |

Dataset dipisahkan berdasarkan **teks pesan yang identik**, bukan nomor baris. Model menyimpan checksum dataset, keanggotaan data latih/uji, versi scikit-learn, dan checksum model dalam `models/bilingual_manifest.json`. Artefak baru disimpan terpisah dari `models/spam_pipeline.pkl` lama. `src.bilingual_evaluation` menolak data atau model yang tidak sesuai manifest dan menulis hasil di `outputs/bilingual_report.json`.

## Hasil evaluasi lokal

Hasil dari model dan split yang saat ini tersedia secara lokal (lihat JSON untuk angka lengkap):

| Data uji | Sampel | Spam recall | Spam precision | Spam terlewat | Pesan normal salah ditandai |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMS Inggris | 1.309 | 90,1% | 100,0% | 24 | 0 |
| SMS Indonesia | 229 | 97,4% | 96,6% | 3 | 4 |
| Email terjemahan (di luar domain SMS) | 424 | 51,1% | 69,0% | 115 | 54 |

Rincian kelas Indonesia pada SMS uji: recall **Normal 96,5%**, **Promo 87,5%**, **Penipuan 95,5%**. Kategori “Jenis belum diketahui” adalah pilihan ketika model jenis tidak cukup yakin, **bukan** kategori spam lain yang pernah dilatih. Nilai batas pilihannya diperoleh dari validasi pada data latih, dan persentase keyakinan yang belum terkalibrasi tidak ditampilkan ke pengguna.

Data uji Inggris mencakup data uji lama yang hasilnya sudah pernah dilihat; peningkatan dari angka versi lama **tidak dapat diklaim sebagai bukti generalisasi yang belum pernah diuji**. Data uji Indonesia kecil dan berasal dari korpus tertentu; belum mewakili semua SMS Indonesia baru. Pemeriksaan asal, lisensi, dan informasi pribadi pada CSV/model masih diperlukan sebelum distribusi publik. Aplikasi, dataset, maupun model belum dipublikasikan.
