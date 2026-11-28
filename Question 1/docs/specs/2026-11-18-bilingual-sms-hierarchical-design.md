# Detektor SMS dua bahasa dengan rincian spam

Status: rancangan disetujui dalam percakapan; implementasi lokal saja.

## Pengalaman pengguna

Pengguna memilih bahasa SMS secara eksplisit (Indonesia atau Inggris), lalu memasukkan teks. Hasil utama selalu **Spam** atau **Ham**. Bila Spam Indonesia, tampilkan detail Promo, Penipuan, atau Jenis belum diketahui (saat pengklasifikasi jenis tidak cukup yakin); Spam Inggris selalu Jenis belum diketahui karena data Inggris tidak berlabel jenis. Ham tidak memiliki detail jenis. Jangan menyebut Ham sebagai pasti aman atau mempresentasikan probabilitas yang belum dikalibrasi sebagai kepastian.

Tampilan mengikuti arah produk tepercaya yang sudah ada: mudah dibaca di ponsel, label form jelas, fokus keyboard terlihat, status kosong/menunggu/gagal jelas, dan pesan keterbatasan di dekat hasil. Input kosong atau lebih dari 2.000 karakter ditolak sebelum prediksi; isi SMS tidak ditampilkan kembali sebagai HTML atau dicatat ke log.

## Data dan alur model

- Pertahankan model/split lama sebagai baseline. Inggris: gunakan bagian `lang in {en, english}` dari `sms_scam_detection_dataset_merged_with_lang.csv` dengan label ham/spam valid. Gabungkan data latih lama dan data Inggris baru yang tidak tumpang tindih; simpan grup yang cocok dengan data uji lama hanya di data uji. Baris dengan bahasa tidak diketahui dan baris seperti unggahan sosial tanpa verifikasi domain tidak masuk model. Evaluasi per sumber, jangan menyebut data uji lama sebagai belum pernah diinspeksi.
- Indonesia: `dataset_sms_spam_v2.csv` menjadi data acuan tiga label normal/promo/penipuan. Buat split berkelompok dari teks pesan, disimpan bersama checksum sumber dan versi library; holdout tidak digunakan untuk memilih model, ambang, atau manfaat sumber tambahan. Tahap pertama mempelajari normal vs (promo atau penipuan) untuk Spam/Ham; tahap kedua mempelajari promo vs penipuan hanya dari data latih spam. Bila tahap kedua tidak cukup yakin, detail Jenis belum diketahui berarti ketidakpastian jenis, bukan kelas 'lainnya' yang terlatih.
- `spam.csv` adalah data email terjemahan dua label: bandingkan pada validasi berkelompok dari SMS latih apakah penambahannya pada tahap pertama memberi manfaat tanpa menaikkan salah-tandai berlebihan. Jika tidak, jangan gabungkan untuk prediksi SMS; selalu catat hasil diagnostik terpisah di luar domain dengan keluaran Indo Spam/Ham. Jangan gunakan untuk melatih tahap detail.
- Simpan model baru di berkas terpisah dengan manifest checksum sumber, split, model, dan ringkasan metrik. Aplikasi memverifikasi artefak sebelum pemuatan. Jangan memuat model dari input pengguna atau mengubah model baseline tanpa izin.

## Verifikasi

Tes mencakup normalisasi label, pemisahan grup tanpa overlap lintas sumber, pemilihan model tanpa mengintip holdout, pemetaan hasil tingkat utama/detail, input salah, model hilang, dan pelaporan metrik per kelas. Jalankan tes di `.venv-linux/` lalu prediksi contoh dan evaluasi nyata; laporkan jumlah spam yang terlewat dan pesan normal yang salah ditandai. Tetap lokal: seluruh CSV dan model dikecualikan dari Git; publikasi butuh persetujuan baru dan tinjauan hak distribusi.
