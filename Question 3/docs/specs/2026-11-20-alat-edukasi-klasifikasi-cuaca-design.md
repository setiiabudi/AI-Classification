# Rancangan alat edukasi klasifikasi cuaca

## Tujuan dan batasan

- Sasaran: siapa saja yang ingin mencoba klasifikasi data pengukuran cuaca, tanpa harus mengetahui machine learning.
- Aplikasi mengklasifikasikan tujuh pengukuran yang dimasukkan pengguna; ini bukan prakiraan cuaca berdasarkan lokasi atau waktu.
- Dataset saat ini hanya memuat label numerik 0, 1, 2, dan 3 tanpa penjelasan arti kondisi cuaca masing-masing label. Jangan menciptakan nama cuaca atau mengasumsikan ada kelas 4.
- Pertahankan model dan scaler yang sudah ada untuk perubahan antarmuka ini. Evaluasi ulang keandalan model merupakan pekerjaan terpisah sebelum klaim performa kepada publik.

## Arah tampilan

- Ikuti pilihan pengguna: tampilan B, formulir sederhana sebagai fokus, bukan alur bertahap atau katalog contoh.
- Bahasa Indonesia konsisten, tata letak tenang dan mudah dibaca, kontras memadai, label input jelas, kendali ramah keyboard dan layar sentuh.
- Pada layar lebar, formulir dan hasil bisa berdampingan; pada ponsel, hasil mengikuti formulir secara vertikal.
- Tujuh input tetap tersedia dengan nama dan informasi rentang dari dataset sebagai panduan, bukan batas keras. Tampilkan satuan hanya yang diketahui dari data (suhu °C dan arah angin derajat); jangan menebak satuan lain.
- Satu tombol sekunder **Isi contoh data** mengisi seluruh tujuh pengukuran dari satu baris dataset yang sudah diverifikasi; pengguna bebas mengubahnya. Tombol utama **Klasifikasikan** menjalankan prediksi.

## Alur dan hasil

1. Pengunjung melihat penjelasan singkat: alat ini mengklasifikasikan data yang dimasukkan dan tidak meramalkan cuaca.
2. Pengunjung mengisi nilai sendiri atau menekan **Isi contoh data**, lalu dapat mengedit nilainya.
3. Saat **Klasifikasikan** ditekan, validasi dijalankan. Input tetap dipertahankan bila terjadi kesalahan.
4. Bila berhasil, area hasil hanya menampilkan struktur berikut (dengan X diganti nomor prediksi):

   **Hasil:**

   **kelas X**

   **penjelasan :**

   Model membandingkan tujuh pengukuran yang Anda masukkan dengan pola yang dipelajarinya dari dataset. Skor Kelas X paling tinggi dibandingkan Kelas [tiga label lainnya], sehingga model memilih Kelas X.

   Daftar label lainnya dibuat dari kelas model yang benar-benar tersedia, tanpa menebak label atau menampilkan grafik probabilitas. Pilihan kelas diperoleh dari skor prediksi model; kalimat ini menjelaskan aturan pemilihan kelas, bukan penyebab kausal dari satu fitur tertentu.
5. Keterangan terpisah, dekat area hasil tetapi bukan bagian dari paragraf hasil, menyatakan: **Kelas 0–3 adalah kode kategori pada dataset. Dataset tidak memberikan arti kondisi cuaca untuk tiap kelas.**

## Keadaan antarmuka dan pemulihan

- Sebelum prediksi: tampilkan petunjuk singkat di area hasil, bukan contoh hasil yang seolah-olah sudah dihitung.
- Saat prediksi berlangsung: tombol utama menunjukkan keadaan sibuk dan mencegah pengiriman ganda.
- Input kosong, bukan angka, tak hingga, tekanan tidak positif, radiasi/kecepatan angin negatif, arah angin di luar 0–359°, atau urutan suhu yang tidak konsisten: tampilkan pesan tindakan yang spesifik dan pertahankan angka yang telah diisi.
- Kesalahan saat memuat atau menjalankan model: tampilkan pesan yang dapat dipahami dan ajakan mencoba lagi; jangan tampilkan traceback kepada pengunjung.
- Pengisian contoh tidak otomatis menjalankan prediksi; hasil yang lama dibersihkan atau ditandai belum sesuai sampai prediksi baru dijalankan.

## Batas teknis dan verifikasi

- Tetap gunakan antarmuka Gradio, `models/best_model.pkl`, `models/scaler.pkl`, dan urutan fitur yang sama dengan pelatihan.
- Pisahkan contoh input, teks penjelasan, dan logika pembentukan hasil agar mudah diuji. Hindari mengubah dataset atau menjalankan ulang pelatihan untuk perubahan ini.
- Verifikasi prediksi berhasil untuk contoh data, hasil selalu salah satu dari 0–3, paragraf menyebut tiga kelas lainnya dengan benar, kesalahan input ditangani, dan tampilan ponsel tetap dapat digunakan.
- Karena folder belum memakai Git, simpan salinan file yang akan diubah sebelum implementasi dan daftar file baru untuk memudahkan pemulihan keadaan awal.
