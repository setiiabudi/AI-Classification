# Rancangan rilis publik SMS Spam Detector

Tanggal: 2026-11-17
Status: rancangan disetujui secara lisan; menunggu peninjauan dokumen oleh pemilik proyek.

## Tujuan dan batas rilis

Terbitkan repositori GitHub yang mudah dijalankan dan demo Gradio publik yang jelas, dapat diuji, dan jujur tentang keterbatasannya. Rilis pertama hanya mengklaim evaluasi untuk SMS berbahasa Inggris. Antarmuka dapat menggunakan bahasa Indonesia; bahasa antarmuka tidak menyiratkan dukungan model terhadap SMS Indonesia. Dukungan SMS Indonesia menjadi tahap terpisah setelah tersedia data berlabel yang boleh digunakan dan hasil evaluasi khusus bahasa tersebut.

Keberhasilan rilis pertama berarti: aplikasi dapat dijalankan dari petunjuk README pada lingkungan yang didukung; demo publik dapat memprediksi pesan Inggris; hasil, batasan, dan metrik sesuai evaluasi yang dapat direproduksi; dan pemeriksaan otomatis berjalan pada lingkungan CI yang mendukung dependensi. Publikasi repositori dan penyediaan layanan hosting memerlukan akun/akses pemilik proyek.

## Pendekatan yang dipilih

Pendekatan bertahap dipilih daripada hanya merapikan tampilan atau menunggu model dwibahasa. Pertahankan Gradio dan pipeline scikit-learn. Hindari mengganti stack, menambah akun pengguna, menyimpan riwayat SMS, dan mengklaim pemeriksaan keamanan pesan secara pasti.

## Arsitektur dan tanggung jawab

- `src/preprocessing.py`: membaca dan memvalidasi format serta label dataset.
- `src/spam_split.py`: mempertahankan pemisahan kelompok berdasarkan teks pesan yang identik, metadata sumber, dan verifikasi kecocokan model. Perubahan terhadap kontrak manifest harus disengaja dan diuji.
- `src/train.py`: melatih kandidat hanya dari bagian latih; pemilihan kandidat memakai validasi berkelompok di bagian latih, lalu menyimpan model terpilih beserta metadata versi dan konfigurasi. Jangan memilih ambang atau model dari skor data uji.
- `src/evaluation.py`: menghitung metrik dan matriks kebingungan dari bagian uji yang tersimpan, serta menghasilkan keluaran terstruktur yang bisa dibaca aplikasi/README. Dataset uji ini pernah diperiksa dalam versi proyek saat ini; dokumentasi harus mengungkap riwayat tersebut, bukan menyebutnya uji yang belum pernah dilihat.
- `src/predict.py`: memuat artefak model tepercaya yang dibundel dengan aplikasi, memvalidasi pesan, dan mengembalikan label serta nilai model; muat ulang artefak hanya bila perlu, bukan untuk setiap prediksi. Verifikasi keterkaitan model dan metadata saat inisialisasi.
- `app.py` dan berkas gaya terpisah: antarmuka dan penghubung fungsi prediksi tanpa mencampur ratusan baris CSS dengan logika aplikasi. Tampilan metrik mengambil hasil evaluasi yang disimpan, bukan angka contoh yang ditulis manual.

Alur inferensi: teks dari pengguna → validasi bukan kosong dan maksimal 2.000 karakter → pipeline TF-IDF/model → hasil berlabel “Terindikasi spam” atau “Terklasifikasi sebagai pesan biasa”. Rilis pertama tidak menampilkan persentase keyakinan karena probabilitas model belum dikalibrasi dan diuji sebagai ukuran kepastian. Pesan SMS tidak disimpan sebagai riwayat aplikasi.

## Arah antarmuka dan cakupan keadaan

Arah visual adalah produk yang tepercaya: latar terang, ruang baca lapang, kontras jelas, warna status yang juga disertai teks, dan tipografi yang mudah dibaca. Layar utama menonjolkan input dan hasil; penjelasan cara kerja serta metrik ditampilkan sebagai informasi pendukung, tidak menghalangi tugas utama. Desain harus dapat digunakan di ponsel dan dengan keyboard.

Keadaan layar utama:

| Keadaan | Perilaku |
| --- | --- |
| Pertama kali / belum ada hasil | Petunjuk singkat dan contoh cakupan bahasa sebelum pengguna mengirim pesan. |
| Input kosong atau hanya spasi | Pesan validasi yang terlihat dan dapat dipahami pembaca layar; tidak menjalankan model. |
| Input lebih dari 2.000 karakter | Tampilkan batas yang jelas; tidak menjalankan model sampai pesan dipersingkat. |
| Memproses | Tombol dan status memberi umpan balik agar pengguna tahu prediksi sedang berlangsung. |
| Hasil spam | Label dan penjelasan singkat; tidak menjanjikan kebenaran mutlak. |
| Hasil pesan biasa | Tidak memakai kata “aman”; ingatkan bahwa spam masih bisa terlewat. |
| Model/artefak gagal dimuat atau prediksi gagal | Pesan yang dapat ditindaklanjuti tanpa membeberkan detail internal atau teks pengguna. |
| Metrik tidak tersedia | Pesan bahwa evaluasi belum tersedia; jangan tampilkan angka lama seakan-akan terkini. |

Peringatan “model baru dievaluasi untuk SMS Inggris” harus terlihat dekat input dan penjelasan hasil. Demo tidak mengandalkan deteksi bahasa otomatis untuk menjamin dukungan; README dan tampilan menerangkan bahwa SMS Indonesia belum tervalidasi. Gunakan komponen Gradio yang berlabel, indikator fokus jelas, dan pembaruan status yang dapat diakses.

## Evaluasi, data, dan klaim

Pertahankan pencegahan kebocoran pesan duplikat dan simpan provenance dataset, split, serta model. Bandingkan model baseline dan kandidat yang masuk akal memakai validasi berkelompok di bagian latih. Kriteria utama adalah kemampuan menangkap spam, dengan precision dan dampak false positive ikut ditampilkan; hasil akhir dilaporkan dari split uji yang tersimpan, mencakup spam recall, spam precision, F1, jumlah false negative/false positive, dan ukuran sampel. Jangan menjanjikan peningkatan skor sebelum pengukuran.

Sebelum menyertakan CSV dalam repositori atau host publik, pastikan sumber, atribusi, dan izin redistribusi dataset. Bila izin belum dapat dipastikan, jangan sertakan CSV dalam publikasi: sediakan petunjuk memperoleh data dari sumber resmi dan cara memverifikasi checksum, lalu sesuaikan alur build agar aplikasi tetap dapat dijalankan dengan artefak model yang boleh didistribusikan. Lakukan pemeriksaan izin terpisah untuk artefak model yang dilatih dari data itu sebelum publikasi.

## Repositori dan deployment

Perbarui README agar mencerminkan aplikasi sebenarnya, instruksi instalasi/train/evaluate/run, metrik dan batasan, sumber data, serta cara mencoba demo. Tambahkan `.gitignore`, versi dependensi yang ditetapkan dan diuji, dan konfigurasi CI untuk pengujian pada Python/OS yang didukung. Siapkan konfigurasi Gradio untuk hosting seperti Hugging Face Spaces, dengan cara menjalankan yang sama secara lokal dan di host. Jangan mengandalkan path absolut komputer pengembang atau file rahasia. GitHub dan Space dibuat/dihubungkan setelah pemilik menyediakan akun serta izin yang diperlukan.

## Verifikasi dan kriteria penerimaan

1. Tes otomatis memverifikasi pemisahan grup, provenance/checksum, evaluasi yang mengacu pada split tersimpan, serta validasi input dan hasil prediksi; tes tidak bergantung pada path sementara Windows tertentu.
2. Pemeriksaan manual mengecek tampilan desktop/ponsel, navigasi keyboard, status awal/memuat/kesalahan/hasil, dan ketepatan teks batasan bahasa.
3. Keluaran evaluasi cocok dengan angka yang dipublikasikan di UI dan README; jika model berubah, angka diperbarui dari proses evaluasi, tidak disalin dari versi lama.
4. CI dan build demo berjalan pada lingkungan yang benar-benar dapat memuat dependensi scikit-learn. Pengujian lokal saat peninjauan ini tertahan oleh kebijakan Windows yang memblokir DLL `scikit-learn`; kegagalan lingkungan tersebut tidak boleh dilaporkan sebagai tes lulus.
5. Tautan repo dan demo diverifikasi dapat dibuka dari luar setelah pemilik proyek mengizinkan publikasi.

## Tahap kedua: SMS Indonesia

Temukan atau kumpulkan dataset SMS Indonesia berlabel dengan izin yang memadai dan proses perlindungan data yang sesuai, audit kualitas label dan duplikasi, lalu lakukan pelatihan/evaluasi terpisah per bahasa. Tambahkan dukungan SMS Indonesia dan ubah klaim demo hanya setelah hasil evaluasi yang relevan tersedia.
