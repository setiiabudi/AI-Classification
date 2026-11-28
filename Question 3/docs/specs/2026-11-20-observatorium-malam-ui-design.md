# Rancangan UI observatorium malam

## Arah dan ruang lingkup

- Pengguna memilih rancangan **B — Observatorium cuaca**, lalu meminta motif lingkaran/radar di kanan atas diganti dengan **bulan sabit dan awan**. Pratinjau yang disetujui ada di `http://127.0.0.1:52342/` selama server desain aktif.
- Pertahankan formulir tujuh pengukuran, tombol **Isi contoh data** dan **Klasifikasikan**, serta struktur hasil `Hasil:`, `kelas X`, `penjelasan :` dengan paragraf lengkap yang sekarang.
- Ubah tampilan saja: logika prediksi, model, scaler, dataset, definisi label numerik 0–3, validasi, dan penjelasan bahwa label tidak memiliki arti kondisi cuaca tetap berlaku.

## Sistem visual

- Suasana **observatorium malam yang ramah**: latar biru malam mendalam, panel biru lebih terang, garis tipis biru keabu-abuan, dan aksen hijau-kebiruan lembut sebagai penanda tombol dan angka hasil. Hindari konotasi label 0–3 sebagai cuaca tertentu.
- Bagian atas adalah hero ringkas: tanda kecil `RUANG CUACA / KLASIFIKASI DATA`, judul `Setiap pengukuran punya pola.`, dan teks bahwa ini bukan prakiraan cuaca. Ilustrasi dekoratif bulan sabit dan satu awan berada di kanan atas; **tanpa lingkaran radar**. Gunakan SVG statis inline yang disembunyikan dari pembaca layar dan tidak bergantung pada internet.
- Form dan hasil tetap berdampingan pada layar lebar dan bertumpuk pada layar sempit. Keduanya berupa kartu berbingkai lembut. Header kartu boleh memiliki penanda `01 / Pengukuran` dan `02 / Hasil` tanpa mengubah heading yang bermakna.
- Isi form adalah teks terang pada panel gelap. Kotak input memiliki batas jelas, area fokus terlihat, dan tombol utama aksen kontras. Pastikan status hasil kosong, berhasil, dan kesalahan berbeda secara teks serta memiliki kontras memadai.
- Tipografi menggunakan font lokal/bawaan Gradio; judul besar dan ringkas, paragraf dengan jarak baris nyaman. Efek hanya berupa gradasi statis/glow halus; hormati preferensi pengurangan gerak.

## Keadaan dan perilaku

- Pertama kali dibuka: input tetap kosong; area hasil memuat petunjuk menunggu klasifikasi.
- Tombol contoh mengisi tujuh nilai tanpa langsung memprediksi. Perubahan input menghapus hasil lama. Saat klasifikasi berlangsung, tombol menunjukkan keadaan sibuk; jika input salah, pesannya spesifik dan nilai tidak hilang.
- Hasil sukses tetap berisi teks yang disetujui pengguna, bukan grafik skor. Keterangan terpisah bahwa kelas 0–3 hanya kode kategori dataset harus terbaca di tema gelap.
- Lebar layar 390 px tidak boleh bergeser horizontal, menyembunyikan ilustrasi di atas input, atau membuat tombol dan teks terlalu kecil. Tujuh input harus dapat dijangkau via keyboard dengan fokus terlihat.

## Verifikasi dan pemulihan

- Cadangkan `app.py` versi edukasi yang sedang berjalan sebelum mengubahnya. Jangan menimpa cadangan versi sebelum edukasi.
- Jalankan tes Python yang sudah ada, uji alur browser: contoh → prediksi → ubah input → kesalahan, inspeksi tangkapan layar desktop/ponsel, periksa konsol dan audit aksesibilitas otomatis.
- Jika tampilan tidak sesuai, pulihkan `app.py` dari cadangan versi edukasi dan jalankan kembali server.
