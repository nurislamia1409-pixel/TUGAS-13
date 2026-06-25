Berikut adalah rancangan detail untuk file `README.md` yang menjelaskan alur kerja dari *source code* Python di VS Code tersebut. Menyusun dokumentasi terstruktur seperti ini adalah kebiasaan yang sangat baik dalam praktik Rekayasa Perangkat Lunak untuk memastikan kode mudah dipahami, dilacak, dan dikelola oleh siapa saja yang membacanya.

Kamu bisa langsung menyalin teks di bawah ini dan menyimpannya sebagai file `README.md` di dalam satu *folder* proyek VS Code kamu.

---

# Laporan Tugas Lanjutan: Implementasi Q-Learning pada Taxi-v3

Repositori ini berisi implementasi algoritma Q-Learning untuk menyelesaikan masalah rute optimal pada *environment* `Taxi-v3` menggunakan pustaka Gymnasium. Berbeda dengan implementasi berbasis *notebook*, kode ini disusun menggunakan struktur skrip Python fungsional standar agar lebih rapi dan modular saat dijalankan melalui *Integrated Development Environment* (IDE) seperti VS Code.

## Persyaratan Lingkungan (Prerequisites)

Pastikan lingkungan Python sudah terpasang pustaka berikut sebelum menjalankan skrip:

* `gymnasium` (Pengganti versi lama `gym`)
* `numpy` (Untuk operasi matriks Q-Table)
* `matplotlib` (Untuk visualisasi grafik *reward*)

## Struktur dan Alur Logika Program

### 1. Fungsi `train_taxi(episodes, max_steps)`

Fungsi ini adalah inti dari algoritma *Reinforcement Learning*. Fungsi ini diisolasi agar kita dapat melakukan *training* berulang kali dengan jumlah episode yang berbeda tanpa harus menulis ulang kode.

* **Inisialisasi Environment dan Q-Table:** Kita membangun tabel matriks bernilai nol dengan dimensi baris sebanyak jumlah *state* (500) dan kolom sebanyak jumlah *action* (6).
* **Parameter Hyperparameter:** * `alpha = 0.1` (*Learning Rate*): Menentukan seberapa besar informasi baru menimpa informasi lama.
* `gamma = 0.99` (*Discount Factor*): Memberikan bobot tinggi pada *reward* di masa depan.
* `epsilon`: Dimulai dari 1.0 untuk fase *exploration* (mencoba rute acak) dan secara perlahan menyusut (*decay*) hingga 0.01 untuk beralih ke fase *exploitation* (memanfaatkan Q-Table).


* **Siklus Training:** Di dalam perulangan bersarang (*nested loop*), agen akan mengeksekusi tindakan, menerima *reward*, pindah ke *state* baru, dan memperbarui nilai di dalam Q-Table menggunakan Persamaan Bellman.
* **Pelacakan Evaluasi:** Fungsi ini mencatat total *reward* setiap episode dan menghitung rata-ratanya setiap 100 episode untuk memantau performa agen.

### 2. Fungsi `main()`

Fungsi ini bertindak sebagai konduktor utama yang mengatur urutan jalannya program dari awal hingga akhir.

* **Eksekusi Skenario:** Memanggil fungsi `train_taxi()` tiga kali untuk menguji performa agen pada durasi *training* 1000, 2000, dan 5000 episode.
* **Pencetakan Hasil:** Menampilkan perbandingan performa agen di terminal berdasarkan nilai rata-rata *reward* pada 100 episode terakhir dari masing-masing skenario.
* **Visualisasi Grafik:** Menggunakan `matplotlib.pyplot` untuk memunculkan jendela grafik interaktif. Grafik ini memperlihatkan kurva pembelajaran agen. Jendela ini bertindak sebagai *blocking proses*, artinya skrip akan terhenti sejenak hingga pengguna menutup jendela grafik tersebut.
* **Pengujian (Testing):** Setelah grafik ditutup, fungsi akan memicu *environment* Taxi-v3 dengan mode render visualisasi visual (`render_mode="human"`). Agen terbaik (hasil 5000 episode) akan mendemonstrasikan kemampuannya menjemput dan mengantar penumpang secara optimal murni menggunakan eksploitasi Q-Table.

### 3. Blok Kondisional Entry Point

Di bagian paling bawah skrip terdapat baris `if __name__ == "__main__":`. Ini adalah praktik standar Python untuk memastikan bahwa fungsi `main()` hanya akan dieksekusi jika *file* ini dijalankan secara langsung sebagai skrip utama, bukan ketika di-*import* sebagai modul oleh *file* Python lain.

## Analisis Hasil Simulasi

Berdasarkan log keluaran saat program dijalankan, dapat diamati bahwa:

* Hasil rata-rata *reward* pada **1000 episode** umumnya masih sangat rendah (seringkali negatif) karena agen belum selesai memetakan seluruh *state*.
* Hasil pada **2000 episode** menunjukkan peningkatan performa, agen mulai memahami titik jemput dan tujuan penumpang.
* Hasil pada **5000 episode** mencapai titik konvergensi optimal. Agen tidak lagi melakukan tindakan konyol seperti menabrak tembok atau menurunkan penumpang di lokasi yang salah. Hal ini dibuktikan dari keberhasilan agen pada tahap *testing* yang selalu mendapatkan akumulasi *reward* tinggi (di atas 5) dalam langkah yang sangat efisien.