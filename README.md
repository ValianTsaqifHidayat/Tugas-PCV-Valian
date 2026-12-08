# Tugas PCV – Pengolahan Citra dan Video

**Nama:** Valian Tsaqif Hidayat
**NRP:** 5024241070
**Mata kuliah:** Pengolahan Citra dan Video (Semester 5)

Repository ini berisi lima tugas *live code* pengolahan citra dan video dengan **Python, OpenCV, dan NumPy**. Setiap tugas bisa dijalankan dengan tiga sumber input:

1. **Kamera laptop** (live / real-time)
2. **Video rekaman** (file di folder `video/`)
3. **Foto** (semua gambar di folder `foto/`)

Tampilan program selalu membandingkan **gambar asli (kiri)** dengan **hasil pengolahan (kanan)**. Pada hasil juga ditampilkan nama mode, parameter yang sedang dipakai, dan FPS.

---

## 1. Daftar tugas

| Tugas | Isi yang diminta | File |
|---|---|---|
| 1-Intro | Read image, show image, filter warna citra, filter warna video | `intro.py` |
| 2-ti-eq | Transformasi intensitas dan ekualisasi histogram, **tanpa** fungsi bawaan package | `ti-eq.py` |
| 3-filter-spasial | Penerapan filter spasial | `filter-spasial.py` |
| 4-model-warna | Konversi RGB, CMYK, HSI, HSV | `model-warna.py` |
| 5-morphology | Erosi, dilasi, opening, closing | `morphology.py` |
| (modul bersama) | Sumber input, tampilan, penyimpanan hasil | `util_citra.py` |

## 2. Struktur repository

```
Tugas PCV/
├── intro.py              # tugas 1
├── ti-eq.py              # tugas 2
├── filter-spasial.py     # tugas 3
├── model-warna.py        # tugas 4
├── morphology.py         # tugas 5
├── util_citra.py         # modul bersama (input, tampilan, simpan hasil, batch)
├── foto/                 # foto masukan (foto 1 ... foto 5)
├── video/                # video masukan (video.mp4)
├── hasil/                # keluaran program (tidak ikut di-push, lihat .gitignore)
│   ├── 1-Intro/
│   ├── 2-ti-eq/
│   ├── 3-filter-spasial/
│   ├── 4-model-warna/
│   └── 5-morphology/
└── dokumentasi/          # gambar hasil yang dipakai di README ini
```

Folder `hasil/` diisi otomatis saat program menyimpan hasil (tombol `s`, `v`, atau mode `--batch`). Isinya tidak ikut ke GitHub karena ada di `.gitignore`.

---

## 3. Persiapan dan cara menjalankan

Butuh Python 3 dengan `opencv-python` dan `numpy`:

```
pip install opencv-python numpy
```

Jalankan salah satu tugas (di Windows bisa memakai `py` sebagai pengganti `python`):

```
python intro.py
python ti-eq.py
python filter-spasial.py
python model-warna.py
python morphology.py
```

Program menampilkan menu pilihan sumber input:

```
Pilih sumber input:
  1) Kamera laptop (live)
  2) Video rekaman   (folder video/)
  3) Foto            (folder foto/)
  0) Keluar
```

Menu bisa dilewati dengan opsi berikut:

| Opsi | Fungsi |
|---|---|
| `--sumber kamera` / `video` / `foto` | Langsung memilih sumber input |
| `--kamera 1` | Memakai kamera nomor lain (bawaan 0) |
| `--file nama.mp4` | Memilih file video di folder `video/` |
| `--mode N` | Mulai dari mode nomor N |
| `--lebar W` | Lebar maksimum gambar yang diproses (0 = ukuran asli) |
| `--batch` | Proses semua foto dan video **tanpa jendela**, hasil langsung disimpan ke `hasil/` |

Contoh:

```
python intro.py --sumber kamera
python filter-spasial.py --sumber video --file video.mp4
python morphology.py --sumber foto --mode 6
python model-warna.py --batch --sumber foto      # semua foto x semua mode -> hasil/4-model-warna/
```

Jika kamera tidak terbuka, tutup aplikasi lain yang memakai kamera atau coba `--kamera 1`.

## 4. Tombol

**Berlaku di semua tugas:**

| Tombol | Fungsi |
|---|---|
| `m` / `b` | Mode berikutnya / sebelumnya (`1`–`9` langsung ke mode itu) |
| `s` | Simpan hasil saat ini sebagai PNG |
| `v` | Mulai / berhenti merekam hasil ke video MP4 (kamera dan video) |
| spasi | Jeda / lanjut (kamera dan video) |
| `a` / `d` | Foto sebelumnya / berikutnya (foto) |
| `x` | Ekspor **semua foto × semua mode** ke `hasil/` (foto) |
| `q` / `ESC` | Keluar |

Tombol tambahan tiap tugas tertulis di bagian masing-masing dan juga ditampilkan di terminal saat program dimulai.

---

## 5. Dokumentasi tiap tugas

Gambar contoh di bagian ini dibuat dari satu foto yang sama (`foto 1.jpeg`, foto kucing) memakai kode di repository ini.

| Foto asli |
|---|
| ![Foto asli](dokumentasi/foto-asli.jpeg) |

### 5.1 Tugas 1 – Intro (`intro.py`)

Mengenalkan dasar pengolahan citra:

- **Membaca citra**: `cv2.imread` (di `util_citra.py` dibungkus dengan `np.fromfile` + `cv2.imdecode` supaya path yang berspasi aman di Windows), atau `cv2.VideoCapture` untuk kamera dan video.
- **Menampilkan citra**: `cv2.imshow`. Mode pertama menampilkan informasi citra: ukuran (lebar × tinggi), jumlah kanal, dan tipe data.
- **Filter warna**:
  - *Filter kanal*: hanya kanal Merah, Hijau, atau Biru yang dipertahankan, kanal lain dinolkan.
  - *Filter warna HSV*: piksel yang hue-nya berada pada rentang warna dipertahankan, sisanya menjadi abu-abu atau hitam. Merah memakai dua rentang karena hue bersifat melingkar (dekat 0 dan dekat 179).

| Warna | Rentang HSV (OpenCV: H 0–179, S 0–255, V 0–255) |
|---|---|
| Merah | H 0–10 dan 170–179, S ≥ 120, V ≥ 70 |
| Hijau | H 36–85, S ≥ 80, V ≥ 50 |
| Biru | H 100–130, S ≥ 80, V ≥ 50 |
| Kuning | H 20–35, S ≥ 100, V ≥ 100 |

**Daftar mode (12):** Asli + info citra, Grayscale, Kanal Merah, Kanal Hijau, Kanal Biru, Filter Warna Merah, Hijau, Biru, Kuning, Filter Warna Kustom (HSV), Sepia, Negatif.

- Grayscale dihitung manual: `Gray = 0,299 R + 0,587 G + 0,114 B`.
- Sepia memakai perkalian matriks 3×3 pada kanal warna.
- Negatif: `s = 255 − r`.

**Tombol tambahan:**

| Tombol | Fungsi |
|---|---|
| `c` | Warna sisa menjadi abu-abu atau hitam |
| `[` / `]` | Mode kustom: hue −5 / +5 |
| `-` / `=` | Mode kustom: lebar rentang hue −2 / +2 |

![Hasil tugas 1](dokumentasi/1-intro.jpg)

### 5.2 Tugas 2 – Transformasi intensitas dan ekualisasi histogram (`ti-eq.py`)

**Aturan tugas: tidak memakai fungsi bawaan package** untuk transformasi intensitas dan ekualisasi. Karena itu:

- Tidak dipakai `cv2.equalizeHist`, `cv2.calcHist`, `np.histogram`, `skimage`, dan sejenisnya.
- **Histogram dihitung sendiri**: untuk setiap tingkat keabuan `k` dihitung jumlah piksel yang bernilai `k`.
- **CDF dihitung sendiri** dengan loop akumulasi `p(r_k) = n_k / (M·N)`.
- Setiap transformasi dibuat sebagai **tabel LUT** `s = T(r)` (256 nilai) dari rumusnya, lalu diterapkan ke seluruh piksel dengan indexing: `hasil = lut[citra]`.
- NumPy hanya dipakai untuk operasi array dasar (aritmetika, indexing, log, pangkat). Citra diproses sebagai grayscale.

| Mode | Rumus |
|---|---|
| Grayscale (asli) | `s = r` |
| Negatif | `s = (L − 1) − r` |
| Log | `s = c · log(1 + r)`, dengan `c = (L − 1) / log(L)` |
| Gamma | `s = 255 · (r / 255)^γ` (γ bawaan 0,5) |
| Contrast stretching | `s = (r − r_min) / (r_max − r_min) · 255`, dengan `r_min` dan `r_max` diambil dari persentil 1 % dan 99 % |
| Threshold | `s = 255` jika `r ≥ T`, selain itu `0` (T bawaan 128) |
| Piecewise linear | Tiga segmen linear melalui titik (70, 30) dan (180, 220) |
| Ekualisasi histogram | `s_k = floor((L − 1) · Σ_{j≤k} p(r_j) + 0,5)` |

Di pojok kanan atas ditampilkan histogram (abu-abu = asli, hijau = hasil). Pada mode ekualisasi, histogram hasil dihitung dari pemetaan `k → s_k`.

**Tombol tambahan:**

| Tombol | Fungsi |
|---|---|
| `[` / `]` | γ −0,1 / +0,1 |
| `-` / `=` | Threshold T −5 / +5 |
| `h` | Tampil / sembunyikan histogram |

![Hasil tugas 2](dokumentasi/2-ti-eq.jpg)

Pada contoh ini histogram foto asli (abu-abu) menumpuk di dekat dua ujung rentang, sedangkan histogram hasil ekualisasi (hijau) tersebar lebih merata pada rentang 0–255.

### 5.3 Tugas 3 – Filter spasial (`filter-spasial.py`)

Konvolusi **ditulis sendiri dengan NumPy**: kernel dibalik (flip), digeser ke seluruh citra, dan hasil kali dijumlahkan. Tepi citra ditangani dengan padding mengulang piksel tepi (`edge`). Mean dan Gaussian memakai kernel *separabel* (konvolusi 1D horizontal lalu vertikal) agar cepat untuk real-time.

| Kelompok | Mode | Keterangan |
|---|---|---|
| Penghalus | Mean, Gaussian | Rata-rata ukuran k × k; Gaussian dengan σ = (k − 1) / 4 |
| Penghalus (statistik urutan) | Median, Max, Min | Median untuk k = 3 memakai jaringan pengurutan 9 nilai (19 langkah), untuk k lebih besar memakai pengurutan |
| Penajam | Sharpen | Kernel `[[0,−1,0],[−1,5,−1],[0,−1,0]]` |
| Penajam | Unsharp masking | `g = f + (f − blur)` |
| Penajam | High-boost | `g = f + A · (f − blur)`, A bawaan 3,0 |
| Deteksi tepi | Laplacian | Kernel `[[0,1,0],[1,−4,1],[0,1,0]]`, ditampilkan sebagai nilai mutlak |
| Deteksi tepi | Sobel, Prewitt | Magnitudo `√(Gx² + Gy²)` |
| Uji | Noise garam-merica | 4 % piksel menjadi hitam atau putih |

**Tombol tambahan:**

| Tombol | Fungsi |
|---|---|
| `[` / `]` | Ukuran kernel lebih kecil / besar (3, 5, 7, 9) |
| `-` / `=` | Faktor high-boost A −0,5 / +0,5 |
| `c` | Proses berwarna / grayscale |
| `n` | Noise garam-merica on / off (untuk menguji filter median) |

![Hasil tugas 3](dokumentasi/3-filter-spasial.jpg)

Pada contoh, mode Median (k = 5) dijalankan pada gambar yang sudah diberi noise garam-merica. Untuk membandingkan dengan Mean atau Gaussian pada gambar ber-noise yang sama, aktifkan noise dengan tombol `n`. Laplacian, Sobel, dan Prewitt selalu ditampilkan dalam grayscale.

### 5.4 Tugas 4 – Model warna (`model-warna.py`)

Semua konversi memakai **rumus yang ditulis manual** (bukan `cv2.cvtColor`). Nilai R, G, B, C, M, Y, K, S, V, I berada pada rentang 0–1, sedangkan hue disimpan sebagai pecahan 0–1 (dikali 360 = derajat).

| Konversi | Rumus utama |
|---|---|
| RGB → CMYK | `K = 1 − max(R,G,B)`, `C = (1 − R − K) / (1 − K)`, M dan Y dengan cara yang sama |
| CMYK → RGB | `R = (1 − C)(1 − K)`, G dan B dengan cara yang sama |
| RGB → HSV | `V = max`, `S = (max − min) / max`, hue dari kasus kanal yang paling besar |
| HSV → RGB | Pembagian 6 sektor hue dengan `p = V(1−S)`, `q = V(1−S·f)`, `t = V(1−S(1−f))` |
| RGB → HSI | `I = (R+G+B)/3`, `S = 1 − min/I`, `θ = arccos(½[(R−G)+(R−B)] / √((R−G)²+(R−B)(G−B)))`, `H = θ` jika `B ≤ G`, selain itu `2π − θ` |
| HSI → RGB | Tiga sektor (RG, GB, BR), `x = I(1−S)`, `y = I(1 + S·cos H / cos(60° − H))`, `z = 3I − (x+y)` |

**Daftar mode (8):**

| No. | Mode | Isi |
|---|---|---|
| 1 | RGB (panel) | Asli, kanal R, G, B |
| 2 | CMYK (panel) | Kanal C, M, Y, K (tinta di atas kertas putih) |
| 3 | HSV (panel) | Asli, H (diwarnai), S, V |
| 4 | HSI (panel) | Asli, H (diwarnai), S, I |
| 5–7 | Rekonstruksi CMYK / HSV / HSI → RGB | Konversi ke model warna lalu kembali ke RGB, **galat maksimum** ditampilkan di layar (harus mendekati 0) |
| 8 | Manipulasi HSV | Geser hue, ubah saturasi dan value |

Hasil rekonstruksi pada `foto 1`:

| Konversi bolak-balik | Galat maksimum |
|---|---|
| RGB → CMYK → RGB | 0,000000 |
| RGB → HSV → RGB | 0,000000 |
| RGB → HSI → RGB | 0,000048 |

Galat yang hampir nol menunjukkan bahwa rumus konversi dan kebalikannya konsisten.

**Tombol tambahan (mode Manipulasi HSV):**

| Tombol | Fungsi |
|---|---|
| `[` / `]` | Hue −10° / +10° |
| `-` / `=` | Saturasi −0,1 / +0,1 |
| `,` / `.` | Value −0,1 / +0,1 |

![Hasil tugas 4: panel RGB, CMYK, HSV, HSI](dokumentasi/4-model-warna.jpg)

![Manipulasi HSV](dokumentasi/4b-manipulasi-hsv.jpg)

### 5.5 Tugas 5 – Morfologi (`morphology.py`)

Operasi morfologi **ditulis manual dengan NumPy** pada citra biner. Alur: frame → grayscale → binerisasi → operasi morfologi.

- **Binerisasi:** ambang otomatis dengan **metode Otsu** (ditulis manual, mencari T yang memaksimalkan varians antar-kelas) atau ambang manual. Pada `foto 1` Otsu menghasilkan T ≈ 101.
- **Structuring element (SE):** kotak, silang, atau bulat, ukuran ganjil 3–15.
- **Implementasi:** SE digeser ke seluruh citra dan tetangga digabung dengan `np.minimum` (erosi) atau `np.maximum` (dilasi). SE kotak dikerjakan secara separabel (dua operasi 1D) agar cepat. Pada tepi citra, erosi memakai padding 1 dan dilasi padding 0 supaya tepi tidak ikut terkikis.

| Operasi | Arti |
|---|---|
| Erosi | Piksel tetap 1 hanya jika **semua** tetangga sesuai SE bernilai 1 → objek mengecil, noise putih kecil hilang |
| Dilasi | Piksel menjadi 1 jika **ada** tetangga sesuai SE bernilai 1 → objek membesar, lubang kecil tertutup |
| Opening | Erosi lalu dilasi → menghapus objek atau noise putih kecil, bentuk utama tetap |
| Closing | Dilasi lalu erosi → menutup lubang atau celah hitam kecil, bentuk utama tetap |
| Gradien morfologi | Dilasi − erosi → garis tepi objek |
| Top-hat | Citra − opening → bagian terang yang kecil |
| Black-hat | Closing − citra → bagian gelap yang kecil |

**Daftar mode (9):** Biner (sebelum morfologi), Erosi, Dilasi, Opening, Closing, Panel perbandingan, Gradien morfologi, Top-hat, Black-hat.

**Tombol tambahan:**

| Tombol | Fungsi |
|---|---|
| `[` / `]` | Ukuran SE −2 / +2 |
| `e` | Ganti bentuk SE (kotak / silang / bulat) |
| `o` | Threshold Otsu otomatis / manual |
| `-` / `=` | Threshold manual T −5 / +5 |
| `i` | Balik biner (objek gelap ↔ terang) |

![Hasil tugas 5](dokumentasi/5-morphology.jpg)

---

## 6. Modul bersama (`util_citra.py`)

Supaya tiap tugas hanya perlu mendefinisikan **mode pengolahan citra**-nya, hal-hal umum ada di `util_citra.py`:

- Menu pemilihan sumber input dan pembacaan opsi (`argparse`).
- Membuka kamera (di Windows memakai `CAP_DSHOW` agar lebih cepat dan stabil), video, dan foto.
- Loop tampilan untuk kamera / video (dengan FPS, jeda, dan rekam) dan untuk foto (ganti foto dengan `a` / `d`).
- Tampilan **asli di kiri, hasil di kanan**, lengkap dengan nama mode dan parameter.
- Penyimpanan hasil: PNG (`s`), video MP4 (`v`, durasi video disesuaikan dengan waktu nyata), dan ekspor massal (`x` atau `--batch`) ke `hasil/<nama-tugas>/`.
- Fungsi bantu: `gray_manual` (grayscale manual), `panel` (menggabungkan beberapa gambar jadi satu grid), `perkecil` (mengecilkan gambar agar real-time).
- Lebar maksimum gambar yang diproses: 640 piksel untuk kamera dan video, 1280 piksel untuk foto.

Cara menambah mode baru: buat fungsi `mode(frame_bgr, params) -> citra`, lalu daftarkan ke daftar `MODES` di script tugas.

---

## 7. Hasil keluaran program

Contoh keluaran yang pernah dihasilkan ada di `hasil/` (hanya di komputer lokal): rekaman kamera dan gambar untuk tiap tugas, misalnya mode Negatif (tugas 1), Grayscale (tugas 2), Mean (tugas 3), panel RGB (tugas 4), dan Biner sebelum morfologi (tugas 5).

Video demo: **_(tempel link Google Drive di sini)_**

---

## 8. Catatan

- Judul tugas memakai nama `1-Intro.py` … `5-morphology`, sedangkan file di repository ini bernama `intro.py`, `ti-eq.py`, `filter-spasial.py`, `model-warna.py`, dan `morphology.py`.
- Tugas 2 mengikuti aturan tanpa fungsi bawaan package untuk transformasi intensitas dan ekualisasi. Pada tugas lain (misalnya `cv2.cvtColor` untuk konversi HSV di tugas 1), fungsi OpenCV dipakai untuk bagian yang tidak dibatasi aturan tersebut.
- Gambar di folder `dokumentasi/` dibuat dari `foto 1.jpeg` dengan parameter bawaan, kecuali ukuran kernel (k = 5) pada tugas 3 dan 5, serta gambar manipulasi HSV (hue +60°, saturasi ×1,5).