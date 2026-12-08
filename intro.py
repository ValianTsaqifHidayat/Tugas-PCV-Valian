"""
1-Intro.py
Isi: baca citra, tampilkan citra, filter warna citra, filter warna video.

Sumber input (dipilih lewat menu): kamera laptop, video di folder video/, foto di folder foto/.
Hasil disimpan di hasil/1-Intro/.

Jalankan:   python 1-Intro.py
Opsi:       --sumber kamera|video|foto   --kamera 1   --file nama.mp4   --batch
"""
import numpy as np
import cv2
import util_citra as util   # baca citra (imread), tampil (imshow), kamera/video (VideoCapture)

NAMA_TUGAS = "1-Intro"


# ---------------------------------------------------------------
# Baca & tampilkan citra: info dasar citra
# ---------------------------------------------------------------
def mode_asli(f, p):
    out = f.copy()
    h, w, c = f.shape
    util.teks(out, f"{w}x{h} px | {c} kanal | dtype={f.dtype}", (8, h - 10), 0.5, (0, 255, 0))
    return out


def mode_grayscale(f, p):
    return util.gray_manual(f)


# ---------------------------------------------------------------
# Filter warna: ambil satu kanal saja (B / G / R)
# ---------------------------------------------------------------
def buat_kanal(idx):
    def fn(f, p):
        out = np.zeros_like(f)
        out[..., idx] = f[..., idx]
        return out
    return fn


# ---------------------------------------------------------------
# Filter warna: isolasi warna dengan rentang HSV (OpenCV: H 0-179)
# ---------------------------------------------------------------
RENTANG = {
    "merah":  [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "hijau":  [((36, 80, 50), (85, 255, 255))],
    "biru":   [((100, 80, 50), (130, 255, 255))],
    "kuning": [((20, 100, 100), (35, 255, 255))],
}


def isolasi_warna(f, rentang, latar_abu):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    mask = np.zeros(f.shape[:2], np.uint8)
    for lo, hi in rentang:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    if latar_abu:                                   # warna lain jadi abu-abu
        abu = cv2.cvtColor(util.gray_manual(f), cv2.COLOR_GRAY2BGR)
        return np.where(mask[..., None] > 0, f, abu)
    return cv2.bitwise_and(f, f, mask=mask)        # warna lain jadi hitam


def buat_filter_hsv(nama):
    def fn(f, p):
        return isolasi_warna(f, RENTANG[nama], p["latar_abu"])
    return fn


def mode_kustom(f, p):
    c, w = p["hue"], p["rentang"]
    lo, hi = c - w, c + w
    if lo < 0:
        r = [((0, 80, 50), (hi, 255, 255)), ((180 + lo, 80, 50), (179, 255, 255))]
    elif hi > 179:
        r = [((lo, 80, 50), (179, 255, 255)), ((0, 80, 50), (hi - 180, 255, 255))]
    else:
        r = [((lo, 80, 50), (hi, 255, 255))]
    return isolasi_warna(f, r, p["latar_abu"])


def mode_sepia(f, p):
    # baris = keluaran (B,G,R), kolom = masukan (B,G,R)
    M = np.array([[0.131, 0.534, 0.272],
                  [0.168, 0.686, 0.349],
                  [0.189, 0.769, 0.393]], dtype=np.float32)
    return np.clip(f.astype(np.float32) @ M.T, 0, 255).astype(np.uint8)


def mode_negatif(f, p):
    return 255 - f


# ---------------------------------------------------------------
# Daftar mode & tombol
# ---------------------------------------------------------------
MODES = [
    ("Asli + info citra", mode_asli),
    ("Grayscale", mode_grayscale),
    ("Kanal Merah", buat_kanal(2)),
    ("Kanal Hijau", buat_kanal(1)),
    ("Kanal Biru", buat_kanal(0)),
    ("Filter Warna Merah", buat_filter_hsv("merah")),
    ("Filter Warna Hijau", buat_filter_hsv("hijau")),
    ("Filter Warna Biru", buat_filter_hsv("biru")),
    ("Filter Warna Kuning", buat_filter_hsv("kuning")),
    ("Filter Warna Kustom (HSV)", mode_kustom),
    ("Sepia", mode_sepia),
    ("Negatif", mode_negatif),
]

PARAMS = {"latar_abu": True, "hue": 60, "rentang": 15}

KUNCI = {
    "c": ("latar sisa = abu-abu / hitam", lambda p: p.update(latar_abu=not p["latar_abu"])),
    "[": ("kustom: hue -5", lambda p: p.update(hue=(p["hue"] - 5) % 180)),
    "]": ("kustom: hue +5", lambda p: p.update(hue=(p["hue"] + 5) % 180)),
    "-": ("kustom: rentang hue -2", lambda p: p.update(rentang=max(2, p["rentang"] - 2))),
    "=": ("kustom: rentang hue +2", lambda p: p.update(rentang=min(60, p["rentang"] + 2))),
}

if __name__ == "__main__":
    util.jalankan(NAMA_TUGAS, MODES, PARAMS, KUNCI,
                  "Baca/tampil citra & filter warna (citra, video, kamera)")