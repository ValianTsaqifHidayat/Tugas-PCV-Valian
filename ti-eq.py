"""
2-ti-eq.py
Transformasi Intensitas (TI) dan Ekualisasi Histogram (EQ).

ATURAN: tidak memakai fungsi bawaan package untuk TI/EQ (tanpa cv2.equalizeHist,
cv2.calcHist, np.histogram, skimage, dst). Histogram dihitung sendiri,
CDF dihitung sendiri (loop), tabel transformasi (LUT) dibuat sendiri dari rumus.
NumPy hanya dipakai untuk operasi array dasar (aritmetika, indexing, log, pangkat).

Sumber input: kamera laptop / video (folder video/) / foto (folder foto/).
Hasil disimpan di hasil/2-ti-eq/.   Citra diproses sebagai grayscale.
"""
import numpy as np
import cv2                    # hanya untuk menggambar garis histogram
import util_citra as util

NAMA_TUGAS = "2-ti-eq"
L = 256
POT = 1.0                       # contrast stretching memakai persentil 1% - 99%
R = np.arange(L, dtype=np.float64)


# ---------------------------------------------------------------
# Histogram & CDF (manual)
# ---------------------------------------------------------------
def histogram(g):
    """h[k] = jumlah piksel dengan intensitas k."""
    h = np.zeros(L, dtype=np.int64)
    for k in range(L):
        h[k] = int((g == k).sum())
    return h


def cdf_dari_hist(h):
    """CDF = akumulasi PDF. PDF p(r_k) = h[k] / (M*N)."""
    total = float(h.sum())
    cdf = np.zeros(L)
    akum = 0.0
    for k in range(L):
        akum += h[k] / total
        cdf[k] = akum
    return cdf


# ---------------------------------------------------------------
# Transformasi intensitas: semua dibuat sebagai tabel LUT s = T(r)
# ---------------------------------------------------------------
def lut_asli(g, p):
    return R.astype(np.uint8)


def lut_negatif(g, p):                       # s = (L-1) - r
    return (L - 1 - R).astype(np.uint8)


def lut_log(g, p):                           # s = c log(1 + r)
    c = (L - 1) / np.log(L)
    return np.clip(c * np.log(1 + R), 0, 255).astype(np.uint8)


def lut_gamma(g, p):                         # s = c r^gamma
    return np.clip(255 * (R / 255) ** p["gamma"], 0, 255).astype(np.uint8)


def lut_stretch(g, p):                       # s = (r - rmin)/(rmax - rmin) * 255
    cdf = cdf_dari_hist(histogram(g[::2, ::2]))
    rmin = next((k for k in range(L) if cdf[k] >= POT / 100), 0)
    rmax = next((k for k in range(L) if cdf[k] >= 1 - POT / 100), L - 1)
    if rmax <= rmin:
        return lut_asli(g, p)
    return np.clip((R - rmin) / (rmax - rmin) * 255, 0, 255).astype(np.uint8)


def lut_threshold(g, p):                     # s = 255 jika r >= T, selain itu 0
    return np.where(R >= p["T"], 255, 0).astype(np.uint8)


def lut_piecewise(g, p, r1=70, s1=30, r2=180, s2=220):
    s = np.where(R < r1, R * (s1 / r1),
        np.where(R <= r2, s1 + (R - r1) * (s2 - s1) / (r2 - r1),
                 s2 + (R - r2) * (255 - s2) / (255 - r2)))
    return np.clip(s, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------
# Tampilan histogram kecil di pojok kanan atas
# ---------------------------------------------------------------
def gambar_hist(bgr, daftar, label):
    H, W = bgr.shape[:2]
    iw, ih, m = L, 90, 8
    if W < iw + 2 * m or H < ih + 2 * m + 16:
        return
    kanvas = np.zeros((ih, iw, 3), np.uint8)
    mx = max(float(h.max()) for h, _ in daftar) or 1.0
    for h, warna in daftar:
        for x in range(L):
            t = int(h[x] / mx * (ih - 2))
            if t > 0:
                cv2.line(kanvas, (x, ih - 1), (x, ih - 1 - t), warna, 1)
    x0, y0 = W - iw - m, m
    bagian = (bgr[y0:y0 + ih, x0:x0 + iw] * 0.35).astype(np.uint8)
    isi = kanvas.any(axis=2)
    bagian[isi] = kanvas[isi]
    bgr[y0:y0 + ih, x0:x0 + iw] = bagian
    util.teks(bgr, label, (x0, y0 + ih + 14), 0.4)


def selesai(out_gray, p, hist_asli=None, hist_out=None, label="histogram hasil"):
    bgr = util.ke_bgr(out_gray)
    if p["hist"]:
        if hist_out is None:
            hist_out = histogram(out_gray[::2, ::2])
        daftar = [(hist_out, (0, 255, 0))]
        if hist_asli is not None:
            daftar.insert(0, (hist_asli, (170, 170, 170)))
        gambar_hist(bgr, daftar, label)
    return bgr


def mode_lut(buat_lut):
    def fn(f, p):
        g = util.gray_manual(f)
        lut = buat_lut(g, p)
        return selesai(lut[g], p)             # lut[g] = terapkan s = T(r) ke tiap piksel
    return fn


# ---------------------------------------------------------------
# Ekualisasi histogram:  s_k = (L-1) * sum_{j<=k} p(r_j)
# ---------------------------------------------------------------
def mode_ekualisasi(f, p):
    g = util.gray_manual(f)
    h = histogram(g)
    cdf = cdf_dari_hist(h)
    s = np.floor((L - 1) * cdf + 0.5).astype(np.uint8)     # pembulatan manual
    out = s[g]
    h_out = np.zeros(L, dtype=np.int64)                     # histogram hasil (dari pemetaan)
    for k in range(L):
        h_out[s[k]] += h[k]
    return selesai(out, p, h, h_out, "abu=asli  hijau=hasil")


MODES = [
    ("Grayscale (asli)", mode_lut(lut_asli)),
    ("Negatif", mode_lut(lut_negatif)),
    ("Log", mode_lut(lut_log)),
    ("Gamma", mode_lut(lut_gamma)),
    ("Contrast Stretching", mode_lut(lut_stretch)),
    ("Threshold", mode_lut(lut_threshold)),
    ("Piecewise Linear", mode_lut(lut_piecewise)),
    ("Ekualisasi Histogram", mode_ekualisasi),
]

PARAMS = {"gamma": 0.5, "T": 128, "hist": True}

KUNCI = {
    "[": ("gamma -0.1", lambda p: p.update(gamma=round(max(0.1, p["gamma"] - 0.1), 2))),
    "]": ("gamma +0.1", lambda p: p.update(gamma=round(min(5.0, p["gamma"] + 0.1), 2))),
    "-": ("threshold T -5", lambda p: p.update(T=max(0, p["T"] - 5))),
    "=": ("threshold T +5", lambda p: p.update(T=min(255, p["T"] + 5))),
    "h": ("tampil/sembunyi histogram", lambda p: p.update(hist=not p["hist"])),
}

if __name__ == "__main__":
    util.jalankan(NAMA_TUGAS, MODES, PARAMS, KUNCI,
                  "Transformasi intensitas & ekualisasi histogram (manual)")