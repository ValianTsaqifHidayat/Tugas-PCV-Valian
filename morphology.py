"""
5-morphology.py
Operasi morfologi pada citra biner (ditulis manual dengan NumPy):
    erosi, dilasi, opening, closing   (+ gradien, top-hat, black-hat)

Alur: frame -> grayscale -> binerisasi (Otsu otomatis atau T manual) -> operasi morfologi.
Structuring element (SE): kotak / silang / bulat, ukuran 3-15.

Sumber input: kamera laptop / video (folder video/) / foto (folder foto/).
Hasil disimpan di hasil/5-morphology/.
"""
import numpy as np
import util_citra as util

NAMA_TUGAS = "5-morphology"
BENTUK = ("kotak", "silang", "bulat")


# ---------------------------------------------------------------
# Binerisasi
# ---------------------------------------------------------------
def otsu(g):
    """Cari T yang memaksimalkan varians antar-kelas (Otsu, manual)."""
    h = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    pdf = h / h.sum()
    w0 = np.cumsum(pdf)                         # probabilitas kelas gelap
    mu = np.cumsum(pdf * np.arange(256))
    sb = (mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0) + 1e-12)
    return int(np.argmax(sb))


def biner(f, p):
    g = util.gray_manual(f)
    T = otsu(g[::2, ::2]) if p["otsu"] else p["T"]
    p["T_pakai"] = T
    b = g > T
    if p["invert"]:
        b = ~b
    return b.astype(np.uint8)                   # 0 / 1


# ---------------------------------------------------------------
# Structuring element
# ---------------------------------------------------------------
def struktur(bentuk, k):
    if bentuk == "kotak":
        return np.ones((k, k), np.uint8)
    if bentuk == "silang":
        se = np.zeros((k, k), np.uint8)
        se[k // 2, :] = 1
        se[:, k // 2] = 1
        return se
    r = k // 2                                  # bulat
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


# ---------------------------------------------------------------
# Operasi dasar
# ---------------------------------------------------------------
def _terapkan(img, se, gabung, nilai_pad):
    """Geser SE ke seluruh citra; gabungkan tetangga dengan np.minimum (erosi) / np.maximum (dilasi)."""
    kh, kw = se.shape
    ph, pw = kh // 2, kw // 2
    H, W = img.shape
    if se.all():                                # SE kotak -> separabel (2 x 1D), jauh lebih cepat
        x = np.pad(img, ((0, 0), (pw, pw)), constant_values=nilai_pad)
        tmp = x[:, 0:W]
        for j in range(1, kw):
            tmp = gabung(tmp, x[:, j:j + W])
        x = np.pad(tmp, ((ph, ph), (0, 0)), constant_values=nilai_pad)
        out = x[0:H]
        for i in range(1, kh):
            out = gabung(out, x[i:i + H])
        return out
    x = np.pad(img, ((ph, ph), (pw, pw)), constant_values=nilai_pad)
    out = None
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                irisan = x[i:i + H, j:j + W]
                out = irisan if out is None else gabung(out, irisan)
    return out


def erosi(img, se):
    """Piksel tetap 1 hanya jika SEMUA tetangga (sesuai SE) bernilai 1."""
    return _terapkan(img, se, np.minimum, 1)


def dilasi(img, se):
    """Piksel jadi 1 jika ADA tetangga (sesuai SE) bernilai 1."""
    return _terapkan(img, se, np.maximum, 0)


def opening(img, se):
    return dilasi(erosi(img, se), se)           # hapus objek/noise putih kecil


def closing(img, se):
    return erosi(dilasi(img, se), se)           # tutup lubang/celah hitam kecil


def gradien(img, se):
    return dilasi(img, se) - erosi(img, se)


def top_hat(img, se):
    return img - opening(img, se)


def black_hat(img, se):
    return closing(img, se) - img


# ---------------------------------------------------------------
# Mode
# ---------------------------------------------------------------
def buat_mode(operasi):
    def fn(f, p):
        b = biner(f, p)
        if operasi is None:
            return b * 255
        return operasi(b, struktur(p["bentuk"], p["k"])) * 255
    return fn


def m_panel(f, p):
    b = biner(f, p)
    se = struktur(p["bentuk"], p["k"])
    return util.panel([b * 255, erosi(b, se) * 255, dilasi(b, se) * 255,
                       opening(b, se) * 255, closing(b, se) * 255],
                      ["Biner", "Erosi", "Dilasi", "Opening", "Closing"],
                      f.shape[:2], kolom=3)


MODES = [
    ("Biner (sebelum morfologi)", buat_mode(None)),
    ("Erosi", buat_mode(erosi)),
    ("Dilasi", buat_mode(dilasi)),
    ("Opening (erosi->dilasi)", buat_mode(opening)),
    ("Closing (dilasi->erosi)", buat_mode(closing)),
    ("Panel perbandingan", m_panel),
    ("Gradien morfologi", buat_mode(gradien)),
    ("Top-hat", buat_mode(top_hat)),
    ("Black-hat", buat_mode(black_hat)),
]

PARAMS = {"otsu": True, "T": 128, "T_pakai": 128, "invert": False, "bentuk": "kotak", "k": 3}


def _ganti_k(p, d):
    p["k"] = int(min(15, max(3, p["k"] + d)))


def _ganti_bentuk(p):
    p["bentuk"] = BENTUK[(BENTUK.index(p["bentuk"]) + 1) % len(BENTUK)]


KUNCI = {
    "[": ("ukuran SE -2", lambda p: _ganti_k(p, -2)),
    "]": ("ukuran SE +2", lambda p: _ganti_k(p, +2)),
    "e": ("ganti bentuk SE (kotak/silang/bulat)", _ganti_bentuk),
    "o": ("threshold Otsu otomatis / manual", lambda p: p.update(otsu=not p["otsu"])),
    "-": ("threshold manual T -5", lambda p: p.update(otsu=False, T=max(0, p["T"] - 5))),
    "=": ("threshold manual T +5", lambda p: p.update(otsu=False, T=min(255, p["T"] + 5))),
    "i": ("invert biner (objek gelap <-> terang)", lambda p: p.update(invert=not p["invert"])),
}

if __name__ == "__main__":
    util.jalankan(NAMA_TUGAS, MODES, PARAMS, KUNCI, "Erosi, dilasi, opening, closing (manual)")