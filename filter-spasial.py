"""
3-filter-spasial.py
Penerapan filter spasial (konvolusi/korelasi ditulis manual dengan NumPy):
  Penghalus : Mean, Gaussian, Median, Max, Min
  Penajam   : Sharpen, Laplacian, Unsharp Masking, High-boost
  Tepi      : Sobel, Prewitt
Plus simulasi noise garam-merica (tombol n) untuk melihat efek filter median.

Sumber input: kamera laptop / video (folder video/) / foto (folder foto/).
Hasil disimpan di hasil/3-filter-spasial/.
"""
import numpy as np
import util_citra as util

NAMA_TUGAS = "3-filter-spasial"
RNG = np.random.default_rng()

LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)


# ---------------------------------------------------------------
# Inti: konvolusi manual
# ---------------------------------------------------------------
def pad_tepi(img, r):
    lebar = ((r, r), (r, r)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, lebar, mode="edge")


def konvolusi(img, kernel):
    """Konvolusi 2D: geser kernel (di-flip) ke seluruh citra, jumlahkan hasil kali."""
    kernel = np.flipud(np.fliplr(kernel)).astype(np.float32)
    k = kernel.shape[0]
    H, W = img.shape[:2]
    p = pad_tepi(img.astype(np.float32), k // 2)
    out = np.zeros(img.shape, np.float32)
    for i in range(k):
        for j in range(k):
            if kernel[i, j] != 0:
                out += kernel[i, j] * p[i:i + H, j:j + W]
    return out


def konv_separabel(img, k1d):
    """Konvolusi dengan kernel separabel (mean/gaussian): 1D horizontal lalu vertikal."""
    k1d = k1d.astype(np.float32)
    r, n = len(k1d) // 2, len(k1d)
    H, W = img.shape[:2]
    ekstra = ((0, 0),) * (img.ndim - 2)
    x = np.pad(img.astype(np.float32), ((0, 0), (r, r)) + ekstra, mode="edge")
    tmp = sum(k1d[j] * x[:, j:j + W] for j in range(n))
    x = np.pad(tmp, ((r, r), (0, 0)) + ekstra, mode="edge")
    return sum(k1d[i] * x[i:i + H] for i in range(n))


def kernel_gauss_1d(k):
    x = np.arange(k) - k // 2
    sigma = max((k - 1) / 4.0, 0.5)
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def clip8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------
# Filter statistik urutan (median / max / min)
# ---------------------------------------------------------------
def jendela(g, k):
    """Daftar k*k irisan citra yang digeser = semua tetangga tiap piksel."""
    H, W = g.shape
    p = pad_tepi(g, k // 2)
    return [p[i:i + H, j:j + W] for i in range(k) for j in range(k)]


def _tukar(a, b):
    return np.minimum(a, b), np.maximum(a, b)


def _median9(v):
    """Jaringan pengurutan 19 langkah untuk median 9 nilai (cepat untuk real-time)."""
    v = list(v)
    for a, b in [(1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8),
                 (0, 3), (5, 8), (4, 7), (3, 6), (1, 4), (2, 5), (4, 7), (4, 2), (6, 4), (4, 2)]:
        v[a], v[b] = _tukar(v[a], v[b])
    return v[4]


def median_2d(g, k):
    w = jendela(g, k)
    if k == 3:
        return _median9(w)
    return np.sort(np.stack(w), axis=0)[len(w) // 2]


def max_2d(g, k):
    out = None
    for w in jendela(g, k):
        out = w if out is None else np.maximum(out, w)
    return out


def min_2d(g, k):
    out = None
    for w in jendela(g, k):
        out = w if out is None else np.minimum(out, w)
    return out


def per_kanal(fn, x, k):
    if x.ndim == 2:
        return fn(x, k)
    return np.dstack([fn(x[..., c], k) for c in range(x.shape[2])])


# ---------------------------------------------------------------
# Masukan (opsional: tambah noise, warna / gray)
# ---------------------------------------------------------------
def tambah_noise(f, jumlah=0.04):
    out = f.copy()
    r = RNG.random(f.shape[:2])
    out[r < jumlah / 2] = 0
    out[r > 1 - jumlah / 2] = 255
    return out


def masukan(f, p, boleh_warna=True):
    x = tambah_noise(f) if p["noise"] else f
    return x if (p["warna"] and boleh_warna) else util.gray_manual(x)


# ---------------------------------------------------------------
# Mode
# ---------------------------------------------------------------
def m_mean(f, p):
    k = p["k"]
    return clip8(konv_separabel(masukan(f, p), np.ones(k) / k))


def m_gaussian(f, p):
    return clip8(konv_separabel(masukan(f, p), kernel_gauss_1d(p["k"])))


def m_median(f, p):
    return per_kanal(median_2d, masukan(f, p), p["k"])


def m_max(f, p):
    return per_kanal(max_2d, masukan(f, p), p["k"])


def m_min(f, p):
    return per_kanal(min_2d, masukan(f, p), p["k"])


def m_sharpen(f, p):
    return clip8(konvolusi(masukan(f, p), SHARPEN))


def m_laplacian(f, p):
    g = masukan(f, p, boleh_warna=False)
    return clip8(np.abs(konvolusi(g, LAPLACIAN)) * 2)


def _gradien(f, p, kx, ky):
    g = masukan(f, p, boleh_warna=False)
    gx, gy = konvolusi(g, kx), konvolusi(g, ky)
    return clip8(np.sqrt(gx ** 2 + gy ** 2))


def m_sobel(f, p):
    return _gradien(f, p, SOBEL_X, SOBEL_Y)


def m_prewitt(f, p):
    return _gradien(f, p, PREWITT_X, PREWITT_Y)


def _unsharp(f, p, A):
    x = masukan(f, p).astype(np.float32)
    blur = konv_separabel(x, kernel_gauss_1d(max(p["k"], 5)))
    return clip8(x + A * (x - blur))            # f + A*(f - blur)


def m_unsharp(f, p):
    return _unsharp(f, p, 1.0)


def m_highboost(f, p):
    return _unsharp(f, p, p["A"])


def m_noise(f, p):
    return tambah_noise(f)


MODES = [
    ("Mean (rata-rata)", m_mean),
    ("Gaussian", m_gaussian),
    ("Median", m_median),
    ("Max", m_max),
    ("Min", m_min),
    ("Sharpen", m_sharpen),
    ("Laplacian", m_laplacian),
    ("Sobel", m_sobel),
    ("Prewitt", m_prewitt),
    ("Unsharp Masking", m_unsharp),
    ("High-boost", m_highboost),
    ("Noise garam-merica", m_noise),
]

PARAMS = {"k": 3, "A": 3.0, "warna": True, "noise": False}
UKURAN = (3, 5, 7, 9)


def _ganti_k(p, arah):
    i = UKURAN.index(p["k"]) + arah
    p["k"] = UKURAN[min(max(i, 0), len(UKURAN) - 1)]


KUNCI = {
    "[": ("ukuran kernel lebih kecil (3,5,7,9)", lambda p: _ganti_k(p, -1)),
    "]": ("ukuran kernel lebih besar", lambda p: _ganti_k(p, +1)),
    "-": ("high-boost A -0.5", lambda p: p.update(A=max(1.0, p["A"] - 0.5))),
    "=": ("high-boost A +0.5", lambda p: p.update(A=min(6.0, p["A"] + 0.5))),
    "c": ("proses warna / grayscale", lambda p: p.update(warna=not p["warna"])),
    "n": ("noise garam-merica on/off (uji median)", lambda p: p.update(noise=not p["noise"])),
}

if __name__ == "__main__":
    util.jalankan(NAMA_TUGAS, MODES, PARAMS, KUNCI, "Filter spasial (konvolusi manual)")