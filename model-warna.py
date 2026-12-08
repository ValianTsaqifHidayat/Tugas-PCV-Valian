"""
4-model-warna.py
Konversi model warna (rumus ditulis manual, bukan cv2.cvtColor):
    RGB <-> CMYK,  RGB <-> HSV,  RGB <-> HSI

Mode panel menampilkan tiap kanal; mode "Rekonstruksi" mengonversi ke model
warna lalu kembali ke RGB dan menampilkan galat maksimum (harus ~0).

Sumber input: kamera laptop / video (folder video/) / foto (folder foto/).
Hasil disimpan di hasil/4-model-warna/.
"""
import numpy as np
import util_citra as util

NAMA_TUGAS = "4-model-warna"
EPS = np.float32(1e-8)
DUA_PI = np.float32(2 * np.pi)


# ---------------------------------------------------------------
# RGB <-> CMYK      (rgb: float32 [0,1], bentuk H x W x 3)
# ---------------------------------------------------------------
def rgb_ke_cmyk(rgb):
    k = 1 - rgb.max(axis=2)
    d = 1 - k + EPS
    c = (1 - rgb[..., 0] - k) / d
    m = (1 - rgb[..., 1] - k) / d
    y = (1 - rgb[..., 2] - k) / d
    return np.dstack([c, m, y, k])


def cmyk_ke_rgb(cmyk):
    c, m, y, k = (cmyk[..., i] for i in range(4))
    return np.dstack([(1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k)])


# ---------------------------------------------------------------
# RGB <-> HSV       (H di [0,1) -> x360 = derajat)
# ---------------------------------------------------------------
def rgb_ke_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    d = mx - mn
    ada = d > EPS
    d_aman = np.where(ada, d, 1.0)
    h = np.where(mx == r, ((g - b) / d_aman) % 6,
        np.where(mx == g, (b - r) / d_aman + 2, (r - g) / d_aman + 4))
    h = np.where(ada, h / 6.0, 0.0)
    s = np.where(mx > EPS, d / np.where(mx > EPS, mx, 1.0), 0.0)
    return np.dstack([h, s, mx]).astype(np.float32)


def hsv_ke_rgb(hsv):
    h6 = hsv[..., 0] * 6.0
    s, v = hsv[..., 1], hsv[..., 2]
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.dstack([r, g, b]).astype(np.float32)


# ---------------------------------------------------------------
# RGB <-> HSI       (H di [0,1) -> x360 = derajat)
# ---------------------------------------------------------------
def rgb_ke_hsi(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    i = (r + g + b) / 3.0
    s = 1 - np.minimum(np.minimum(r, g), b) / (i + EPS)
    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + EPS
    theta = np.arccos(np.clip(num / den, -1, 1))
    h = np.where(b <= g, theta, DUA_PI - theta)
    return np.dstack([h / DUA_PI, np.clip(s, 0, 1), i]).astype(np.float32)


def hsi_ke_rgb(hsi):
    h = hsi[..., 0] * DUA_PI
    s, i = hsi[..., 1], hsi[..., 2]
    sektor = np.minimum((h // (DUA_PI / 3)).astype(int), 2)    # 0:RG  1:GB  2:BR
    hh = h - sektor * (DUA_PI / 3)
    x = i * (1 - s)
    y = i * (1 + s * np.cos(hh) / np.cos(np.pi / 3 - hh))
    z = 3 * i - (x + y)
    r = np.choose(sektor, [y, x, z])
    g = np.choose(sektor, [z, y, x])
    b = np.choose(sektor, [x, z, y])
    return np.clip(np.dstack([r, g, b]), 0, 1).astype(np.float32)


# ---------------------------------------------------------------
# Helper tampilan
# ---------------------------------------------------------------
def ke_rgb(bgr):
    return bgr[..., ::-1].astype(np.float32) / 255.0


def ke_bgr(rgb):
    return np.ascontiguousarray((np.clip(rgb, 0, 1)[..., ::-1] * 255).astype(np.uint8))


def tinta_cahaya(kanal, warna):              # RGB: kanal x warna (latar hitam)
    return kanal[..., None] * np.array(warna, np.float32)


def tinta_kertas(nilai, warna):              # CMYK: tinta di atas kertas putih
    return 1 - nilai[..., None] * (1 - np.array(warna, np.float32))


def hue_warna(h):
    return hsv_ke_rgb(np.dstack([h, np.ones_like(h), np.ones_like(h)]))


def abu(x):
    return np.dstack([x, x, x])


# ---------------------------------------------------------------
# Mode
# ---------------------------------------------------------------
def m_rgb(f, p):
    rgb = ke_rgb(f)
    return util.panel([f, ke_bgr(tinta_cahaya(rgb[..., 0], (1, 0, 0))),
                       ke_bgr(tinta_cahaya(rgb[..., 1], (0, 1, 0))),
                       ke_bgr(tinta_cahaya(rgb[..., 2], (0, 0, 1)))],
                      ["RGB asli", "R", "G", "B"], f.shape[:2])


def m_cmyk(f, p):
    c = rgb_ke_cmyk(ke_rgb(f))
    return util.panel([ke_bgr(tinta_kertas(c[..., 0], (0, 1, 1))),
                       ke_bgr(tinta_kertas(c[..., 1], (1, 0, 1))),
                       ke_bgr(tinta_kertas(c[..., 2], (1, 1, 0))),
                       ke_bgr(tinta_kertas(c[..., 3], (0, 0, 0)))],
                      ["C (cyan)", "M (magenta)", "Y (yellow)", "K (black)"], f.shape[:2])


def m_hsv(f, p):
    x = rgb_ke_hsv(ke_rgb(f))
    return util.panel([f, ke_bgr(hue_warna(x[..., 0])), ke_bgr(abu(x[..., 1])), ke_bgr(abu(x[..., 2]))],
                      ["RGB asli", "H (hue)", "S (saturation)", "V (value)"], f.shape[:2])


def m_hsi(f, p):
    x = rgb_ke_hsi(ke_rgb(f))
    return util.panel([f, ke_bgr(hue_warna(x[..., 0])), ke_bgr(abu(x[..., 1])), ke_bgr(abu(x[..., 2]))],
                      ["RGB asli", "H (hue)", "S (saturation)", "I (intensity)"], f.shape[:2])


def _rekonstruksi(f, maju, balik, nama):
    rgb = ke_rgb(f)
    rec = balik(maju(rgb))
    out = ke_bgr(rec)
    util.teks(out, f"RGB->{nama}->RGB  galat maks = {np.abs(rgb - rec).max():.5f}",
              (8, f.shape[0] - 10), 0.5, (0, 255, 0))
    return out


def m_rek_cmyk(f, p):
    return _rekonstruksi(f, rgb_ke_cmyk, cmyk_ke_rgb, "CMYK")


def m_rek_hsv(f, p):
    return _rekonstruksi(f, rgb_ke_hsv, hsv_ke_rgb, "HSV")


def m_rek_hsi(f, p):
    return _rekonstruksi(f, rgb_ke_hsi, hsi_ke_rgb, "HSI")


def m_manip(f, p):
    hsv = rgb_ke_hsv(ke_rgb(f))
    hsv[..., 0] = (hsv[..., 0] + p["geser"] / 360.0) % 1.0
    hsv[..., 1] = np.clip(hsv[..., 1] * p["sat"], 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * p["val"], 0, 1)
    return ke_bgr(hsv_ke_rgb(hsv))


MODES = [
    ("RGB (panel)", m_rgb),
    ("CMYK (panel)", m_cmyk),
    ("HSV (panel)", m_hsv),
    ("HSI (panel)", m_hsi),
    ("Rekonstruksi CMYK -> RGB", m_rek_cmyk),
    ("Rekonstruksi HSV -> RGB", m_rek_hsv),
    ("Rekonstruksi HSI -> RGB", m_rek_hsi),
    ("Manipulasi HSV", m_manip),
]

PARAMS = {"geser": 0, "sat": 1.0, "val": 1.0}

KUNCI = {
    "[": ("manipulasi: hue -10 derajat", lambda p: p.update(geser=(p["geser"] - 10) % 360)),
    "]": ("manipulasi: hue +10 derajat", lambda p: p.update(geser=(p["geser"] + 10) % 360)),
    "-": ("manipulasi: saturasi -0.1", lambda p: p.update(sat=round(max(0.0, p["sat"] - 0.1), 2))),
    "=": ("manipulasi: saturasi +0.1", lambda p: p.update(sat=round(min(3.0, p["sat"] + 0.1), 2))),
    ",": ("manipulasi: value -0.1", lambda p: p.update(val=round(max(0.0, p["val"] - 0.1), 2))),
    ".": ("manipulasi: value +0.1", lambda p: p.update(val=round(min(3.0, p["val"] + 0.1), 2))),
}

if __name__ == "__main__":
    util.jalankan(NAMA_TUGAS, MODES, PARAMS, KUNCI, "Konversi model warna RGB/CMYK/HSV/HSI (manual)")