"""
util_citra.py  -  Modul bersama untuk semua tugas (1-Intro ... 5-morphology).

Tugasnya: mengurus SUMBER input & penyimpanan hasil, supaya tiap script tugas
cukup mendefinisikan "mode" pengolahan citra saja.

Sumber input:
    1) Kamera laptop (live)          -> webcam
    2) Video rekaman                 -> file di folder  video/
    3) Foto                          -> semua gambar di folder  foto/
Hasil disimpan di:  hasil/<nama-tugas>/

Tombol (berlaku di semua tugas):
    m / b     mode berikutnya / sebelumnya      (1-9 = langsung ke mode itu)
    s         simpan hasil saat ini (png)
    v         mulai/berhenti rekam hasil ke video (mp4)    [kamera & video]
    spasi     jeda / lanjut                                [kamera & video]
    a / d     foto sebelumnya / berikutnya                 [foto]
    x         ekspor SEMUA foto x SEMUA mode ke hasil/     [foto]
    q / ESC   keluar
Tombol tambahan tiap tugas ditampilkan saat program dimulai.
"""
import argparse
import os
import re
import sys
import time
from datetime import datetime

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOTO_DIR = os.path.join(BASE_DIR, "foto")
VIDEO_DIR = os.path.join(BASE_DIR, "video")
HASIL_DIR = os.path.join(BASE_DIR, "hasil")

EKS_FOTO = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
EKS_VIDEO = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm", ".m4v")

LEBAR_STREAM = 640    # lebar maks. frame kamera/video yang diproses (makin kecil = makin cepat)
LEBAR_FOTO = 1280     # lebar maks. foto yang diproses (ubah via --lebar 0 untuk ukuran asli)
FPS_LIVE = 20         # fps video hasil rekaman kamera
FONT = cv2.FONT_HERSHEY_SIMPLEX


# =====================================================================
# Helper umum
# =====================================================================
def siapkan_folder():
    for d in (FOTO_DIR, VIDEO_DIR, HASIL_DIR):
        os.makedirs(d, exist_ok=True)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def daftar_file(folder, eks):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(eks) and not f.startswith("."))


def baca_gambar(path):
    """imread yang aman untuk path berspasi/unicode (Windows)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def simpan_gambar(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)
    return ok


def perkecil(img, lebar):
    if not lebar:
        return img
    h, w = img.shape[:2]
    if w <= lebar:
        return img
    s = lebar / float(w)
    return cv2.resize(img, (lebar, max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)


def fit_layar(img, maks_w=1400, maks_h=800):
    h, w = img.shape[:2]
    s = min(maks_w / w, maks_h / h, 1.0)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def ke_bgr(img):
    """Pastikan keluaran mode = BGR uint8 (gray -> 3 kanal)."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def gray_manual(bgr):
    """Grayscale manual: 0.299 R + 0.587 G + 0.114 B."""
    b = bgr[..., 0].astype(np.float32)
    g = bgr[..., 1].astype(np.float32)
    r = bgr[..., 2].astype(np.float32)
    return (0.114 * b + 0.587 * g + 0.299 * r).astype(np.uint8)


def teks(img, s, pos, skala=0.5, warna=(255, 255, 255)):
    cv2.putText(img, s, pos, FONT, skala, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, pos, FONT, skala, warna, 1, cv2.LINE_AA)


def panel(gambar, label, ukuran_hw, kolom=2):
    """Gabung beberapa gambar jadi satu grid berukuran ukuran_hw (tinggi, lebar)."""
    h, w = ukuran_hw
    baris = (len(gambar) + kolom - 1) // kolom
    ch, cw = h // baris, w // kolom
    kanvas = np.zeros((h, w, 3), np.uint8)
    for i, (g, l) in enumerate(zip(gambar, label)):
        sel = cv2.resize(ke_bgr(g), (cw, ch), interpolation=cv2.INTER_AREA)
        teks(sel, l, (6, 18), 0.5)
        r, c = divmod(i, kolom)
        kanvas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = sel
    return kanvas


def fmt_params(p):
    out = []
    for k, v in p.items():
        if isinstance(v, bool):
            v = "on" if v else "off"
        elif isinstance(v, float):
            v = f"{v:.2f}"
        out.append(f"{k}={v}")
    return "  ".join(out)


# =====================================================================
# Perekam video hasil
# =====================================================================
class PerekamVideo:
    """Tulis hasil ke mp4. realtime=True (kamera): frame diduplikasi/dibuang
    supaya durasi video = durasi nyata walau pemrosesan lambat."""

    def __init__(self, path, fps, realtime=False):
        self.path, self.fps, self.realtime = path, float(fps), realtime
        self.writer, self.size, self.n, self.t0 = None, None, 0, None

    def tulis(self, img):
        img = ke_bgr(img)
        if self.writer is None:
            h, w = img.shape[:2]
            self.size = (w - w % 2, h - h % 2)
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, self.size)
            if not self.writer.isOpened():
                raise RuntimeError(f"Tidak bisa membuat video: {self.path}")
            self.t0 = time.time()
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size)
        ulang = 1
        if self.realtime:
            target = int((time.time() - self.t0) * self.fps) + 1
            ulang = min(target - self.n, int(self.fps))
            if ulang <= 0:
                return
        for _ in range(ulang):
            self.writer.write(img)
        self.n += ulang

    def tutup(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        return self.path


# =====================================================================
# Sesi: menyimpan daftar mode, parameter, dan mode aktif
# =====================================================================
class Sesi:
    def __init__(self, tugas, modes, params, kunci):
        self.tugas, self.modes, self.p, self.kunci = tugas, modes, params, kunci
        self.idx = 0
        self.folder = os.path.join(HASIL_DIR, tugas)
        os.makedirs(self.folder, exist_ok=True)

    @property
    def nama_mode(self):
        return self.modes[self.idx][0]

    def proses(self, frame, idx=None):
        fn = self.modes[self.idx if idx is None else idx][1]
        return ke_bgr(fn(frame, self.p))

    def jalur(self, nama, ext, idx=None, stempel=False):
        idx = self.idx if idx is None else idx
        dasar = f"{nama}_{slug(self.modes[idx][0])}"
        if stempel:
            dasar += "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self.folder, f"{dasar}.{ext}")


def tangani_kunci(sesi, k):
    """Tombol umum + tombol khusus tugas. Return 'keluar' / 'ubah' / None."""
    if k in (27, ord("q")):
        return "keluar"
    c = chr(k)
    n = len(sesi.modes)
    if c == "m":
        sesi.idx = (sesi.idx + 1) % n
    elif c == "b":
        sesi.idx = (sesi.idx - 1) % n
    elif c in "123456789" and int(c) <= n:
        sesi.idx = int(c) - 1
    elif c in sesi.kunci:
        sesi.kunci[c][1](sesi.p)
    else:
        return None
    return "ubah"


def susun_tampilan(frame, hasil, sesi, info=""):
    if hasil.shape[:2] != frame.shape[:2]:
        hasil = cv2.resize(hasil, (frame.shape[1], frame.shape[0]))
    kiri, kanan = frame.copy(), hasil.copy()
    teks(kiri, "ASLI", (8, 20), 0.6)
    teks(kanan, f"[{sesi.idx + 1}/{len(sesi.modes)}] {sesi.nama_mode}", (8, 20), 0.6, (0, 255, 255))
    if sesi.p:
        teks(kanan, fmt_params(sesi.p), (8, 42), 0.45)
    if info:
        teks(kanan, info, (8, 64), 0.5, (80, 80, 255))
    return fit_layar(np.hstack([kiri, kanan]))


# =====================================================================
# Loop: kamera / video
# =====================================================================
def loop_stream(sesi, cap, nama, live, lebar):
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 0
    if fps_src <= 1 or fps_src > 120:
        fps_src = FPS_LIVE
    rekam, jeda, frame = None, False, None
    fps_tampil, t_prev = 0.0, time.time()
    try:
        while True:
            t0 = time.time()
            baru = False
            if not jeda or frame is None:
                ok, mentah = cap.read()
                if not ok:
                    if live:
                        print("Kamera tidak mengirim gambar.")
                        break
                    if rekam:                      # akhir video -> tutup rekaman
                        print("Tersimpan:", rekam.tutup())
                        rekam = None
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # ulang dari awal
                    ok, mentah = cap.read()
                    if not ok:
                        break
                if live:
                    mentah = cv2.flip(mentah, 1)   # efek cermin
                frame, baru = perkecil(mentah, lebar), True

            hasil = sesi.proses(frame)
            if rekam is not None and baru:
                rekam.tulis(hasil)

            fps_tampil = 0.9 * fps_tampil + 0.1 / max(time.time() - t_prev, 1e-6)
            t_prev = time.time()
            info = f"{fps_tampil:4.1f} fps"
            if rekam is not None:
                info += "   * REC"
            if jeda:
                info += "   || JEDA"
            cv2.imshow(sesi.tugas, susun_tampilan(frame, hasil, sesi, info))

            tunggu = 1
            if not live:
                tunggu = max(1, int(1000.0 / fps_src - (time.time() - t0) * 1000))
            k = cv2.waitKey(tunggu) & 0xFF
            if k == 255:
                continue
            c = chr(k)
            if c == " ":
                jeda = not jeda
            elif c == "s":
                p = sesi.jalur(nama, "png", stempel=True)
                simpan_gambar(p, hasil)
                print("Tersimpan:", p)
            elif c == "v":
                if rekam is None:
                    rekam = PerekamVideo(sesi.jalur(nama, "mp4", stempel=True),
                                         FPS_LIVE if live else fps_src, realtime=live)
                    print("Mulai merekam...")
                else:
                    print("Tersimpan:", rekam.tutup())
                    rekam = None
            elif tangani_kunci(sesi, k) == "keluar":
                break
    finally:
        if rekam is not None:
            print("Tersimpan:", rekam.tutup())
        cap.release()
        cv2.destroyAllWindows()


# =====================================================================
# Loop: foto
# =====================================================================
def loop_foto(sesi, files, lebar):
    i, n = 0, len(files)
    frame, hasil, muat, kotor = None, None, True, True
    try:
        while True:
            if muat:
                img = baca_gambar(os.path.join(FOTO_DIR, files[i]))
                if img is None:
                    print("Gagal membaca:", files[i])
                    files.pop(i)
                    if not files:
                        print("Tidak ada foto yang bisa dibaca.")
                        return
                    i, n = i % len(files), len(files)
                    continue
                frame, muat, kotor = perkecil(img, lebar), False, True
            if kotor:
                hasil, kotor = sesi.proses(frame), False
            info = f"foto {i + 1}/{n}: {files[i]}   (a/d ganti foto, s simpan, x ekspor semua)"
            cv2.imshow(sesi.tugas, susun_tampilan(frame, hasil, sesi, info))

            k = cv2.waitKey(40) & 0xFF
            if k == 255:
                continue
            c = chr(k)
            if c == "d":
                i, muat = (i + 1) % n, True
            elif c == "a":
                i, muat = (i - 1) % n, True
            elif c == "s":
                p = sesi.jalur(os.path.splitext(files[i])[0], "png")
                simpan_gambar(p, hasil)
                print("Tersimpan:", p)
            elif c == "x":
                print("Mengekspor semua foto x semua mode ...")
                ekspor_foto(sesi, files, lebar)
                print("Selesai ->", sesi.folder)
            else:
                st = tangani_kunci(sesi, k)
                if st == "keluar":
                    break
                kotor = st == "ubah"
    finally:
        cv2.destroyAllWindows()


# =====================================================================
# Ekspor massal (tanpa jendela)
# =====================================================================
def ekspor_foto(sesi, files, lebar, daftar_mode=None):
    idxs = list(range(len(sesi.modes))) if daftar_mode is None else daftar_mode
    for f in files:
        img = baca_gambar(os.path.join(FOTO_DIR, f))
        if img is None:
            print("  lewati (gagal baca):", f)
            continue
        img = perkecil(img, lebar)
        nama = os.path.splitext(f)[0]
        for i in idxs:
            simpan_gambar(sesi.jalur(nama, "png", i), sesi.proses(img, i))
        print(f"  {f}: {len(idxs)} hasil")


def ekspor_video(sesi, nama_file, lebar, daftar_mode=None):
    path = os.path.join(VIDEO_DIR, nama_file)
    nama = os.path.splitext(nama_file)[0]
    idxs = list(range(len(sesi.modes))) if daftar_mode is None else daftar_mode
    for i in idxs:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print("  lewati (gagal buka):", nama_file)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS_LIVE
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        rek, n = PerekamVideo(sesi.jalur(nama, "mp4", i), fps), 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            rek.tulis(sesi.proses(perkecil(fr, lebar), i))
            n += 1
            if n % 50 == 0:
                print(f"    {nama_file} [{sesi.modes[i][0]}] {n}/{total or '?'} frame", end="\r")
        rek.tutup()
        cap.release()
        print(f"  {nama_file} [{sesi.modes[i][0]}]: {n} frame -> {os.path.basename(rek.path)}      ")


# =====================================================================
# Menu & titik masuk
# =====================================================================
def tanya(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return "0"


def menu_sumber():
    print("\nPilih sumber input:")
    print("  1) Kamera laptop (live)")
    print("  2) Video rekaman   (folder video/)")
    print("  3) Foto            (folder foto/)")
    print("  0) Keluar")
    while True:
        s = tanya("Pilihan: ")
        if s == "1":
            return "kamera"
        if s == "2":
            return "video"
        if s == "3":
            return "foto"
        if s in ("0", "q"):
            return None


def pilih_file(daftar, judul):
    print("\n" + judul)
    for i, f in enumerate(daftar, 1):
        print(f"  {i}) {f}")
    while True:
        s = tanya("Nomor file (0 = batal): ")
        if s.isdigit():
            n = int(s)
            if n == 0:
                return None
            if 1 <= n <= len(daftar):
                return daftar[n - 1]


def buka_kamera(index):
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)   # lebih cepat & stabil di Windows
    else:
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def cetak_bantuan(sesi, sumber):
    print("\nMode tersedia:")
    for i, (nama, _) in enumerate(sesi.modes, 1):
        print(f"  {i:>2}. {nama}")
    print("\nTombol:")
    print("  m / b = mode berikut / sebelum (atau angka 1-9)    q / ESC = keluar")
    if sumber == "foto":
        print("  a / d = foto sebelum / berikut   s = simpan   x = ekspor semua foto x semua mode")
    else:
        print("  s = simpan gambar   v = rekam video hasil   spasi = jeda")
    for k, (ket, _) in sesi.kunci.items():
        print(f"  {k} = {ket}")
    print(f"\nHasil disimpan di: {sesi.folder}\n")


def baca_args():
    ap = argparse.ArgumentParser(description="Pengolahan citra: kamera live / video / foto")
    ap.add_argument("--sumber", choices=["kamera", "video", "foto", "semua"],
                    help="lewati menu dan langsung pilih sumber")
    ap.add_argument("--kamera", type=int, default=0, help="index kamera (default 0)")
    ap.add_argument("--file", help="nama file video di folder video/")
    ap.add_argument("--batch", action="store_true",
                    help="proses semua foto/video tanpa jendela, simpan ke hasil/")
    ap.add_argument("--mode", type=int, help="nomor mode awal (saat --batch: hanya mode itu)")
    ap.add_argument("--lebar", type=int, help="lebar maks. proses (0 = ukuran asli)")
    return ap.parse_args()


def jalankan(tugas, modes, params=None, kunci=None, judul=""):
    """
    tugas  : nama tugas (nama subfolder di hasil/)
    modes  : [(nama_mode, fungsi(frame_bgr, params) -> citra uint8), ...]
    params : dict parameter yang bisa diubah (tampil di layar)
    kunci  : {"tombol": ("keterangan", fungsi(params))}
    """
    args = baca_args()
    siapkan_folder()
    sesi = Sesi(tugas, modes, params if params is not None else {}, kunci or {})
    if args.mode and 1 <= args.mode <= len(modes):
        sesi.idx = args.mode - 1
    lebar_stream = LEBAR_STREAM if args.lebar is None else args.lebar
    lebar_foto = LEBAR_FOTO if args.lebar is None else args.lebar

    print("=" * 60)
    print(f" {tugas}  -  {judul}")
    print("=" * 60)

    # ---------- batch tanpa jendela ----------
    if args.batch:
        pilih = [args.mode - 1] if args.mode and 1 <= args.mode <= len(modes) else None
        sumber = args.sumber or "semua"
        if sumber in ("foto", "semua"):
            fotos = daftar_file(FOTO_DIR, EKS_FOTO)
            print(f"[BATCH] {len(fotos)} foto")
            ekspor_foto(sesi, fotos, lebar_foto, pilih)
        if sumber in ("video", "semua"):
            videos = [args.file] if args.file else daftar_file(VIDEO_DIR, EKS_VIDEO)
            print(f"[BATCH] {len(videos)} video")
            for v in videos:
                ekspor_video(sesi, v, lebar_stream, pilih)
        print("Selesai ->", sesi.folder)
        return

    # ---------- interaktif ----------
    sumber = args.sumber if args.sumber in ("kamera", "video", "foto") else menu_sumber()
    if sumber is None:
        return

    if sumber == "kamera":
        cap = buka_kamera(args.kamera)
        if not cap.isOpened():
            print(f"Kamera index {args.kamera} tidak bisa dibuka. Tutup aplikasi lain yang "
                  f"memakai kamera, atau coba: --kamera 1")
            return
        cetak_bantuan(sesi, sumber)
        loop_stream(sesi, cap, "kamera", True, lebar_stream)

    elif sumber == "video":
        videos = daftar_file(VIDEO_DIR, EKS_VIDEO)
        if not videos:
            print(f"Folder video/ kosong. Taruh file video ({', '.join(EKS_VIDEO)}) di:\n  {VIDEO_DIR}")
            return
        nama_file = args.file or pilih_file(videos, "Video di folder video/:")
        if nama_file is None:
            return
        cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, nama_file))
        if not cap.isOpened():
            print("Gagal membuka video:", nama_file)
            return
        cetak_bantuan(sesi, sumber)
        loop_stream(sesi, cap, os.path.splitext(nama_file)[0], False, lebar_stream)

    else:  # foto
        fotos = daftar_file(FOTO_DIR, EKS_FOTO)
        if not fotos:
            print(f"Folder foto/ kosong. Taruh gambar ({', '.join(EKS_FOTO)}) di:\n  {FOTO_DIR}")
            return
        cetak_bantuan(sesi, sumber)
        loop_foto(sesi, fotos, lebar_foto)