import cv2, glob, os, numpy as np, pandas as pd
from skimage.feature import graycomatrix, graycoprops

DATA = {"C": "raw/grade_c", "B": "raw/grade_b", "A": "raw/grade_a"}
OUT, SIZE = "hasil_raw", 640
N_AUG = 0                       # salinan rotasi acak per foto (0 = tanpa augmentasi)
rng = np.random.default_rng(42)  # seed tetap biar hasil bisa diulang

# folder untuk menyimpan hasil setiap tahap
TAHAP = ["01_resize", "02_kanal_biru", "03_blur", "04_threshold_biru",
        "05_filter_hijau", "06_morfologi", "07_segmentasi", "08_bbox",
        "09_crop_biru", "10_panel"]

def simpan(grade, tahap, nama, citra):
    cv2.imwrite(f"{OUT}/{grade}/{tahap}/{nama}", citra)

def label(citra, teks):
    c = citra.copy()
    cv2.putText(c, teks, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return c

def rotasi_acak(img, sudut):
    # putar sudut bebas, kanvas diperbesar biar daun tidak terpotong,
    # pojok kosong diisi warna median tepi gambar (warna latar)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), sudut, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    tepi = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    bg = tuple(int(v) for v in np.median(tepi, axis=0))
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

rows = []
for GRADE, SRC in DATA.items():
    for t in TAHAP:
        os.makedirs(f"{OUT}/{GRADE}/{t}", exist_ok=True)

    for f in sorted(glob.glob(f"{SRC}/*.jp*g")):
        asli = os.path.basename(f)
        if "_rot" in asli:       # lewati file rotasi manual lama (rot0/rot90/...)
            continue

        base = cv2.imread(f)
        if base.shape[0] > base.shape[1]:                    # potret -> lanskap
            base = cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)  # kalau terbalik: ROTATE_90_COUNTERCLOCKWISE

        stem, ext = os.path.splitext(asli)
        versi = [(asli, 0.0)] + [(f"{stem}_aug{i + 1}{ext}", rng.uniform(0, 360))
                                for i in range(N_AUG)]

        for nama, sudut in versi:
            # RESIZE
            img = base if sudut == 0 else rotasi_acak(base, sudut)
            s = SIZE / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s)
            simpan(GRADE, "01_resize", nama, img)

            # KANAL BIRU (pengganti grayscale)
            biru = img[:, :, 0]
            biru_vis = cv2.merge([biru, np.zeros_like(biru), np.zeros_like(biru)])
            simpan(GRADE, "02_kanal_biru", nama, biru_vis)

            # BLUR
            biru = cv2.GaussianBlur(biru, (5, 5), 0)
            simpan(GRADE, "03_blur", nama, biru)

            # THRESHOLD OTSU (dibalik): gelap di kanal biru = daun
            _, m_biru = cv2.threshold(biru, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            simpan(GRADE, "04_threshold_biru", nama, m_biru)

            # FILTER HIJAU (HSV): buang kulit/latar gelap yang lolos
            hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
            hijau = cv2.inRange(hsv, (30, 60, 40), (50, 255, 255))
            if GRADE == "A":
                mask = cv2.inRange(hsv, (28, 90, 90), (55, 255, 255))
            else:
                mask = cv2.bitwise_and(m_biru, hijau)
            simpan(GRADE, "05_filter_hijau", nama, mask)

            # MORFOLOGI
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
            if GRADE == "A":
                cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                mask = np.zeros_like(mask)
                if cs:
                    cv2.drawContours(mask, [max(cs, key=cv2.contourArea)], -1, 255, -1)  # hanya daun terbesar, lubang terisi
            simpan(GRADE, "06_morfologi", nama, mask)

            # SEGMENTASI
            seg = cv2.bitwise_and(img, img, mask=mask)
            simpan(GRADE, "07_segmentasi", nama, seg)

            # KONTUR + BOUNDING BOX
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = [c for c in cnts if cv2.contourArea(c) > 0.02 * mask.size]
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            vis = img.copy()
            cv2.drawContours(vis, [c], -1, (255, 0, 0), 2)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(vis, GRADE, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            simpan(GRADE, "08_bbox", nama, vis)

            # CROP KANAL BIRU: potong sesuai bbox, dipakai untuk fitur tekstur
            crop = biru[y:y + h, x:x + w]
            simpan(GRADE, "09_crop_biru", nama, crop)

            # Jadi satu semua per gambar
            b3 = cv2.cvtColor(m_biru, cv2.COLOR_GRAY2BGR)
            m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            panel = np.hstack([label(p, t) for p, t in
                    [(img, "resize"), (biru_vis, "kanal biru"), (b3, "threshold"),
                    (m3, "filter+morfologi"), (seg, "segmentasi"), (vis, "bbox")]])
            simpan(GRADE, "10_panel", nama, panel)

            # ---- EKSTRAKSI FITUR (angka) ----
            m = np.zeros_like(mask); cv2.drawContours(m, [c], -1, 255, -1)
            area = cv2.contourArea(c)
            hull = cv2.contourArea(cv2.convexHull(c))
            per = cv2.arcLength(c, True)
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)      # aspect tidak terpengaruh rotasi
            b, g, r, _ = cv2.mean(img, m)
            hh, ss, vv, _ = cv2.mean(hsv, m)
            glcm = graycomatrix(crop, [1], [0, np.pi / 2], 256, symmetric=True, normed=True)
            tex = {p: graycoprops(glcm, p).mean()
                for p in ["contrast", "homogeneity", "energy", "correlation"]}

            rows.append(dict(file=nama, asli=asli, sudut=round(sudut, 1), grade=GRADE,
                x=x, y=y, w=w, h=h,
                area_ratio=area / mask.size, aspect=max(rw, rh) / max(min(rw, rh), 1),
                solidity=area / hull, circularity=4 * np.pi * area / per ** 2,
                R=r, G=g, B=b, H=hh, S=ss, V=vv, **tex))

kolom_urut = [
    "file", "asli", "sudut", "grade", "x", "y", "w", "h",
    "area_ratio", "aspect", "solidity", "circularity",
    "R", "G", "B", "H", "S", "V",
    "contrast", "homogeneity", "energy", "correlation"
]
df_fitur = pd.DataFrame(rows)[kolom_urut]
df_fitur.to_csv("fitur_ABC_raw.csv", index=False, sep=";")

print(f"[OK] Berhasil mengekstrak {len(df_fitur)} gambar ke 'fitur_ABC_raw.csv'")
print(df_fitur.groupby("grade").size())

# import cv2, glob, os, pandas as pd

# BASE_DIR = r"C:\Users\azizaan\Documents\Kuliah\Semester 5\Computer vision\project"
# IMAGE_DIR = os.path.join(BASE_DIR, "dataset_retinanet", "images")

# rows = []

# # Ambil semua file gambar yang ada di folder dataset_retinanet/images
# image_files = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")) + glob.glob(os.path.join(IMAGE_DIR, "*.jpeg")))

# print(f"Ditemukan {len(image_files)} gambar di folder '{IMAGE_DIR}'. Memulai proses...")

# for f in image_files:
#     nama_file = os.path.basename(f)
    
#     # Ambil kelas dari awalan nama file (misal 'B_000_rot0.jpg' -> Grade 'B')
#     grade = nama_file.split('_')[0].upper()
#     if grade not in ['B', 'C']:
#         # Jika ada nama kelas lain (misal 'A'), sesuaikan di sini
#         continue

#     img = cv2.imread(f)
#     if img is None:
#         continue

#     # 1. Segmentasi & Thresholding
#     biru = cv2.GaussianBlur(img[:, :, 0], (5, 5), 0)
#     _, m_biru = cv2.threshold(biru, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

#     hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
#     hijau = cv2.inRange(hsv, (30, 60, 40), (50, 255, 255))
#     mask = cv2.bitwise_and(m_biru, hijau)

#     k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
#     mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
#     mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

#     # 2. Cari Bounding Box
#     cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     cnts = [c for c in cnts if cv2.contourArea(c) > 0.02 * mask.size]
    
#     if not cnts:
#         continue
        
#     c = max(cnts, key=cv2.contourArea)
#     x, y, w, h = cv2.boundingRect(c)
#     x1, y1, x2, y2 = x, y, x + w, y + h  # Format koordinat [x1, y1, x2, y2]

#     # 3. Masukkan ke list anotasi
#     rows.append({
#         "file": nama_file,
#         "x1": x1,
#         "y1": y1,
#         "x2": x2,
#         "y2": y2,
#         "grade": grade
#     })

# # 4. Simpan b_c.csv baru (tanpa header, pisah titik koma ';')
# if rows:
#     df = pd.DataFrame(rows)[["file", "x1", "y1", "x2", "y2", "grade"]]
#     csv_path = os.path.join(BASE_DIR, "b_c.csv")
#     df.to_csv(csv_path, index=False, header=False, sep=";")
#     print(f"[BERHASIL] File 'b_c.csv' diperbarui dengan {len(df)} baris data!")
# else:
#     print("[ERROR] Tidak ada kontur/bounding box yang terdeteksi.")