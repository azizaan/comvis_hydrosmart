# import cv2, glob, os, shutil, numpy as np, pandas as pd
# from skimage.feature import graycomatrix, graycoprops

# DATA = {"C": "raw/grade_c", "B": "raw/grade_b", "A": "raw/grade_a"}
# OUT, SIZE = "hasil_ekstraksi_for_retina", 640
# READY = "ready_dataset"          # gambar + anotasi bbox siap untuk RetinaNet
# N_AUG = 4                       # salinan rotasi acak per foto (0 = tanpa augmentasi)
# rng = np.random.default_rng(42)  # seed tetap biar hasil bisa diulang

# TAHAP = ["01_resize", "02_kanal_biru", "03_blur", "04_threshold_biru",
#         "05_filter_hijau", "06_morfologi", "07_segmentasi", "08_bbox",
#         "09_crop_biru", "10_panel"]

# def simpan(grade, tahap, nama, citra):
#     cv2.imwrite(f"{OUT}/{grade}/{tahap}/{nama}", citra)

# def label(citra, teks):
#     c = citra.copy()
#     cv2.putText(c, teks, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
#     return c

# def rotasi_acak(img, sudut):
#     h, w = img.shape[:2]
#     M = cv2.getRotationMatrix2D((w / 2, h / 2), sudut, 1.0)
#     cos, sin = abs(M[0, 0]), abs(M[0, 1])
#     nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
#     M[0, 2] += nw / 2 - w / 2
#     M[1, 2] += nh / 2 - h / 2
#     tepi = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
#     bg = tuple(int(v) for v in np.median(tepi, axis=0))
#     return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR,
#                           borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

# # bersihkan hasil lama supaya tidak tercampur dengan dataset baru
# shutil.rmtree(OUT, ignore_errors=True)
# shutil.rmtree(READY, ignore_errors=True)
# os.makedirs(f"{READY}/images", exist_ok=True)

# rows, ann = [], []
# for GRADE, SRC in DATA.items():
#     for t in TAHAP:
#         os.makedirs(f"{OUT}/{GRADE}/{t}", exist_ok=True)

#     for f in sorted(glob.glob(f"{SRC}/*.jp*g") + glob.glob(f"{SRC}/*.png")):
#         asli = os.path.basename(f)
#         if "_rot" in asli:
#             continue

#         base = cv2.imread(f)
#         if base is None:
#             print("[SKIP] gagal dibaca:", f)
#             continue
#         if base.shape[0] > base.shape[1]:
#             base = cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)

#         stem, ext = os.path.splitext(asli)
#         versi = [(asli, 0.0)] + [(f"{stem}_aug{i + 1}{ext}", rng.uniform(0, 360))
#                                  for i in range(N_AUG)]

#         for nama, sudut in versi:
#             img = base if sudut == 0 else rotasi_acak(base, sudut)
#             s = SIZE / max(img.shape[:2])
#             img = cv2.resize(img, None, fx=s, fy=s)
#             simpan(GRADE, "01_resize", nama, img)

#             biru = img[:, :, 0]
#             biru_vis = cv2.merge([biru, np.zeros_like(biru), np.zeros_like(biru)])
#             simpan(GRADE, "02_kanal_biru", nama, biru_vis)

#             biru = cv2.GaussianBlur(biru, (5, 5), 0)
#             simpan(GRADE, "03_blur", nama, biru)

#             _, m_biru = cv2.threshold(biru, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
#             simpan(GRADE, "04_threshold_biru", nama, m_biru)

#             hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
#             hijau = cv2.inRange(hsv, (30, 60, 40), (50, 255, 255))
#             if GRADE == "A":
#                 mask = cv2.inRange(hsv, (28, 90, 90), (55, 255, 255))
#             else:
#                 mask = cv2.bitwise_and(m_biru, hijau)
#             simpan(GRADE, "05_filter_hijau", nama, mask)

#             k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
#             mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
#             mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
#             if GRADE == "A":
#                 cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#                 mask = np.zeros_like(mask)
#                 if cs:
#                     cv2.drawContours(mask, [max(cs, key=cv2.contourArea)], -1, 255, -1)
#             simpan(GRADE, "06_morfologi", nama, mask)

#             seg = cv2.bitwise_and(img, img, mask=mask)
#             simpan(GRADE, "07_segmentasi", nama, seg)

#             cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             cnts = [c for c in cnts if cv2.contourArea(c) > 0.02 * mask.size]
#             if not cnts:
#                 print(f"[TANPA KONTUR] {GRADE}/{nama}")
#                 continue
#             c = max(cnts, key=cv2.contourArea)
#             x, y, w, h = cv2.boundingRect(c)
#             vis = img.copy()
#             cv2.drawContours(vis, [c], -1, (255, 0, 0), 2)
#             cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
#             cv2.putText(vis, GRADE, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
#             simpan(GRADE, "08_bbox", nama, vis)

#             crop = biru[y:y + h, x:x + w]
#             simpan(GRADE, "09_crop_biru", nama, crop)

#             b3 = cv2.cvtColor(m_biru, cv2.COLOR_GRAY2BGR)
#             m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
#             panel = np.hstack([label(p, t) for p, t in
#                     [(img, "resize"), (biru_vis, "kanal biru"), (b3, "threshold"),
#                     (m3, "filter+morfologi"), (seg, "segmentasi"), (vis, "bbox")]])
#             simpan(GRADE, "10_panel", nama, panel)

#             # ---- READY DATASET (untuk RetinaNet): gambar 640 asli + bbox ----
#             nama_ready = f"{GRADE}_{nama}"      # awalan grade supaya nama unik
#             cv2.imwrite(f"{READY}/images/{nama_ready}", img)
#             ann.append((nama_ready, x, y, x + w, y + h, GRADE))

#             # ---- EKSTRAKSI FITUR (angka) ----
#             m = np.zeros_like(mask); cv2.drawContours(m, [c], -1, 255, -1)
#             area = cv2.contourArea(c)
#             hull = cv2.contourArea(cv2.convexHull(c))
#             per = cv2.arcLength(c, True)
#             (_, _), (rw, rh), _ = cv2.minAreaRect(c)
#             b, g, r, _ = cv2.mean(img, m)
#             hh, ss, vv, _ = cv2.mean(hsv, m)
#             glcm = graycomatrix(crop, [1], [0, np.pi / 2], 256, symmetric=True, normed=True)
#             tex = {p: graycoprops(glcm, p).mean()
#                 for p in ["contrast", "homogeneity", "energy", "correlation"]}

#             rows.append(dict(file=nama, asli=asli, sudut=round(sudut, 1), grade=GRADE,
#                 x=x, y=y, w=w, h=h,
#                 area_ratio=area / mask.size, aspect=max(rw, rh) / max(min(rw, rh), 1),
#                 solidity=area / hull, circularity=4 * np.pi * area / per ** 2,
#                 R=r, G=g, B=b, H=hh, S=ss, V=vv, **tex))

# kolom_urut = [
#     "file", "asli", "sudut", "grade", "x", "y", "w", "h",
#     "area_ratio", "aspect", "solidity", "circularity",
#     "R", "G", "B", "H", "S", "V",
#     "contrast", "homogeneity", "energy", "correlation"
# ]
# df_fitur = pd.DataFrame(rows)[kolom_urut]
# df_fitur.to_csv("fitur_ABC.csv", index=False, sep=";")

# # anotasi RetinaNet: file;x1;y1;x2;y2;grade (tanpa header)
# pd.DataFrame(ann).to_csv(f"{READY}/annotations.csv", index=False, header=False, sep=";")

# print(f"[OK] {len(df_fitur)} gambar diekstrak -> 'fitur_ABC.csv'")
# print(f"[OK] {len(ann)} gambar + bbox -> '{READY}/' (images/ + annotations.csv)")
# print(df_fitur.groupby("grade").size())


import cv2, glob, os, shutil, numpy as np, pandas as pd
from skimage.feature import graycomatrix, graycoprops

DATA = {"C": "raw/grade_c", "B": "raw/grade_b", "A": "raw/grade_a"}
OUT, SIZE = "hasil", 640
READY = "ready_dataset"          # gambar hasil pengolahan + anotasi bbox untuk RetinaNet
READY_TAHAP = "segmentasi"       # pilihan: "resize" | "biru" | "segmentasi"
N_AUG = 4                       # salinan rotasi acak per foto (0 = tanpa augmentasi)
rng = np.random.default_rng(42)  # seed tetap biar hasil bisa diulang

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

# bersihkan hasil lama supaya tidak tercampur dengan dataset baru
shutil.rmtree(OUT, ignore_errors=True)
shutil.rmtree(READY, ignore_errors=True)
os.makedirs(f"{READY}/images", exist_ok=True)

rows, ann = [], []
for GRADE, SRC in DATA.items():
    for t in TAHAP:
        os.makedirs(f"{OUT}/{GRADE}/{t}", exist_ok=True)

    for f in sorted(glob.glob(f"{SRC}/*.jp*g") + glob.glob(f"{SRC}/*.png")):
        asli = os.path.basename(f)
        if "_rot" in asli:
            continue

        base = cv2.imread(f)
        if base is None:
            print("[SKIP] gagal dibaca:", f)
            continue
        if base.shape[0] > base.shape[1]:
            base = cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)

        stem, ext = os.path.splitext(asli)
        versi = [(asli, 0.0)] + [(f"{stem}_aug{i + 1}{ext}", rng.uniform(0, 360))
                                 for i in range(N_AUG)]

        for nama, sudut in versi:
            img = base if sudut == 0 else rotasi_acak(base, sudut)
            s = SIZE / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s)
            simpan(GRADE, "01_resize", nama, img)

            biru = img[:, :, 0]
            biru_vis = cv2.merge([biru, np.zeros_like(biru), np.zeros_like(biru)])
            simpan(GRADE, "02_kanal_biru", nama, biru_vis)

            biru = cv2.GaussianBlur(biru, (5, 5), 0)
            simpan(GRADE, "03_blur", nama, biru)

            _, m_biru = cv2.threshold(biru, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            simpan(GRADE, "04_threshold_biru", nama, m_biru)

            hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
            hijau = cv2.inRange(hsv, (30, 60, 40), (50, 255, 255))
            if GRADE == "A":
                mask = cv2.inRange(hsv, (28, 90, 90), (55, 255, 255))
            else:
                mask = cv2.bitwise_and(m_biru, hijau)
            simpan(GRADE, "05_filter_hijau", nama, mask)

            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
            if GRADE == "A":
                cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                mask = np.zeros_like(mask)
                if cs:
                    cv2.drawContours(mask, [max(cs, key=cv2.contourArea)], -1, 255, -1)
            simpan(GRADE, "06_morfologi", nama, mask)

            seg = cv2.bitwise_and(img, img, mask=mask)
            simpan(GRADE, "07_segmentasi", nama, seg)

            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = [c for c in cnts if cv2.contourArea(c) > 0.02 * mask.size]
            if not cnts:
                print(f"[TANPA KONTUR] {GRADE}/{nama}")
                continue
            c = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            vis = img.copy()
            cv2.drawContours(vis, [c], -1, (255, 0, 0), 2)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(vis, GRADE, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            simpan(GRADE, "08_bbox", nama, vis)

            crop = biru[y:y + h, x:x + w]
            simpan(GRADE, "09_crop_biru", nama, crop)

            b3 = cv2.cvtColor(m_biru, cv2.COLOR_GRAY2BGR)
            m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            panel = np.hstack([label(p, t) for p, t in
                    [(img, "resize"), (biru_vis, "kanal biru"), (b3, "threshold"),
                    (m3, "filter+morfologi"), (seg, "segmentasi"), (vis, "bbox")]])
            simpan(GRADE, "10_panel", nama, panel)

            # ---- READY DATASET (untuk RetinaNet): hasil pengolahan citra + bbox ----
            nama_ready = f"{GRADE}_{nama}"      # awalan grade supaya nama unik
            cv2.imwrite(f"{READY}/images/{nama_ready}",
                        {"resize": img, "biru": biru_vis, "segmentasi": seg}[READY_TAHAP])
            ann.append((nama_ready, x, y, x + w, y + h, GRADE))

            # ---- EKSTRAKSI FITUR (angka) ----
            m = np.zeros_like(mask); cv2.drawContours(m, [c], -1, 255, -1)
            area = cv2.contourArea(c)
            hull = cv2.contourArea(cv2.convexHull(c))
            per = cv2.arcLength(c, True)
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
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
df_fitur.to_csv("fitur_ABC.csv", index=False, sep=";")

# anotasi RetinaNet: file;x1;y1;x2;y2;grade (tanpa header)
pd.DataFrame(ann).to_csv(f"{READY}/annotations.csv", index=False, header=False, sep=";")

print(f"[OK] {len(df_fitur)} gambar diekstrak -> 'fitur_ABC.csv'")
print(f"[OK] {len(ann)} gambar + bbox -> '{READY}/' (images/ + annotations.csv)")
print(df_fitur.groupby("grade").size())