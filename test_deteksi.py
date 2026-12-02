import cv2, sys, numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else "foto_rapat.jpeg"   # ganti / kasih lewat argumen
GRADE = sys.argv[2] if len(sys.argv) > 2 else "B"                # A pakai filter HSV, B/C pakai Otsu+hijau
SIZE = 640

img = cv2.imread(PATH)
if img is None:
    sys.exit(f"Gambar tidak ditemukan: {PATH}")
s = SIZE / max(img.shape[:2])
img = cv2.resize(img, None, fx=s, fy=s)

# --- pipeline sama persis dengan ekstraksi.py ---
biru_vis = cv2.merge([img[:, :, 0], np.zeros_like(img[:, :, 0]), np.zeros_like(img[:, :, 0])])
biru = cv2.GaussianBlur(img[:, :, 0], (5, 5), 0)
_, m_biru = cv2.threshold(biru, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
hijau = cv2.inRange(hsv, (30, 60, 40), (50, 255, 255))
mask = cv2.inRange(hsv, (28, 90, 90), (55, 255, 255)) if GRADE == "A" else cv2.bitwise_and(m_biru, hijau)

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
if GRADE == "A":
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(mask)
    if cs:
        cv2.drawContours(mask, [max(cs, key=cv2.contourArea)], -1, 255, -1)

seg = cv2.bitwise_and(img, img, mask=mask)

# semua kontur (buat lihat apakah tanaman menyatu)
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = [c for c in cnts if cv2.contourArea(c) > 0.02 * mask.size]
print(f"Jumlah kontur terdeteksi: {len(cnts)}")

vis = img.copy()
for i, c in enumerate(sorted(cnts, key=cv2.contourArea, reverse=True)):
    x, y, w, h = cv2.boundingRect(c)
    warna = (0, 0, 255) if i == 0 else (255, 0, 0)   # merah = yang dipakai pipeline (terbesar)
    cv2.drawContours(vis, [c], -1, (0, 255, 255), 2)
    cv2.rectangle(vis, (x, y), (x + w, y + h), warna, 2)
    print(f"  kontur {i + 1}: bbox=({x},{y},{x + w},{y + h}) area_ratio={cv2.contourArea(c) / mask.size:.3f}")

def lab(c, t):
    c = c.copy() if c.ndim == 3 else cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
    cv2.putText(c, t, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return c

panel = np.hstack([lab(p, t) for p, t in [(img, "resize"), (biru_vis, "kanal biru"),
                   (m_biru, "threshold"), (mask, "filter+morfologi"),
                   (seg, "segmentasi"), (vis, "bbox")]])
cv2.imwrite("test_hasil.jpg", panel)
print("Tersimpan: test_hasil.jpg")
cv2.imshow("test", cv2.resize(panel, None, fx=0.5, fy=0.5)); cv2.waitKey(0)   # hapus 1 baris ini kalau tidak ada GUI