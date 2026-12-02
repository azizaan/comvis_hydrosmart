import cv2, sys, torch, numpy as np
from torchvision.models.detection import retinanet_resnet50_fpn_v2


MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "retinanet_best_colab.pth"
IMG_PATH   = sys.argv[2] if len(sys.argv) > 2 else "foto_rapat.jpeg"
SKOR_MIN   = 0.4                 # ambang confidence
SEGMENTASI = True                # True kalau modelmu dilatih dari gambar hasil segmentasi (ready_dataset)
GRADE_FILTER = "B"               # filter segmentasi: "A" pakai HSV, selain itu Otsu+hijau
KELAS = ["A", "B", "C"]          # urutan label sesuai training (tanpa background)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- load checkpoint ----
ckpt = torch.load(MODEL_PATH, map_location=dev)
sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
# jumlah kelas dibaca otomatis dari bobot head (9 anchor per lokasi)
n_cls = sd["head.classification_head.cls_logits.weight"].shape[0] // 9
offset = 1 if n_cls == len(KELAS) + 1 else 0     # 4 kelas = ada background di index 0
print(f"num_classes di model: {n_cls} (offset label = {offset})")

model = retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=n_cls)
model.load_state_dict(sd)
model.to(dev).eval()

# ---- baca gambar + (opsional) segmentasi sama persis dengan ekstraksi.py ----
img = cv2.imread(IMG_PATH)
if img is None:
    sys.exit(f"Gambar tidak ditemukan: {IMG_PATH}")
s = 640 / max(img.shape[:2])
img = cv2.resize(img, None, fx=s, fy=s)

if SEGMENTASI:
    biru = cv2.GaussianBlur(img[:, :, 0], (5, 5), 0)
    _, m_biru = cv2.threshold(biru, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    if GRADE_FILTER == "A":
        mask = cv2.inRange(hsv, (28, 90, 90), (55, 255, 255))
    else:
        mask = cv2.bitwise_and(m_biru, cv2.inRange(hsv, (30, 60, 40), (50, 255, 255)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    masukan = cv2.bitwise_and(img, img, mask=mask)
else:
    masukan = img

# ---- inferensi ----
rgb = cv2.cvtColor(masukan, cv2.COLOR_BGR2RGB)
x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(dev)
with torch.no_grad():
    out = model([x])[0]

vis = img.copy()
n = 0
for box, lab, sk in zip(out["boxes"].cpu(), out["labels"].cpu(), out["scores"].cpu()):
    if sk < SKOR_MIN:
        continue
    idx = int(lab) - offset
    nama = KELAS[idx] if 0 <= idx < len(KELAS) else str(int(lab))
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(vis, f"{nama} {sk:.2f}", (x1, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    print(f"grade {nama}  skor={sk:.2f}  bbox=({x1},{y1},{x2},{y2})")
    n += 1
print(f"Total deteksi (skor >= {SKOR_MIN}): {n}")

cv2.imwrite("test_model_hasil.jpg", np.hstack([masukan, vis]))
print("Tersimpan: test_model_hasil.jpg")
cv2.imshow("hasil", np.hstack([masukan, vis])); cv2.waitKey(0)   # hapus baris ini kalau tidak ada GUI