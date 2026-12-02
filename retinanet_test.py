import sys, os, time, cv2, torch
from torchvision.models.detection import retinanet_resnet50_fpn_v2
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

MODEL = "retinanet_best_colab.pth"
INV = {1: "A", 2: "B", 3: "C"}
WARNA = {"A": (0, 200, 0), "B": (0, 200, 255), "C": (0, 0, 255)}   # BGR
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- MODEL (struktur sama dengan training) ----------
model = retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                score_thresh=0.05, min_size=640, max_size=640)
na = model.head.classification_head.num_anchors
model.head.classification_head = RetinaNetClassificationHead(256, na, 4)
model.load_state_dict(torch.load(MODEL, map_location=dev))
model.to(dev).eval()

@torch.inference_mode()
def prediksi(bgr):
    """Kembalikan (grade, skor, (x1,y1,x2,y2)) deteksi skor tertinggi, atau None."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
        o = model([x])[0]
    if len(o["scores"]) == 0:
        return None
    i = o["scores"].argmax()
    return INV[o["labels"][i].item()], o["scores"][i].item(), o["boxes"][i].int().tolist()

def gambar(bgr, hasil, fps=None):
    out = bgr.copy()
    if hasil:
        g, s, (x1, y1, x2, y2) = hasil
        w = WARNA[g]
        cv2.rectangle(out, (x1, y1), (x2, y2), w, 2)
        cv2.putText(out, f"Grade {g} {s:.2f}", (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, w, 2)
    else:
        cv2.putText(out, "tidak terdeteksi", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if fps:
        cv2.putText(out, f"{fps:.1f} FPS", (10, out.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out

def siapkan(bgr, maks=640):
    if bgr.shape[0] > bgr.shape[1]:                       # potret -> lanskap (sama dengan training)
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    s = maks / max(bgr.shape[:2])
    return cv2.resize(bgr, None, fx=s, fy=s)

# ---------- MODE GAMBAR ----------
def mode_gambar(paths):
    os.makedirs("hasil_test", exist_ok=True)
    files = []
    for p in paths:                                       # boleh file atau folder
        files += [os.path.join(p, f) for f in sorted(os.listdir(p))
                if f.lower().endswith((".jpg", ".jpeg", ".png"))] if os.path.isdir(p) else [p]
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print("gagal baca:", f); continue
        img = siapkan(img)
        h = prediksi(img)
        print(f"{os.path.basename(f)} -> {('Grade %s (%.2f)' % (h[0], h[1])) if h else 'tidak terdeteksi'}")
        out = gambar(img, h)
        cv2.imwrite(f"hasil_test/{os.path.basename(f)}", out)
        cv2.imshow("RetinaNet (tombol apa saja = lanjut, q = keluar)", out)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()

# ---------- MODE WEBCAM ----------
def mode_webcam(cam=0):
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)            # CAP_DSHOW untuk Windows
    if not cap.isOpened():
        print("webcam tidak bisa dibuka"); return
    print("q = keluar, s = simpan frame")
    t0, fps = time.time(), None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = siapkan(frame)
        h = prediksi(frame)
        out = gambar(frame, h, fps)
        fps = 1 / max(time.time() - t0, 1e-6); t0 = time.time()
        cv2.imshow("RetinaNet webcam", out)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            os.makedirs("hasil_test", exist_ok=True)
            cv2.imwrite(f"hasil_test/webcam_{int(time.time())}.jpg", out)
    cap.release(); cv2.destroyAllWindows()

# ---------- ENTRY ----------
if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "image":
        mode_gambar(sys.argv[2:])
    elif len(sys.argv) >= 2 and sys.argv[1] == "webcam":
        mode_webcam(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        print("Pemakaian:\n  python retinanet_test.py image foto1.jpg foto2.jpg\n"
            "  python retinanet_test.py image folder_foto\n  python retinanet_test.py webcam [index_kamera]")