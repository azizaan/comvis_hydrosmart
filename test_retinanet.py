import os
import cv2
import torch
import torchvision
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

# ---------------------------------------------------------
# 1. PENGATURAN PATH & KONFIGURASI
# ---------------------------------------------------------
MODEL_PATH = "retinanet_custom.pth"

# Ganti dengan path gambar yang ingin kamu uji
TEST_IMAGE_PATH = r"C:\Users\azizaan\Documents\Kuliah\Semester 5\Computer vision\project\dataset_retinanet\images\B_000_rot0.jpg"
OUTPUT_PATH = "hasil_deteksi.jpg"

# Batas minimal confidence score (50%)
CONFIDENCE_THRESHOLD = 0.5

# Mapping ID label kembali ke teks Grade (harus sesuai dengan training)
ID_TO_LABEL = {
    1: 'B',
    2: 'C'
}

# ---------------------------------------------------------
# 2. LOAD MODEL & WEIGTHS TERLATIH
# ---------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Menggunakan device: {device}")

# Inisialisasi arsitektur RetinaNet
model = torchvision.models.detection.retinanet_resnet50_fpn_v2(weights=None)

# Sesuaikan head klasifikasi (+1 untuk background)
num_classes = len(ID_TO_LABEL) + 1
num_anchors = model.head.classification_head.num_anchors
model.head.classification_head = RetinaNetClassificationHead(
    in_channels=256,
    num_anchors=num_anchors,
    num_classes=num_classes
)

# Load file bobot hasil training
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"File bobot '{MODEL_PATH}' tidak ditemukan. Selesaikan training terlebih dahulu!")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()  # Ubah model ke mode evaluasi

# ---------------------------------------------------------
# 3. INFERENCE & VISUALISASI
# ---------------------------------------------------------
if not os.path.exists(TEST_IMAGE_PATH):
    print(f"[ERROR] Gambar uji '{TEST_IMAGE_PATH}' tidak ditemukan!")
else:
    # 1. Load image untuk PyTorch (RGB Tensor)
    img_pil = Image.open(TEST_IMAGE_PATH).convert("RGB")
    img_tensor = F.to_tensor(img_pil).unsqueeze(0).to(device)  # Batch shape: [1, 3, H, W]

    # 2. Load image untuk OpenCV visualisasi (BGR)
    img_cv2 = cv2.imread(TEST_IMAGE_PATH)

    # 3. Jalankan prediksi tanpa menghitung gradient (lebih cepat & hemat memory)
    with torch.no_grad():
        predictions = model(img_tensor)[0]

    boxes = predictions['boxes'].cpu().numpy()
    labels = predictions['labels'].cpu().numpy()
    scores = predictions['scores'].cpu().numpy()

    deteksi_terhitung = 0
    for box, label_id, score in zip(boxes, labels, scores):
        if score >= CONFIDENCE_THRESHOLD:
            deteksi_terhitung += 1
            x1, y1, x2, y2 = map(int, box)
            label_name = ID_TO_LABEL.get(label_id, 'Unknown')
            
            # Warna Bounding Box: Hijau untuk Grade B, Merah untuk Grade C
            color = (0, 255, 0) if label_name == 'B' else (0, 0, 255)
            
            # Gambar rectangle dan teks informasi pada citra
            cv2.rectangle(img_cv2, (x1, y1), (x2, y2), color, 2)
            text = f"Grade {label_name}: {score * 100:.1f}%"
            cv2.putText(img_cv2, text, (x1, max(y1 - 10, 20)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    print(f"[SUKSES] Terdeteksi {deteksi_terhitung} objek dengan skor >= {CONFIDENCE_THRESHOLD*100}%")
    
    # 4. Simpan hasil gambar
    cv2.imwrite(OUTPUT_PATH, img_cv2)
    print(f"[INFO] Hasil deteksi disimpan di: {os.path.abspath(OUTPUT_PATH)}")