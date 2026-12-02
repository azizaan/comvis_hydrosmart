# pip install torch torchvision torchmetrics scikit-learn pandas opencv-python
import cv2, torch, numpy as np, pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchmetrics.detection import MeanAveragePrecision
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

CLS = {"A": 1, "B": 2, "C": 3}          # 0 = background
INV = {v: k for k, v in CLS.items()}
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 1. SPLIT per foto asli (anti-bocor) ----------
df = pd.read_csv("fitur_ABC.csv", sep=";")
df["key"] = df.grade + "/" + df.asli
foto = df.drop_duplicates("key")[["key", "grade"]]
tr, tmp = train_test_split(foto, test_size=0.3, stratify=foto.grade, random_state=42)
va, te = train_test_split(tmp, test_size=0.5, stratify=tmp.grade, random_state=42)
df["split"] = "train"
df.loc[df.key.isin(va.key), "split"] = "val"
df.loc[df.key.isin(te.key), "split"] = "test"
df.to_csv("split.csv", index=False, sep=";")      # dipakai juga untuk pembanding RF
# val/test hanya foto asli (sudut 0) agar evaluasi bersih
df = df[(df.split == "train") | (df.sudut == 0)]

# ---------- 2. DATASET ----------
class Daun(Dataset):
    def __init__(self, d): self.d = d.reset_index(drop=True)
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        img = cv2.cvtColor(cv2.imread(f"hasil/{r.grade}/01_resize/{r.file}"), cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        box = torch.tensor([[r.x, r.y, r.x + r.w, r.y + r.h]], dtype=torch.float32)
        return img, {"boxes": box, "labels": torch.tensor([CLS[r.grade]])}

col = lambda b: tuple(zip(*b))
dl = lambda s, sh: DataLoader(Daun(df[df.split == s]), batch_size=4, shuffle=sh, collate_fn=col)
dl_tr, dl_va, dl_te = dl("train", True), dl("val", False), dl("test", False)

# ---------- 3. MODEL ----------
model = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1)
na = model.head.classification_head.num_anchors
model.head.classification_head = RetinaNetClassificationHead(256, na, 4)   # bg + A,B,C
model.to(dev)
opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                      lr=0.005, momentum=0.9, weight_decay=1e-4)

# ---------- 4. EVALUASI ----------
@torch.no_grad()
def evaluasi(loader):
    model.eval()
    m = MeanAveragePrecision(iou_thresholds=[0.5], class_metrics=True)
    y_true, y_pred = [], []
    for imgs, tg in loader:
        out = model([i.to(dev) for i in imgs])
        out = [{k: v.cpu() for k, v in o.items()} for o in out]
        m.update(out, list(tg))
        for o, t in zip(out, tg):                       # level gambar: ambil deteksi skor tertinggi
            y_true.append(INV[t["labels"][0].item()])
            y_pred.append(INV[o["labels"][o["scores"].argmax()].item()] if len(o["scores"]) else "none")
    return m.compute(), y_true, y_pred

# ---------- 5. TRAINING ----------
best = 0
for ep in range(30):
    model.train(); tot = 0
    for imgs, tg in dl_tr:
        imgs = [i.to(dev) for i in imgs]
        tg = [{k: v.to(dev) for k, v in t.items()} for t in tg]
        loss = sum(model(imgs, tg).values())            # focal loss + box regression
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    res, _, _ = evaluasi(dl_va)
    print(f"ep{ep+1:02d} loss={tot/len(dl_tr):.3f} val mAP50={res['map_50']:.3f}")
    if res["map_50"] > best:
        best = res["map_50"]; torch.save(model.state_dict(), "retinanet_best.pth")

# ---------- 6. TEST AKHIR ----------
model.load_state_dict(torch.load("retinanet_best.pth"))
res, yt, yp = evaluasi(dl_te)
print("mAP@0.5 :", float(res["map_50"]))
print("AP per kelas (A,B,C):", res["map_per_class"])
print(classification_report(yt, yp, zero_division=0))
print(confusion_matrix(yt, yp, labels=["A", "B", "C"]))