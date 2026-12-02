import cv2, os, shutil, numpy as np, pandas as pd

CSV, HASIL, OUT = "fitur_BC.csv", "hasil", "dataset_retinanet"
VAL_RATIO, SEED = 0.2, 42


df = pd.read_csv(CSV, sep=";")
rng = np.random.default_rng(SEED)

# 1. BAGI per foto asli (sumber), per grade -> semua putaran satu foto ikut satu sisi
split = {}
for g, d in df.groupby("grade"):
    asli = list(d["sumber"].unique())
    rng.shuffle(asli)
    n_val = max(1, round(len(asli) * VAL_RATIO))
    for i, s in enumerate(asli):
        split[(g, s)] = "val" if i < n_val else "train"
df["split"] = [split[(g, s)] for g, s in zip(df["grade"], df["sumber"])]

# 2. val tidak diaugmentasi: hanya sudut 0
df = df[(df["split"] == "train") | (df["sudut"] == 0)].copy()

# 3. nama file sederhana + tulis anotasi
os.makedirs(f"{OUT}/images", exist_ok=True)
baris = {"train": [], "val": []}
idx = {s: i for i, s in enumerate(sorted(df["sumber"].unique()))}
for _, r in df.iterrows():
    baru = f"{r.grade}_{idx[r.sumber]:03d}_rot{r.sudut}.jpg"
    sumber = f"{HASIL}/{r.grade}/01_resize/{r.file}"
    img = cv2.imread(sumber)
    H, W = img.shape[:2]
    cv2.imwrite(f"{OUT}/images/{baru}", img)
    x1, y1 = int(r.x), int(r.y)
    x2, y2 = min(int(r.x + r.w), W - 1), min(int(r.y + r.h), H - 1)
    baris[r.split].append(f"images/{baru},{x1},{y1},{x2},{y2},{r.grade}")

for s, b in baris.items():
    open(f"{OUT}/{s}.csv", "w").write("\n".join(b) + "\n")

# 4. daftar kelas (id mulai dari 0, tanpa background)
kelas = sorted(df["grade"].unique())
open(f"{OUT}/classes.csv", "w").write("\n".join(f"{k},{i}" for i, k in enumerate(kelas)) + "\n")

print("train:", len(baris["train"]), "| val:", len(baris["val"]))
print(df.groupby(["split", "grade"])["sumber"].nunique().unstack())
