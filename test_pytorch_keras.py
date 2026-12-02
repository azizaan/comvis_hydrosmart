import os
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.transforms import functional as F

IMAGE_DIR = r"C:\Users\azizaan\Documents\Kuliah\Semester 5\Computer vision\project\dataset_retinanet\images"
CSV_FILE = r"C:\Users\azizaan\Documents\Kuliah\Semester 5\Computer vision\project\b_c.csv"

class CustomCSVDataset(Dataset):
    def __init__(self, csv_file, image_dir, label_map):
        self.df = pd.read_csv(csv_file, sep=';', header=None)
        self.image_paths = self.df[0].unique()
        self.image_dir = image_dir
        self.label_map = label_map

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        full_img_path = os.path.join(self.image_dir, img_name)

        img = Image.open(full_img_path).convert("RGB")
        img_tensor = F.to_tensor(img)

        records = self.df[self.df[0] == img_name]
        
        # Ambil koordinat bounding box [x1, y1, x2, y2] pada indeks 1, 2, 3, 4
        boxes = records[[1, 2, 3, 4]].values
        boxes = torch.as_tensor(boxes, dtype=torch.float32)

        # Ambil nama kelas grade pada indeks 5
        labels = [self.label_map[label] for label in records[5]]
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels
        }
        return img_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))

if __name__ == '__main__':
    LABEL_MAP = {'B': 1, 'C': 2}
    BATCH_SIZE = 2
    NUM_EPOCHS = 10

    dataset = CustomCSVDataset(CSV_FILE, image_dir=IMAGE_DIR, label_map=LABEL_MAP)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(
        weights=torchvision.models.detection.RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    )

    num_classes = len(LABEL_MAP) + 1
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256,
        num_anchors=num_anchors,
        num_classes=num_classes
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Menggunakan device: {device}")
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    model.train()
    print("Memulai training RetinaNet pada GPU RTX 2050...")
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0
        for images, targets in dataloader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()

        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Loss: {epoch_loss / len(dataloader):.4f}")

    torch.save(model.state_dict(), 'retinanet_custom.pth')
    print("Training Selesai! Bobot tersimpan di retinanet_custom.pth")