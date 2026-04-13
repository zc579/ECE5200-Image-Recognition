import argparse
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet34


PAIR_TO_LABEL = {
    (0, 2): 0,
    (0, 3): 1,
    (0, 5): 2,
    (0, 7): 3,
    (0, 9): 4,
    (2, 3): 5,
    (2, 5): 6,
    (2, 7): 7,
    (2, 9): 8,
    (3, 5): 9,
    (3, 7): 10,
    (3, 9): 11,
    (5, 7): 12,
    (5, 9): 13,
    (7, 9): 14,
}


@dataclass
class DatasetInfo:
    train_key: str
    label_key: str
    test_key: str
    image_shape: Tuple[int, int, int]
    train_count: int
    test_count: int
    image_dtype: str
    label_dtype: str
    label_format: str


class DigitDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: Optional[np.ndarray], mean: float, std: float):
        self.images = images.astype(np.float32, copy=False)
        self.labels = None if labels is None else labels.astype(np.int64, copy=False)
        self.mean = float(mean)
        self.std = float(std) if std > 1e-6 else 1.0

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.images[idx])
        x = (x - self.mean) / self.std
        if self.labels is None:
            return x
        return x, torch.tensor(self.labels[idx], dtype=torch.long)


class ResNet34Digits(nn.Module):
    def __init__(self, num_classes: int = 15, dropout: float = 0.25):
        super().__init__()
        backbone = resnet34(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.dropout(x)
        return self.head(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_image_shape(array: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    if array.ndim == 2:
        pixels = array.shape[1]
        side = int(round(math.sqrt(pixels)))
        if side * side != pixels:
            raise ValueError(f"Cannot reshape flat images with {pixels} pixels into square images.")
        reshaped = array.reshape(array.shape[0], 1, side, side)
        return reshaped, (1, side, side)
    if array.ndim == 3:
        reshaped = array[:, None, :, :]
        return reshaped, (1, array.shape[1], array.shape[2])
    if array.ndim == 4:
        if array.shape[1] in (1, 3):
            return array, (array.shape[1], array.shape[2], array.shape[3])
        if array.shape[-1] in (1, 3):
            reshaped = np.transpose(array, (0, 3, 1, 2))
            return reshaped, (reshaped.shape[1], reshaped.shape[2], reshaped.shape[3])
    raise ValueError(f"Unsupported image array shape: {array.shape}")


def coerce_labels_to_class_ids(labels: np.ndarray) -> Tuple[np.ndarray, str]:
    labels = np.asarray(labels)
    if labels.ndim == 1:
        rounded = np.rint(labels).astype(np.int64)
        unique = np.unique(rounded)
        if np.array_equal(rounded, labels.astype(np.int64)) and unique.min() >= 0 and unique.max() <= 14:
            return rounded, "integer class ids 0-14"
        raise ValueError("1D labels were found, but they are not valid integer class IDs in [0, 14].")
    if labels.ndim == 2 and labels.shape[1] == 15:
        return labels.argmax(axis=1).astype(np.int64), "one-hot 15-class labels"
    if labels.ndim == 2 and labels.shape[1] == 2:
        out = []
        for pair in labels:
            a, b = sorted(int(v) for v in pair)
            key = (a, b)
            if key not in PAIR_TO_LABEL:
                raise ValueError(f"Invalid digit pair label encountered: {pair}")
            out.append(PAIR_TO_LABEL[key])
        return np.asarray(out, dtype=np.int64), "digit-pair labels converted to class ids"
    raise ValueError(f"Unsupported label shape: {labels.shape}")


def choose_keys(npz: np.lib.npyio.NpzFile) -> Tuple[str, str, str]:
    arrays = {k: npz[k] for k in npz.files}
    label_candidates = []
    image_candidates = []
    for k, arr in arrays.items():
        if not isinstance(arr, np.ndarray):
            continue
        if arr.ndim == 1:
            label_candidates.append(k)
        elif arr.ndim >= 2:
            image_candidates.append(k)

    def score_label(k: str) -> Tuple[int, int]:
        arr = arrays[k]
        name = k.lower()
        score = 0
        if "label" in name or name.startswith("y"):
            score += 5
        if arr.ndim == 1:
            score += 3
        return (score, -arr.shape[0])

    def score_image(k: str) -> Tuple[int, int]:
        arr = arrays[k]
        name = k.lower()
        score = 0
        if "train" in name or name.startswith("x_train"):
            score += 4
        if "test" in name or name.startswith("x_test"):
            score += 4
        if arr.ndim >= 2:
            score += 2
        return (score, arr.shape[0])

    if not label_candidates:
        raise ValueError("Could not infer any label array from the npz file.")
    label_key = sorted(label_candidates, key=score_label, reverse=True)[0]
    label_n = arrays[label_key].shape[0]
    matching_train = [k for k in image_candidates if arrays[k].shape[0] == label_n]
    if not matching_train:
        raise ValueError("Could not find an image array whose first dimension matches the label count.")
    train_key = sorted(matching_train, key=score_image, reverse=True)[0]
    remaining = [k for k in image_candidates if k != train_key]
    if not remaining:
        raise ValueError("Could not infer a test image array from the npz file.")
    test_key = sorted(remaining, key=score_image, reverse=True)[0]
    return train_key, label_key, test_key


def inspect_dataset(npz_path: str) -> Tuple[DatasetInfo, np.ndarray, np.ndarray, np.ndarray]:
    npz = np.load(npz_path, allow_pickle=True)
    print(f"Loaded archive: {npz_path}")
    print("Arrays found:")
    for key in npz.files:
        arr = npz[key]
        print(f"  - {key}: shape={arr.shape}, dtype={arr.dtype}")
    train_key, label_key, test_key = choose_keys(npz)
    train_images, image_shape = infer_image_shape(npz[train_key])
    test_images, test_shape = infer_image_shape(npz[test_key])
    if image_shape != test_shape:
        raise ValueError(f"Train/test image shapes do not match: {image_shape} vs {test_shape}")
    labels, label_format = coerce_labels_to_class_ids(npz[label_key])
    info = DatasetInfo(train_key, label_key, test_key, image_shape, train_images.shape[0], test_images.shape[0], str(npz[train_key].dtype), str(npz[label_key].dtype), label_format)
    print("\nInferred dataset roles:")
    print(f"  - Training images: {info.train_key}")
    print(f"  - Training labels: {info.label_key}")
    print(f"  - Test images: {info.test_key}")
    print("Dataset summary:")
    print(f"  - Image shape: {info.image_shape}")
    print(f"  - Train samples: {info.train_count}")
    print(f"  - Test samples: {info.test_count}")
    print(f"  - Image dtype: {info.image_dtype}")
    print(f"  - Label dtype: {info.label_dtype}")
    print(f"  - Label format: {info.label_format}")
    print(f"  - Label distribution: {np.bincount(labels, minlength=15).tolist()}")
    return info, train_images, labels, test_images


def build_loaders(train_images: np.ndarray, labels: np.ndarray, test_images: np.ndarray, batch_size: int, val_size: float, seed: int):
    indices = np.arange(len(train_images))
    train_idx, val_idx = train_test_split(indices, test_size=val_size, random_state=seed, shuffle=True, stratify=labels)
    mean = train_images[train_idx].astype(np.float32).mean() / 255.0
    std = train_images[train_idx].astype(np.float32).std() / 255.0
    train_tensor = train_images.astype(np.float32) / 255.0
    test_tensor = test_images.astype(np.float32) / 255.0
    val_ds = DigitDataset(train_tensor[val_idx], labels[val_idx], mean, std)
    test_ds = DigitDataset(test_tensor, None, mean, std)
    pin_memory = torch.cuda.is_available()
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)
    return val_loader, test_loader, mean, std


def build_tta_transforms() -> List[Tuple[float, float, float, float]]:
    return [
        (0.0, 1.00, 0.00, 0.00),
        (0.0, 1.00, 0.06, 0.00),
        (0.0, 1.00, -0.06, 0.00),
        (0.0, 1.00, 0.00, 0.06),
        (0.0, 1.00, 0.00, -0.06),
        (5.0, 1.00, 0.00, 0.00),
        (-5.0, 1.00, 0.00, 0.00),
    ]


def apply_affine_batch(images: torch.Tensor, angle_deg: float, scale: float, tx: float, ty: float) -> torch.Tensor:
    angle = math.radians(angle_deg)
    cos_a = math.cos(angle) * scale
    sin_a = math.sin(angle) * scale
    theta = torch.tensor([[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=images.dtype, device=images.device).unsqueeze(0).repeat(images.size(0), 1, 1)
    grid = F.affine_grid(theta, size=images.size(), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def predict_logits_tta(model: nn.Module, images: torch.Tensor, device: torch.device, amp_enabled: bool) -> torch.Tensor:
    images = images.to(device, non_blocking=True)
    logits_sum = None
    for angle_deg, scale, tx, ty in build_tta_transforms():
        aug_images = apply_affine_batch(images, angle_deg, scale, tx, ty)
        with autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(aug_images)
        logits_sum = logits if logits_sum is None else logits_sum + logits
    return logits_sum / len(build_tta_transforms())


@torch.no_grad()
def evaluate_tta(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for images, targets in loader:
        targets = targets.to(device, non_blocking=True)
        logits = predict_logits_tta(model, images, device, amp_enabled)
        loss = criterion(logits, targets)
        total_loss += loss.item() * targets.size(0)
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, total_correct / total


@torch.no_grad()
def predict_tta(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool) -> np.ndarray:
    model.eval()
    preds = []
    for images in loader:
        logits = predict_logits_tta(model, images, device, amp_enabled)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def write_submission(preds: np.ndarray, path: str) -> None:
    preds = np.asarray(preds, dtype=np.int64)
    if preds.ndim != 1:
        raise ValueError("Predictions must be a 1D array.")
    if preds.min() < 0 or preds.max() > 14:
        raise ValueError("Submission labels must be integer class IDs in [0, 14].")
    pd.DataFrame({"ID": np.arange(len(preds), dtype=np.int64), "Label": preds}).to_csv(path, index=False)
    print(f"Saved submission to {path} with {len(preds)} rows.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a ResNet34 checkpoint with TTA.")
    parser.add_argument("--data-path", type=str, default="data.npz")
    parser.add_argument("--checkpoint", type=str, default="best_model_resnet34.pt")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--val-size", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--submission-path", type=str, default="submission_resnet34_tta.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    info, train_images, labels, test_images = inspect_dataset(args.data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    print("\nTTA summary:")
    print("  - Previous ResNet: ResNet18")
    print("  - Current backbone: ResNet34")
    print("  - TTA transforms: identity, left/right/up/down shifts, +/-5 degree rotations")
    val_loader, test_loader, mean, std = build_loaders(train_images, labels, test_images, args.batch_size, args.val_size, args.seed)
    print(f"\nNormalization stats from train split: mean={mean:.6f}, std={std:.6f}")
    model = ResNet34Digits(num_classes=15).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    print(f"Loaded checkpoint: {args.checkpoint}")
    amp_enabled = device.type == "cuda"
    val_loss, val_acc = evaluate_tta(model, val_loader, device, amp_enabled)
    print(f"\nTTA validation metrics | loss={val_loss:.4f} | accuracy={val_acc:.4f}")
    preds = predict_tta(model, test_loader, device, amp_enabled)
    if len(preds) != info.test_count:
        raise RuntimeError(f"Prediction count mismatch: got {len(preds)}, expected {info.test_count}")
    write_submission(preds, args.submission_path)


if __name__ == "__main__":
    main()
