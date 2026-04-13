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
        if unique.min() >= 0 and unique.max() <= 14:
            return rounded, "integer class ids 0-14"
    if labels.ndim == 2 and labels.shape[1] == 15:
        return labels.argmax(axis=1).astype(np.int64), "one-hot 15-class labels"
    if labels.ndim == 2 and labels.shape[1] == 2:
        out = []
        for pair in labels:
            key = tuple(sorted(int(v) for v in pair))
            out.append(PAIR_TO_LABEL[key])
        return np.asarray(out, dtype=np.int64), "digit-pair labels converted to class ids"
    raise ValueError(f"Unsupported label shape: {labels.shape}")


def choose_keys(npz: np.lib.npyio.NpzFile) -> Tuple[str, str, str]:
    arrays = {k: npz[k] for k in npz.files}
    label_candidates = [k for k in npz.files if arrays[k].ndim == 1]
    image_candidates = [k for k in npz.files if arrays[k].ndim >= 2]
    if not label_candidates:
        raise ValueError("Could not infer any label array from the npz file.")
    label_key = label_candidates[0]
    label_n = arrays[label_key].shape[0]
    train_key = next((k for k in image_candidates if arrays[k].shape[0] == label_n), None)
    test_key = next((k for k in image_candidates if k != train_key), None)
    if train_key is None or test_key is None:
        raise ValueError("Could not infer train/test image arrays from the npz file.")
    return train_key, label_key, test_key


def inspect_dataset(npz_path: str):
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
    info = DatasetInfo(
        train_key,
        label_key,
        test_key,
        image_shape,
        train_images.shape[0],
        test_images.shape[0],
        str(npz[train_key].dtype),
        str(npz[label_key].dtype),
        label_format,
    )
    return info, train_images, labels, test_images


def build_loaders(train_images, labels, test_images, batch_size, val_size, seed):
    indices = np.arange(len(train_images))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )
    mean = train_images[train_idx].astype(np.float32).mean() / 255.0
    std = train_images[train_idx].astype(np.float32).std() / 255.0
    train_tensor = train_images.astype(np.float32) / 255.0
    test_tensor = test_images.astype(np.float32) / 255.0
    val_ds = DigitDataset(train_tensor[val_idx], labels[val_idx], mean, std)
    test_ds = DigitDataset(test_tensor, None, mean, std)
    pin_memory = torch.cuda.is_available()
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)
    return val_loader, test_loader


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
    theta = torch.tensor(
        [[cos_a, -sin_a, tx], [sin_a, cos_a, ty]],
        dtype=images.dtype,
        device=images.device,
    ).unsqueeze(0).repeat(images.size(0), 1, 1)
    grid = F.affine_grid(theta, size=images.size(), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def predict_probs_tta(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool) -> np.ndarray:
    model.eval()
    transforms = build_tta_transforms()
    all_probs = []
    for batch in loader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device, non_blocking=True)
        probs_sum = None
        for angle_deg, scale, tx, ty in transforms:
            aug_images = apply_affine_batch(images, angle_deg, scale, tx, ty)
            with autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(aug_images)
                probs = torch.softmax(logits, dim=1)
            probs_sum = probs if probs_sum is None else probs_sum + probs
        all_probs.append((probs_sum / len(transforms)).cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def evaluate_probs(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    probs = np.clip(probs, 1e-12, 1.0)
    preds = probs.argmax(axis=1)
    acc = float((preds == labels).mean())
    loss = float(-np.log(probs[np.arange(len(labels)), labels]).mean())
    return loss, acc


def arithmetic_mean(prob_list: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    stack = np.stack(prob_list, axis=0)
    return np.tensordot(weights, stack, axes=(0, 0))


def geometric_mean(prob_list: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    stack = np.stack(prob_list, axis=0)
    logp = np.log(np.clip(stack, 1e-12, 1.0))
    combined = np.exp(np.tensordot(weights, logp, axes=(0, 0)))
    combined /= combined.sum(axis=1, keepdims=True)
    return combined


def write_submission(preds: np.ndarray, path: str):
    preds = np.asarray(preds, dtype=np.int64)
    pd.DataFrame({"ID": np.arange(len(preds), dtype=np.int64), "Label": preds}).to_csv(path, index=False)
    print(f"Saved submission to {path} with {len(preds)} rows.")


def parse_args():
    parser = argparse.ArgumentParser(description="Robust ResNet34 softmax ensemble")
    parser.add_argument("--data-path", type=str, default="data.npz")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--val-size", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--submission-prefix", type=str, default="submission_resnet34_robust")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    info, train_images, labels, test_images = inspect_dataset(args.data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    configs = [
        ("seed42", "best_model_resnet34_seed42.pt"),
        ("seed2024", "best_model_resnet34_seed2024.pt"),
        ("seed3407", "best_model_resnet34_seed3407.pt"),
        ("seed1337", "best_model_resnet34_seed1337.pt"),
        ("seed8888", "best_model_resnet34_seed8888.pt"),
    ]

    val_loader, test_loader = build_loaders(
        train_images, labels, test_images, args.batch_size, args.val_size, args.seed
    )

    val_probs = {}
    test_probs = {}
    for name, ckpt in configs:
        model = ResNet34Digits(num_classes=15).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"Loaded {name}: {ckpt}")
        val_probs[name] = predict_probs_tta(model, val_loader, device, amp_enabled)
        test_probs[name] = predict_probs_tta(model, test_loader, device, amp_enabled)

    val_labels = val_loader.dataset.labels
    assert val_labels is not None

    # Conservative candidates meant to generalize better than an aggressively tuned search.
    candidates = [
        (
            "strong4_equal_arith",
            ["seed2024", "seed3407", "seed1337", "seed8888"],
            "arith",
            np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64),
        ),
        (
            "strong4_equal_geom",
            ["seed2024", "seed3407", "seed1337", "seed8888"],
            "geom",
            np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64),
        ),
        (
            "strong3_equal_arith",
            ["seed2024", "seed1337", "seed8888"],
            "arith",
            np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64),
        ),
        (
            "strong3_equal_geom",
            ["seed2024", "seed1337", "seed8888"],
            "geom",
            np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64),
        ),
        (
            "strong4_light_arith",
            ["seed2024", "seed3407", "seed1337", "seed8888"],
            "arith",
            np.array([0.20, 0.20, 0.30, 0.30], dtype=np.float64),
        ),
        (
            "strong4_light_geom",
            ["seed2024", "seed3407", "seed1337", "seed8888"],
            "geom",
            np.array([0.20, 0.20, 0.30, 0.30], dtype=np.float64),
        ),
    ]

    print("\nRobust ensemble candidates:")
    best_name = None
    best_val_probs = None
    best_test_probs = None
    best_loss = None
    best_acc = None

    for name, members, mode, weights in candidates:
        member_val_probs = [val_probs[m] for m in members]
        member_test_probs = [test_probs[m] for m in members]
        if mode == "arith":
            combined_val = arithmetic_mean(member_val_probs, weights)
            combined_test = arithmetic_mean(member_test_probs, weights)
        else:
            combined_val = geometric_mean(member_val_probs, weights)
            combined_test = geometric_mean(member_test_probs, weights)
        loss, acc = evaluate_probs(combined_val, val_labels)
        print(
            f"  - {name} | mode={mode} | members={','.join(members)} | "
            f"weights={','.join(f'{w:.2f}' for w in weights)} | loss={loss:.4f} | acc={acc:.4f}"
        )
        preds = combined_test.argmax(axis=1)
        write_submission(preds, f"{args.submission_prefix}_{name}.csv")
        if best_acc is None or acc > best_acc or (acc == best_acc and loss < best_loss):
            best_name = name
            best_val_probs = combined_val
            best_test_probs = combined_test
            best_loss = loss
            best_acc = acc

    assert best_name is not None and best_test_probs is not None
    print(f"\nRecommended robust ensemble: {best_name} | loss={best_loss:.4f} | acc={best_acc:.4f}")
    final_preds = best_test_probs.argmax(axis=1)
    if len(final_preds) != info.test_count:
        raise RuntimeError(f"Prediction count mismatch: got {len(final_preds)}, expected {info.test_count}")
    write_submission(final_preds, f"{args.submission_prefix}_recommended.csv")


if __name__ == "__main__":
    main()
