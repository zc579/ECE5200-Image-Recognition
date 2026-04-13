import argparse
import copy
import math
import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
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
    def __init__(self, images: np.ndarray, labels: Optional[np.ndarray], mean: float, std: float, augment: bool = False):
        self.images = images.astype(np.float32, copy=False)
        self.labels = None if labels is None else labels.astype(np.int64, copy=False)
        self.mean = float(mean)
        self.std = float(std) if std > 1e-6 else 1.0
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        angle = math.radians(random.uniform(-12.0, 12.0))
        scale = random.uniform(0.94, 1.06)
        tx = random.uniform(-0.08, 0.08)
        ty = random.uniform(-0.08, 0.08)
        theta = torch.tensor(
            [[scale * math.cos(angle), -scale * math.sin(angle), tx], [scale * math.sin(angle), scale * math.cos(angle), ty]],
            dtype=x.dtype,
            device=x.device,
        ).unsqueeze(0)
        grid = F.affine_grid(theta, size=(1, 1, x.shape[-2], x.shape[-1]), align_corners=False)
        return F.grid_sample(x.unsqueeze(0), grid, mode='bilinear', padding_mode='zeros', align_corners=False).squeeze(0)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.images[idx])
        x = (x - self.mean) / self.std
        if self.augment:
            x = self._augment(x)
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
            raise ValueError(f'Cannot reshape flat images with {pixels} pixels into square images.')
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
    raise ValueError(f'Unsupported image array shape: {array.shape}')


def coerce_labels_to_class_ids(labels: np.ndarray) -> Tuple[np.ndarray, str]:
    labels = np.asarray(labels)
    if labels.ndim == 1:
        rounded = np.rint(labels).astype(np.int64)
        unique = np.unique(rounded)
        if unique.min() >= 0 and unique.max() <= 14:
            return rounded, 'integer class ids 0-14'
    if labels.ndim == 2 and labels.shape[1] == 15:
        return labels.argmax(axis=1).astype(np.int64), 'one-hot 15-class labels'
    if labels.ndim == 2 and labels.shape[1] == 2:
        out = []
        for pair in labels:
            key = tuple(sorted(int(v) for v in pair))
            out.append(PAIR_TO_LABEL[key])
        return np.asarray(out, dtype=np.int64), 'digit-pair labels converted to class ids'
    raise ValueError(f'Unsupported label shape: {labels.shape}')


def choose_keys(npz: np.lib.npyio.NpzFile) -> Tuple[str, str, str]:
    arrays = {k: npz[k] for k in npz.files}
    label_candidates = [k for k in npz.files if arrays[k].ndim == 1]
    image_candidates = [k for k in npz.files if arrays[k].ndim >= 2]
    if not label_candidates:
        raise ValueError('Could not infer any label array from the npz file.')
    label_key = label_candidates[0]
    label_n = arrays[label_key].shape[0]
    train_key = next((k for k in image_candidates if arrays[k].shape[0] == label_n), None)
    test_key = next((k for k in image_candidates if k != train_key), None)
    if train_key is None or test_key is None:
        raise ValueError('Could not infer train/test image arrays from the npz file.')
    return train_key, label_key, test_key


def inspect_dataset(npz_path: str):
    npz = np.load(npz_path, allow_pickle=True)
    print(f'Loaded archive: {npz_path}')
    print('Arrays found:')
    for key in npz.files:
        arr = npz[key]
        print(f'  - {key}: shape={arr.shape}, dtype={arr.dtype}')
    train_key, label_key, test_key = choose_keys(npz)
    train_images, image_shape = infer_image_shape(npz[train_key])
    test_images, test_shape = infer_image_shape(npz[test_key])
    if image_shape != test_shape:
        raise ValueError(f'Train/test image shapes do not match: {image_shape} vs {test_shape}')
    labels, label_format = coerce_labels_to_class_ids(npz[label_key])
    info = DatasetInfo(train_key, label_key, test_key, image_shape, train_images.shape[0], test_images.shape[0], str(npz[train_key].dtype), str(npz[label_key].dtype), label_format)
    print('\nInferred dataset roles:')
    print(f'  - Training images: {info.train_key}')
    print(f'  - Training labels: {info.label_key}')
    print(f'  - Test images: {info.test_key}')
    print('Dataset summary:')
    print(f'  - Image shape: {info.image_shape}')
    print(f'  - Train samples: {info.train_count}')
    print(f'  - Test samples: {info.test_count}')
    print(f'  - Label format: {info.label_format}')
    return info, train_images, labels, test_images


def build_loaders(train_images, labels, test_images, batch_size, val_size, seed):
    indices = np.arange(len(train_images))
    train_idx, val_idx = train_test_split(indices, test_size=val_size, random_state=seed, shuffle=True, stratify=labels)
    mean = train_images[train_idx].astype(np.float32).mean() / 255.0
    std = train_images[train_idx].astype(np.float32).std() / 255.0
    train_tensor = train_images.astype(np.float32) / 255.0
    test_tensor = test_images.astype(np.float32) / 255.0
    train_ds = DigitDataset(train_tensor[train_idx], labels[train_idx], mean, std, augment=True)
    val_ds = DigitDataset(train_tensor[val_idx], labels[val_idx], mean, std, augment=False)
    test_ds = DigitDataset(test_tensor, None, mean, std, augment=False)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader, mean, std


@torch.no_grad()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)
        total_loss += loss.item() * targets.size(0)
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, total_correct / total


def train_one_epoch(model, loader, optimizer, scaler, device, amp_enabled, criterion):
    model.train()
    total_loss = 0.0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * targets.size(0)
        total += targets.size(0)
    return total_loss / total


@torch.no_grad()
def predict(model, loader, device, amp_enabled):
    model.eval()
    preds = []
    for images in loader:
        images = images.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def fit(model, train_loader, val_loader, device, epochs, lr, weight_decay, patience, checkpoint_path):
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    amp_enabled = device.type == 'cuda'
    scaler = GradScaler(device.type, enabled=amp_enabled)
    best_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    wait = 0
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, amp_enabled, criterion)
        val_loss, val_acc = evaluate(model, val_loader, device, amp_enabled)
        scheduler.step()
        print(f'Epoch {epoch:02d}/{epochs:02d} | lr={optimizer.param_groups[0]["lr"]:.6f} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}')
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, checkpoint_path)
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f'Early stopping triggered after {epoch} epochs.')
                break
    if best_state is None:
        raise RuntimeError('Training completed without a best checkpoint.')
    model.load_state_dict(best_state)
    print(f'Best validation accuracy: {best_acc:.4f}')
    return model


def write_submission(preds, path):
    preds = np.asarray(preds, dtype=np.int64)
    pd.DataFrame({'ID': np.arange(len(preds), dtype=np.int64), 'Label': preds}).to_csv(path, index=False)
    print(f'Saved submission to {path} with {len(preds)} rows.')


def parse_args():
    parser = argparse.ArgumentParser(description='Train a ResNet34 model for overlapping-digit classification.')
    parser.add_argument('--data-path', type=str, default='data.npz')
    parser.add_argument('--batch-size', type=int, default=384)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1.2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--val-size', type=float, default=0.12)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint-path', type=str, default='best_model_resnet34.pt')
    parser.add_argument('--submission-path', type=str, default='submission_resnet34.csv')
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    info, train_images, labels, test_images = inspect_dataset(args.data_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\nUsing device: {device}')
    print('\nModel summary:')
    print(f'  - Model: ResNet34')
    print(f'  - Seed: {args.seed}')
    print(f'  - Epochs: {args.epochs}')
    print('  - Strategy: train >= 30 epochs and save the best validation checkpoint')
    train_loader, val_loader, test_loader, mean, std = build_loaders(train_images, labels, test_images, args.batch_size, args.val_size, args.seed)
    print(f'\nNormalization stats from train split: mean={mean:.6f}, std={std:.6f}')
    model = ResNet34Digits(num_classes=15).to(device)
    model = fit(model, train_loader, val_loader, device, args.epochs, args.lr, args.weight_decay, args.patience, args.checkpoint_path)
    amp_enabled = device.type == 'cuda'
    val_loss, val_acc = evaluate(model, val_loader, device, amp_enabled)
    print(f'\nFinal validation metrics | loss={val_loss:.4f} | accuracy={val_acc:.4f}')
    preds = predict(model, test_loader, device, amp_enabled)
    if len(preds) != info.test_count:
        raise RuntimeError(f'Prediction count mismatch: got {len(preds)}, expected {info.test_count}')
    write_submission(preds, args.submission_path)

if __name__ == '__main__':
    main()
