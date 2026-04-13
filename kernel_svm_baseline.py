import argparse
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
    label_format: str


def infer_image_shape(array: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    if array.ndim == 2:
        pixels = array.shape[1]
        side = int(round(math.sqrt(pixels)))
        if side * side != pixels:
            raise ValueError(f"Cannot reshape flat images with {pixels} pixels into square images.")
        return array.reshape(array.shape[0], 1, side, side), (1, side, side)
    if array.ndim == 3:
        return array[:, None, :, :], (1, array.shape[1], array.shape[2])
    if array.ndim == 4:
        if array.shape[1] in (1, 3):
            return array, (array.shape[1], array.shape[2], array.shape[3])
        if array.shape[-1] in (1, 3):
            x = np.transpose(array, (0, 3, 1, 2))
            return x, (x.shape[1], x.shape[2], x.shape[3])
    raise ValueError(f"Unsupported image array shape: {array.shape}")


def coerce_labels_to_class_ids(labels: np.ndarray):
    labels = np.asarray(labels)
    if labels.ndim == 1:
        y = np.rint(labels).astype(np.int64)
        if y.min() >= 0 and y.max() <= 14:
            return y, "integer class ids 0-14"
    if labels.ndim == 2 and labels.shape[1] == 15:
        return labels.argmax(axis=1).astype(np.int64), "one-hot 15-class labels"
    if labels.ndim == 2 and labels.shape[1] == 2:
        out = []
        for pair in labels:
            out.append(PAIR_TO_LABEL[tuple(sorted(int(v) for v in pair))])
        return np.asarray(out, dtype=np.int64), "digit-pair labels converted to class ids"
    raise ValueError(f"Unsupported label shape: {labels.shape}")


def choose_keys(npz):
    arrays = {k: npz[k] for k in npz.files}
    label_key = next((k for k in npz.files if arrays[k].ndim == 1), None)
    if label_key is None:
        raise ValueError("Could not infer label key")
    label_n = arrays[label_key].shape[0]
    image_keys = [k for k in npz.files if arrays[k].ndim >= 2]
    train_key = next((k for k in image_keys if arrays[k].shape[0] == label_n), None)
    test_key = next((k for k in image_keys if k != train_key), None)
    if train_key is None or test_key is None:
        raise ValueError("Could not infer train/test image keys")
    return train_key, label_key, test_key


def load_data(path: str):
    npz = np.load(path, allow_pickle=True)
    train_key, label_key, test_key = choose_keys(npz)
    train_images, image_shape = infer_image_shape(npz[train_key])
    test_images, _ = infer_image_shape(npz[test_key])
    labels, label_format = coerce_labels_to_class_ids(npz[label_key])
    info = DatasetInfo(train_key, label_key, test_key, image_shape, train_images.shape[0], test_images.shape[0], label_format)
    print(info)
    return npz[train_key].astype(np.float32), labels, npz[test_key].astype(np.float32)


def write_submission(preds: np.ndarray, path: str):
    pd.DataFrame({"ID": np.arange(len(preds), dtype=np.int64), "Label": preds.astype(np.int64)}).to_csv(path, index=False)
    print(f"Saved submission to {path}")


def main():
    parser = argparse.ArgumentParser(description="Kernel SVM baseline")
    parser.add_argument("--data-path", type=str, default="data.npz")
    parser.add_argument("--val-size", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--pca-dim", type=int, default=64)
    parser.add_argument("--submission-path", type=str, default="submission_kernel_svm.csv")
    args = parser.parse_args()

    x, y, x_test = load_data(args.data_path)
    x_train, x_val, y_train, y_val = train_test_split(x / 255.0, y, test_size=args.val_size, random_state=args.seed, stratify=y, shuffle=True)
    subset = min(args.train_size, len(x_train))
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(x_train), size=subset, replace=False)
    x_sub = x_train[idx]
    y_sub = y_train[idx]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=min(args.pca_dim, x_sub.shape[1]), random_state=args.seed)),
        ("svc", SVC(kernel="rbf", C=5.0, gamma="scale")),
    ])
    model.fit(x_sub, y_sub)
    val_acc = accuracy_score(y_val, model.predict(x_val))
    print(f"Validation accuracy: {val_acc:.4f}")
    write_submission(model.predict(x_test / 255.0), args.submission_path)

if __name__ == "__main__":
    main()
