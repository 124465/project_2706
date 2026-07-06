from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image


def collect_label_values(mask_dir, sample_ids, ignore_index=255):
    values = set()

    for sample_id in sample_ids:
        mask_path = Path(mask_dir) / sample_id
        mask = np.array(Image.open(mask_path), dtype=np.int64)
        values.update(int(value) for value in np.unique(mask) if int(value) != ignore_index)

    return sorted(values)


def build_label_map(label_values):
    return {src_label: dst_label for dst_label, src_label in enumerate(sorted(label_values))}


def update_confusion_matrix(confusion_matrix, pred, target, num_classes, ignore_index=255):
    pred = pred.view(-1)
    target = target.view(-1)
    valid = target != ignore_index

    if not torch.any(valid):
        return confusion_matrix

    pred = pred[valid]
    target = target[valid]
    indices = target * num_classes + pred
    counts = torch.bincount(indices, minlength=num_classes * num_classes)
    confusion_matrix += counts.view(num_classes, num_classes)
    return confusion_matrix


def compute_segmentation_metrics(confusion_matrix):
    confusion = confusion_matrix.float()
    correct = torch.diag(confusion).sum()
    total = confusion.sum().clamp_min(1.0)
    pixel_accuracy = (correct / total).item()

    union = confusion.sum(dim=1) + confusion.sum(dim=0) - torch.diag(confusion)
    iou = torch.diag(confusion) / union.clamp_min(1.0)
    valid_classes = union > 0
    miou = iou[valid_classes].mean().item() if torch.any(valid_classes) else 0.0

    return {
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": miou,
        "per_class_iou": iou.tolist(),
    }


def unwrap_model_output(output):
    if isinstance(output, dict):
        return output["out"]
    return output


def save_json(file_path, payload):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
