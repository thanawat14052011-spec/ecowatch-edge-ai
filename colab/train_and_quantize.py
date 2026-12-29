#!/usr/bin/env python3
"""
EcoWatch Edge AI — Training, Multi-Model Benchmarking, and INT8 ONNX Quantization
Designed for Google Colab (Free T4 GPU) for GENIUS Olympiad Thailand 2027 (ThGO-2027).

Outputs (saved to ./artifacts/):
  - model_fp32.onnx          : Best architecture exported in FP32 (opset 17)
  - model_int8.onnx          : Static QDQ INT8 quantized model for ONNX Runtime Web
  - model_meta.json          : Metadata + real test-set metrics for web/models/
  - benchmark_results.csv    : Comparison across 3 architectures + FP32 vs INT8
  - confusion_matrix.png     : Confusion matrix of the quantized INT8 model on test set
  - dataset_manifest.csv     : Full provenance & license log for downloaded images
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Verified against https://api.inaturalist.org/v1/taxa on 2026-12-29
SPECIES_SPECS = [
    {"id": "blackchin_tilapia", "taxon_id": 230431, "sci": "Sarotherodon melanotheron"},
    {"id": "water_hyacinth", "taxon_id": 962637, "sci": "Pontederia crassipes"},
    {"id": "golden_apple_snail", "taxon_id": 1663458, "sci": "Pomacea canaliculata"},
    {"id": "giant_sensitive_plant", "taxon_id": 47445, "sci": "Mimosa pigra"},
    {"id": "sacred_lotus", "taxon_id": 82814, "sci": "Nelumbo nucifera"},
    {"id": "water_spinach", "taxon_id": 164077, "sci": "Ipomoea aquatica"},
]

ARCHITECTURES = [
    "mobilenetv3_small_100",
    "mobilenetv3_large_100",
    "efficientnet_b0",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224


def download_inaturalist_dataset(
    data_dir: Path,
    images_per_class: int = 250,
    delay_sec: float = 0.25,
) -> Path:
    """Downloads CC-licensed Research-Grade photos from iNaturalist with attribution manifest."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "dataset_manifest.csv"

    rows = []
    headers = {"User-Agent": "EcoWatch-ThGO2027-StudentResearch/1.0"}

    for spec in SPECIES_SPECS:
        cls_dir = raw_dir / spec["id"]
        cls_dir.mkdir(parents=True, exist_ok=True)

        existing = list(cls_dir.glob("*.jpg"))
        if len(existing) >= images_per_class:
            print(f"[SKIP] {spec['id']}: already has {len(existing)} images")
            continue

        downloaded = len(existing)
        page = 1
        seen_obs = {p.stem.split("_")[0] for p in existing}

        while downloaded < images_per_class and page <= 25:
            params = urllib.parse.urlencode(
                {
                    "taxon_id": spec["taxon_id"],
                    "quality_grade": "research",
                    "photos": "true",
                    "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa",
                    "per_page": 100,
                    "page": page,
                    "order_by": "votes",
                }
            )
            url = f"https://api.inaturalist.org/v1/observations?{params}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            results = payload.get("results", [])
            if not results:
                break

            for obs in results:
                if downloaded >= images_per_class:
                    break
                obs_id = str(obs.get("id"))
                if obs_id in seen_obs:
                    continue
                photos = obs.get("photos") or []
                if not photos:
                    continue
                photo = photos[0]
                photo_url = (photo.get("url") or "").replace("square", "medium")
                if not photo_url:
                    continue

                out_file = cls_dir / f"{obs_id}_{photo.get('id')}.jpg"
                try:
                    img_req = urllib.request.Request(photo_url, headers=headers)
                    with urllib.request.urlopen(img_req, timeout=15) as r:
                        out_file.write_bytes(r.read())
                    seen_obs.add(obs_id)
                    downloaded += 1
                    rows.append(
                        {
                            "class_id": spec["id"],
                            "taxon_id": spec["taxon_id"],
                            "observation_id": obs_id,
                            "license": photo.get("license_code", ""),
                            "attribution": photo.get("attribution", ""),
                            "file": str(out_file.relative_to(data_dir)),
                        }
                    )
                except Exception:
                    if out_file.exists():
                        out_file.unlink()
                time.sleep(delay_sec)

            page += 1
            print(f"  {spec['id']}: {downloaded}/{images_per_class} images")

    if rows:
        write_header = not manifest_path.exists()
        with manifest_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "class_id",
                    "taxon_id",
                    "observation_id",
                    "license",
                    "attribution",
                    "file",
                ],
            )
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    return raw_dir


def build_stratified_splits(
    raw_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[Tuple[Path, int]], List[str]]:
    from PIL import Image

    rng = random.Random(seed)
    labels = [s["id"] for s in SPECIES_SPECS]
    train_items: List[Tuple[Path, int]] = []
    val_items: List[Tuple[Path, int]] = []
    test_items: List[Tuple[Path, int]] = []

    for idx, cls_id in enumerate(labels):
        cls_dir = raw_dir / cls_id
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")
        valid_imgs = []
        for p in sorted(cls_dir.glob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                valid_imgs.append(p)
            except Exception:
                continue

        if len(valid_imgs) < 10:
            raise RuntimeError(f"Class '{cls_id}' has only {len(valid_imgs)} valid images (need >= 10).")

        rng.shuffle(valid_imgs)
        n = len(valid_imgs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_items.extend((p, idx) for p in valid_imgs[:n_train])
        val_items.extend((p, idx) for p in valid_imgs[n_train : n_train + n_val])
        test_items.extend((p, idx) for p in valid_imgs[n_train + n_val :])

    rng.shuffle(train_items)
    return train_items, val_items, test_items, labels


@dataclass
class EvalMetrics:
    accuracy: float
    macro_f1: float
    y_true: List[int]
    y_pred: List[int]


def train_one_architecture(
    arch: str,
    train_items: Sequence[Tuple[Path, int]],
    val_items: Sequence[Tuple[Path, int]],
    test_items: Sequence[Tuple[Path, int]],
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
):
    import numpy as np
    import timm
    import torch
    import torch.nn as nn
    from PIL import Image
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    class PathDataset(Dataset):
        def __init__(self, items, tfm):
            self.items = items
            self.tfm = tfm

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            p, y = self.items[i]
            with Image.open(p) as im:
                x = self.tfm(im.convert("RGB"))
            return x, y

    train_tfm = transforms.Compose(
        [
            transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tfm = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    train_loader = DataLoader(PathDataset(train_items, train_tfm), batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(PathDataset(val_items, eval_tfm), batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(PathDataset(test_items, eval_tfm), batch_size=batch_size, shuffle=False, num_workers=2)

    model = timm.create_model(arch, pretrained=True, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_true, val_pred = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                preds = model(xb.to(device)).argmax(dim=1).cpu().tolist()
                val_true.extend(yb.tolist())
                val_pred.extend(preds)
        val_f1 = float(f1_score(val_true, val_pred, average="macro"))
        val_acc = float(accuracy_score(val_true, val_pred))
        print(f"  [{arch}] epoch {epoch}/{epochs} | val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    test_true, test_pred = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            preds = model(xb.to(device)).argmax(dim=1).cpu().tolist()
            test_true.extend(yb.tolist())
            test_pred.extend(preds)

    metrics = EvalMetrics(
        accuracy=float(accuracy_score(test_true, test_pred)),
        macro_f1=float(f1_score(test_true, test_pred, average="macro")),
        y_true=test_true,
        y_pred=test_pred,
    )
    return model.cpu(), metrics, eval_tfm


def export_and_quantize_onnx(
    model,
    val_items: Sequence[Tuple[Path, int]],
    test_items: Sequence[Tuple[Path, int]],
    eval_tfm,
    out_dir: Path,
) -> Dict[str, object]:
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from PIL import Image
    from sklearn.metrics import accuracy_score, f1_score

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"

    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )

    class ValCalibrationReader(CalibrationDataReader):
        def __init__(self, items, input_name: str, limit: int = 120):
            self.input_name = input_name
            self.paths = [p for p, _ in items[:limit]]
            self._idx = 0

        def get_next(self):
            if self._idx >= len(self.paths):
                return None
            p = self.paths[self._idx]
            self._idx += 1
            with Image.open(p) as im:
                arr = eval_tfm(im.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
            return {self.input_name: arr}

    quant_mode = "static_qdq_int8"
    try:
        reader = ValCalibrationReader(val_items, input_name="input")
        quantize_static(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=False,
        )
    except Exception as exc:
        print(f"[WARN] Static QDQ quantization failed ({exc}); falling back to dynamic INT8.")
        quant_mode = "dynamic_int8"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )

    def eval_onnx(onnx_file: Path) -> Tuple[float, float, float, List[int], List[int]]:
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        y_true, y_pred, times_ms = [], [], []
        for p, y in test_items:
            with Image.open(p) as im:
                arr = eval_tfm(im.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
            t0 = time.perf_counter()
            out = sess.run(None, {in_name: arr})[0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            y_true.append(y)
            y_pred.append(int(np.argmax(out, axis=1)[0]))
        return (
            float(accuracy_score(y_true, y_pred)),
            float(f1_score(y_true, y_pred, average="macro")),
            float(np.median(times_ms)),
            y_true,
            y_pred,
        )

    fp32_acc, fp32_f1, fp32_ms, _, _ = eval_onnx(fp32_path)
    int8_acc, int8_f1, int8_ms, y_true, y_pred = eval_onnx(int8_path)

    return {
        "quantization": quant_mode,
        "fp32Path": fp32_path,
        "int8Path": int8_path,
        "fp32SizeMb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8SizeMb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "fp32Accuracy": round(fp32_acc, 4),
        "fp32MacroF1": round(fp32_f1, 4),
        "fp32CpuMedianMs": round(fp32_ms, 2),
        "int8Accuracy": round(int8_acc, 4),
        "int8MacroF1": round(int8_f1, 4),
        "int8CpuMedianMs": round(int8_ms, 2),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def save_confusion_matrix(y_true: List[int], y_pred: List[int], labels: List[str], out_png: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Greens", xticks_rotation=30, colorbar=False)
    ax.set_title("EcoWatch Edge AI — INT8 ONNX Confusion Matrix (Test Set)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train & quantize EcoWatch Edge AI models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--images-per-class", type=int, default=200)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    raw_dir = args.data_dir / "raw"
    if not args.skip_download:
        raw_dir = download_inaturalist_dataset(args.data_dir, images_per_class=args.images_per_class)

    train_items, val_items, test_items, labels = build_stratified_splits(raw_dir, seed=args.seed)
    print(f"Dataset split: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}")

    summary_rows = []
    best_arch = None
    best_bundle = None
    best_f1 = -1.0

    for arch in ARCHITECTURES:
        print(f"\n=== Training {arch} ===")
        model, metrics, eval_tfm = train_one_architecture(
            arch=arch,
            train_items=train_items,
            val_items=val_items,
            test_items=test_items,
            num_classes=len(labels),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        summary_rows.append(
            {
                "architecture": arch,
                "precision": "pytorch_fp32",
                "test_accuracy": round(metrics.accuracy, 4),
                "test_macro_f1": round(metrics.macro_f1, 4),
                "size_mb": "",
                "cpu_median_ms": "",
            }
        )
        if metrics.macro_f1 > best_f1:
            best_f1 = metrics.macro_f1
            best_arch = arch
            best_bundle = (model, eval_tfm)

    print(f"\n=== Exporting & Quantizing Best Architecture: {best_arch} ===")
    best_model, best_eval_tfm = best_bundle
    qres = export_and_quantize_onnx(best_model, val_items, test_items, best_eval_tfm, args.out_dir)

    summary_rows.append(
        {
            "architecture": best_arch,
            "precision": "onnx_fp32",
            "test_accuracy": qres["fp32Accuracy"],
            "test_macro_f1": qres["fp32MacroF1"],
            "size_mb": qres["fp32SizeMb"],
            "cpu_median_ms": qres["fp32CpuMedianMs"],
        }
    )
    summary_rows.append(
        {
            "architecture": best_arch,
            "precision": qres["quantization"],
            "test_accuracy": qres["int8Accuracy"],
            "test_macro_f1": qres["int8MacroF1"],
            "size_mb": qres["int8SizeMb"],
            "cpu_median_ms": qres["int8CpuMedianMs"],
        }
    )

    csv_path = args.out_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["architecture", "precision", "test_accuracy", "test_macro_f1", "size_mb", "cpu_median_ms"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    save_confusion_matrix(qres["y_true"], qres["y_pred"], labels, args.out_dir / "confusion_matrix.png")

    meta = {
        "modelName": f"EcoWatch-{best_arch}-INT8",
        "architecture": best_arch,
        "quantization": qres["quantization"],
        "inputSize": INPUT_SIZE,
        "labels": labels,
        "confidenceThreshold": 0.65,
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "datasetSplit": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "benchmark": {
            "fp32Accuracy": qres["fp32Accuracy"],
            "fp32MacroF1": qres["fp32MacroF1"],
            "fp32SizeMb": qres["fp32SizeMb"],
            "fp32CpuMedianMs": qres["fp32CpuMedianMs"],
            "int8Accuracy": qres["int8Accuracy"],
            "int8MacroF1": qres["int8MacroF1"],
            "int8SizeMb": qres["int8SizeMb"],
            "int8CpuMedianMs": qres["int8CpuMedianMs"],
        },
    }
    (args.out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDone! Copy artifacts/model_int8.onnx and artifacts/model_meta.json into web/models/")


if __name__ == "__main__":
    main()
