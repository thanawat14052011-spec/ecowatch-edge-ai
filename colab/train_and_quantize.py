#!/usr/bin/env python3
"""
EcoWatch Edge AI — Training, Multi-Model Benchmarking, and INT8 ONNX Quantization
Designed for Google Colab (Free T4 GPU) for GENIUS Olympiad Thailand 2027 (ThGO-2027).

Outputs (saved to ./artifacts/):
  - model_fp32.onnx          : Best architecture exported in FP32 (opset 17)
  - model_int8.onnx          : The better of two INT8 versions, for ONNX Runtime Web
  - model_meta.json          : Metadata + real test-set metrics for web/models/
  - benchmark_results.csv    : Comparison across 3 architectures + FP32 vs INT8
  - confusion_matrix.png     : Confusion matrix of the quantized INT8 model on test set
  - test_predictions.csv     : Its answer for every test photo, for the error analysis
  - checkpoints/<arch>.pt    : Trained weights, saved as soon as each model finishes
Saved to ./data/:
  - dataset_manifest.csv     : Full provenance & license log for downloaded images

How the three data splits are used (keep it this way, or the reported score is not honest):
  train : fit the weights, and calibrate the INT8 ranges
  val   : pick the best epoch, the best architecture and the better INT8 version
  test  : reported numbers only, never used to choose anything
Photos by the same observer always stay in the same split, because one person often
uploads several near-identical photos of the same plant or fish on the same day.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Taxon IDs checked against https://api.inaturalist.org/v1/taxa on 2026-12-29.
# The order here is the model's output order and must match web/js/species-config.js
# (tests/core.test.mjs compares the two files).
SPECIES_SPECS = [
    {"id": "blackchin_tilapia", "taxon_id": 230431, "sci": "Sarotherodon melanotheron"},
    {"id": "water_hyacinth", "taxon_id": 962637, "sci": "Pontederia crassipes"},
    # 1663458 is a species complex on purpose: P. canaliculata and P. maculata both occur
    # in Thailand and cannot be told apart reliably from a photo.
    {"id": "golden_apple_snail", "taxon_id": 1663458, "sci": "Pomacea canaliculata complex"},
    {"id": "giant_sensitive_plant", "taxon_id": 47445, "sci": "Mimosa pigra"},
    {"id": "sacred_lotus", "taxon_id": 82814, "sci": "Nelumbo nucifera"},
    {"id": "water_spinach", "taxon_id": 164077, "sci": "Ipomoea aquatica"},
    # Look-alikes, so that a Nile tilapia is not forced into "blackchin tilapia"
    # and a common sensitive plant is not forced into "giant sensitive plant".
    {"id": "nile_tilapia", "taxon_id": 121324, "sci": "Oreochromis niloticus"},
    {"id": "sensitive_plant", "taxon_id": 51921, "sci": "Mimosa pudica"},
]

ARCHITECTURES = [
    "mobilenetv3_small_100",
    "mobilenetv3_large_100",
    "efficientnet_b0",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
CONFIDENCE_THRESHOLD = 0.65

HTTP_HEADERS = {"User-Agent": "EcoWatch-ThGO2027-StudentResearch/1.0"}
PHOTO_LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"
MANIFEST_FIELDS = [
    "class_id",
    "taxon_id",
    "taxon_name",
    "observation_id",
    "observer_id",
    "observed_on",
    "license",
    "attribution",
    "file",
]

Item = Tuple[Path, int]


def http_get(url: str, timeout: int = 30, attempts: int = 4) -> bytes:
    """GET with retries, so one dropped connection does not end the whole run."""
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers=HTTP_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def read_manifest(data_dir: Path) -> List[Dict[str, str]]:
    """Rows of dataset_manifest.csv whose image file is really on disk."""
    path = data_dir / "dataset_manifest.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != MANIFEST_FIELDS:
            raise RuntimeError(
                f"{path} was written by an older version of this script. "
                f"Delete the folder '{data_dir}' and run again."
            )
        rows = {row["file"]: row for row in reader if (data_dir / row["file"]).exists()}
        return list(rows.values())


def download_inaturalist_dataset(
    data_dir: Path,
    images_per_class: int = 250,
    workers: int = 4,
) -> None:
    """Downloads CC-licensed Research-Grade photos from iNaturalist.

    Each photo is logged in dataset_manifest.csv as soon as it is saved, so an interrupted
    run can be started again without losing the license and attribution records.
    """
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "dataset_manifest.csv"

    done: Dict[str, set] = defaultdict(set)
    for row in read_manifest(data_dir):
        done[row["class_id"]].add(row["observation_id"])

    is_new = not manifest_path.exists()
    with manifest_path.open("a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if is_new:
            writer.writeheader()

        for spec in SPECIES_SPECS:
            seen = done[spec["id"]]
            (raw_dir / spec["id"]).mkdir(exist_ok=True)
            page = 1

            while len(seen) < images_per_class and page <= 25:
                params = urllib.parse.urlencode(
                    {
                        "taxon_id": spec["taxon_id"],
                        "quality_grade": "research",
                        "photos": "true",
                        "photo_license": PHOTO_LICENSES,
                        "per_page": 100,
                        "page": page,
                        "order_by": "votes",
                    }
                )
                payload = json.loads(http_get(f"https://api.inaturalist.org/v1/observations?{params}"))
                observations = payload.get("results", [])
                if not observations:
                    break

                jobs = []
                for obs in observations:
                    if len(seen) + len(jobs) >= images_per_class:
                        break
                    obs_id = str(obs["id"])
                    photo = (obs.get("photos") or [{}])[0]
                    # The search matches an observation if ANY of its photos is CC-licensed,
                    # so the licence of the photo we take is checked again here.
                    if obs_id in seen or not photo.get("url") or not photo.get("license_code"):
                        continue
                    file = raw_dir / spec["id"] / f"{obs_id}_{photo['id']}.jpg"
                    row = {
                        "class_id": spec["id"],
                        "taxon_id": spec["taxon_id"],
                        "taxon_name": (obs.get("taxon") or {}).get("name", ""),
                        "observation_id": obs_id,
                        "observer_id": (obs.get("user") or {}).get("id", f"obs{obs_id}"),
                        "observed_on": obs.get("observed_on") or "",
                        "license": photo["license_code"],
                        "attribution": photo.get("attribution", ""),
                        "file": file.relative_to(data_dir).as_posix(),
                    }
                    jobs.append((photo["url"].replace("square", "medium"), file, row))

                def fetch(job):
                    url, file, row = job
                    try:
                        file.write_bytes(http_get(url))
                        return row
                    except Exception as exc:
                        print(f"    skipped {url}: {exc}")
                        return None

                for row in pool.map(fetch, jobs):
                    if row:
                        writer.writerow(row)
                        seen.add(row["observation_id"])
                f.flush()
                page += 1
                time.sleep(1.0)  # iNaturalist asks API clients to stay near 1 request/second

            print(f"  {spec['id']}: {len(seen)}/{images_per_class} images")


def build_splits(data_dir: Path, seed: int = 42) -> Tuple[List[Item], List[Item], List[Item], List[str]]:
    """70/15/15 split, balanced by class and grouped by observer."""
    from PIL import Image
    from sklearn.model_selection import StratifiedGroupKFold

    labels = [s["id"] for s in SPECIES_SPECS]
    items: List[Item] = []
    observers: List[str] = []
    for row in read_manifest(data_dir):
        path = data_dir / row["file"]
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception:
            continue
        items.append((path, labels.index(row["class_id"])))
        observers.append(row["observer_id"])

    counts = Counter(y for _, y in items)
    for idx, cls_id in enumerate(labels):
        if counts[idx] < 20:
            raise RuntimeError(f"Class '{cls_id}' has only {counts[idx]} valid images (need >= 20).")

    # 20 folds of 5% each: 3 for test, 3 for val, 14 for train.
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold_of = [0] * len(items)
    for fold, (_, members) in enumerate(folds.split(items, [y for _, y in items], observers)):
        for i in members:
            fold_of[i] = fold

    test = [it for it, fold in zip(items, fold_of) if fold < 3]
    val = [it for it, fold in zip(items, fold_of) if 3 <= fold < 6]
    train = [it for it, fold in zip(items, fold_of) if fold >= 6]
    random.Random(seed).shuffle(train)

    for name, split in (("train", train), ("val", val), ("test", test)):
        per_class = Counter(y for _, y in split)
        missing = [labels[i] for i in range(len(labels)) if per_class[i] == 0]
        if missing:
            raise RuntimeError(f"No '{name}' images for {missing}. Increase --images-per-class.")
        print(f"  {name:5} {len(split):5} images | " + " ".join(f"{labels[i]}={per_class[i]}" for i in range(len(labels))))
    return train, val, test, labels


def make_transforms():
    from torchvision import transforms

    to_input = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    train_tfm = transforms.Compose(
        [
            transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            *to_input,
        ]
    )
    # Must show the model the same area as web/js/preprocess.js: the whole centre square.
    eval_tfm = transforms.Compose([transforms.Resize(INPUT_SIZE), transforms.CenterCrop(INPUT_SIZE), *to_input])
    return train_tfm, eval_tfm


def load_image(path: Path, tfm):
    from PIL import Image

    with Image.open(path) as im:
        return tfm(im.convert("RGB"))


class PhotoDataset:
    def __init__(self, items: Sequence[Item], tfm):
        self.items = items
        self.tfm = tfm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return load_image(path, self.tfm), label


def score(y_true: Sequence[int], y_pred: Sequence[int]) -> Tuple[float, float]:
    from sklearn.metrics import accuracy_score, f1_score

    return float(accuracy_score(y_true, y_pred)), float(f1_score(y_true, y_pred, average="macro"))


def predict_torch(model, items: Sequence[Item], tfm, args, device: str) -> List[int]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(PhotoDataset(items, tfm), batch_size=args.batch_size, num_workers=args.workers)
    model.eval()
    preds: List[int] = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.extend(model(xb.to(device)).argmax(dim=1).cpu().tolist())
    return preds


def run_fingerprint(args, train_items: Sequence[Item], val_items: Sequence[Item]) -> str:
    """Identifies the data and settings of a run, so old checkpoints are never mixed in."""
    settings = [SPECIES_SPECS, args.epochs, args.batch_size, args.lr, args.seed, INPUT_SIZE]
    files = [[p.name for p, _ in train_items], [p.name for p, _ in val_items]]
    return hashlib.sha256(json.dumps([settings, files]).encode()).hexdigest()[:16]


def train_architecture(arch: str, train_items, val_items, args, device: str, fingerprint: str):
    """Returns (model with the best-epoch weights, its macro-F1 on val)."""
    import timm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    num_classes = len(SPECIES_SPECS)
    ckpt_path = args.out_dir / "checkpoints" / f"{arch}.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if ckpt["fingerprint"] == fingerprint:
            print(f"  [{arch}] already trained with these settings, loading {ckpt_path}")
            model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
            model.load_state_dict(ckpt["state_dict"])
            return model.to(device), ckpt["val_macro_f1"]

    train_tfm, eval_tfm = make_transforms()
    loader = DataLoader(
        PhotoDataset(train_items, train_tfm), batch_size=args.batch_size, shuffle=True, num_workers=args.workers
    )
    model = timm.create_model(arch, pretrained=True, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    y_val = [y for _, y in val_items]
    best_f1, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc, val_f1 = score(y_val, predict_torch(model, val_items, eval_tfm, args, device))
        print(f"  [{arch}] epoch {epoch}/{args.epochs} | val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"fingerprint": fingerprint, "state_dict": best_state, "val_macro_f1": best_f1}, ckpt_path)
    model.load_state_dict(best_state)
    return model, best_f1


def export_fp32(model, out_path: Path) -> None:
    import torch

    torch.onnx.export(
        model.cpu().eval(),
        torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE),
        str(out_path),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        # The newer exporter (default since PyTorch 2.9) needs the extra package onnxscript
        # and puts the weights in a second file, which would make the FP32 size below wrong.
        dynamo=False,
    )


def predict_onnx(onnx_path: Path, items: Sequence[Item], tfm):
    """Runs photos one by one, as the web app does. Returns (probabilities, median ms)."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits, times_ms = [], []
    for path, _ in items:
        x = load_image(path, tfm).unsqueeze(0).numpy()
        t0 = time.perf_counter()
        logits.append(sess.run(None, {"input": x})[0][0])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    z = np.stack(logits)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True), float(np.median(times_ms))


def quantize_weights(fp32_path: Path, out_path: Path, train_items, tfm) -> None:
    """Stores the weights as INT8, with one scale per channel. The calculation stays in float."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(fp32_path)
    graph = model.graph
    initializers = {i.name: i for i in graph.initializer}
    for node in [n for n in graph.node if n.op_type in ("Conv", "Gemm")]:
        name = node.input[1]
        w = numpy_helper.to_array(initializers[name])
        scale = np.maximum(np.abs(w).reshape(len(w), -1).max(axis=1), 1e-12) / 127
        q = np.rint(w / scale.reshape(-1, *[1] * (w.ndim - 1))).astype(np.int8)
        graph.initializer.remove(initializers[name])
        graph.initializer.append(numpy_helper.from_array(q, f"{name}_int8"))
        graph.initializer.append(numpy_helper.from_array(scale, f"{name}_scale"))
        graph.node.insert(0, helper.make_node("DequantizeLinear", [f"{name}_int8", f"{name}_scale"], [name], axis=0))
    onnx.checker.check_model(model)
    onnx.save(model, out_path)


def quantize_everything(fp32_path: Path, out_path: Path, train_items, tfm) -> None:
    """Static INT8 for weights and activations, so the calculation is done in INT8 too."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    # The value ranges must be measured on every class, so take the same number from each.
    per_class: Dict[int, List[Path]] = defaultdict(list)
    for path, label in train_items:
        per_class[label].append(path)
    photos = iter([p for paths in per_class.values() for p in paths[:20]])

    class Reader(CalibrationDataReader):
        def get_next(self):
            path = next(photos, None)
            return None if path is None else {"input": load_image(path, tfm).unsqueeze(0).numpy()}

    quantize_static(
        model_input=str(fp32_path),
        model_output=str(out_path),
        calibration_data_reader=Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )


# Both are about 4 times smaller than FP32. Full INT8 can also be faster, but small networks with
# squeeze-and-excite blocks and hard-swish often lose most of their accuracy that way: in a trial
# run MobileNetV3-Small went from 77% to 11%. So both are made, and val decides which one is used.
INT8_VARIANTS = {
    "int8_weights": ("INT8 weights, float activations", quantize_weights),
    "int8_full": ("INT8 weights and activations", quantize_everything),
}


def save_confusion_matrix(y_true, y_pred, labels: List[str], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(9, 7.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        display_labels=labels,
        cmap="Greens",
        xticks_rotation=35,
        colorbar=False,
        ax=ax,
    )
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
    parser.add_argument("--archs", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2, help="image-loading processes")
    args = parser.parse_args()

    import torch
    from sklearn.metrics import precision_recall_fscore_support

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        download_inaturalist_dataset(args.data_dir, images_per_class=args.images_per_class)

    print("Dataset split (photos by one observer never cross splits):")
    train_items, val_items, test_items, labels = build_splits(args.data_dir, seed=args.seed)
    y_test = [y for _, y in test_items]
    _, eval_tfm = make_transforms()
    fingerprint = run_fingerprint(args, train_items, val_items)

    rows = []
    best_arch, best_model, best_val_f1 = "", None, -1.0
    for arch in args.archs:
        print(f"\n=== Training {arch} ===")
        model, val_f1 = train_architecture(arch, train_items, val_items, args, device, fingerprint)
        test_acc, test_f1 = score(y_test, predict_torch(model, test_items, eval_tfm, args, device))
        rows.append(
            {
                "architecture": arch,
                "precision": "pytorch_fp32",
                "val_macro_f1": round(val_f1, 4),
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
            }
        )
        # Chosen on val. Choosing on test would make the reported test score too high.
        if val_f1 > best_val_f1:
            best_arch, best_model, best_val_f1 = arch, model, val_f1

    print(f"\n=== Exporting & quantizing {best_arch} (best macro-F1 on val) ===")
    fp32_path = args.out_dir / "model_fp32.onnx"
    int8_path = args.out_dir / "model_int8.onnx"
    export_fp32(best_model, fp32_path)

    y_val = [y for _, y in val_items]
    results = {}
    best_int8, best_int8_f1, int8_probs = "", -1.0, None
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("fp32", *INT8_VARIANTS):
            path = fp32_path
            if name in INT8_VARIANTS:
                path = Path(tmp) / f"{name}.onnx"
                INT8_VARIANTS[name][1](fp32_path, path, train_items, eval_tfm)
            val_probs, _ = predict_onnx(path, val_items, eval_tfm)
            probs, median_ms = predict_onnx(path, test_items, eval_tfm)
            acc, f1 = score(y_test, probs.argmax(axis=1))
            results[name] = {
                "val_macro_f1": round(score(y_val, val_probs.argmax(axis=1))[1], 4),
                "test_accuracy": round(acc, 4),
                "test_macro_f1": round(f1, 4),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "cpu_median_ms": round(median_ms, 2),
            }
            rows.append({"architecture": best_arch, "precision": f"onnx_{name}", **results[name]})
            print(f"  {name:12} " + " ".join(f"{k}={v}" for k, v in results[name].items()), flush=True)

            if name in INT8_VARIANTS and results[name]["val_macro_f1"] > best_int8_f1:
                best_int8, best_int8_f1, int8_probs = name, results[name]["val_macro_f1"], probs
                shutil.copyfile(path, int8_path)

    benchmark: Dict[str, object] = {}
    for prefix, name in (("fp32", "fp32"), ("int8", best_int8)):
        benchmark.update(
            {
                f"{prefix}Accuracy": results[name]["test_accuracy"],
                f"{prefix}MacroF1": results[name]["test_macro_f1"],
                f"{prefix}SizeMb": results[name]["size_mb"],
                f"{prefix}CpuMedianMs": results[name]["cpu_median_ms"],
            }
        )

    # The web app answers "uncertain" below the threshold, so also report how often it does
    # answer and how often those answers are right.
    y_pred = int8_probs.argmax(axis=1)
    answered = int8_probs.max(axis=1) >= CONFIDENCE_THRESHOLD
    correct = y_pred == y_test
    benchmark["answeredShare"] = round(float(answered.mean()), 4)
    benchmark["answeredAccuracy"] = round(float(correct[answered].mean()), 4) if answered.any() else None
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(len(labels))), zero_division=0
    )
    benchmark["perClass"] = {
        label: {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "testImages": int(support[i]),
        }
        for i, label in enumerate(labels)
    }

    with (args.out_dir / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "architecture",
                "precision",
                "val_macro_f1",
                "test_accuracy",
                "test_macro_f1",
                "size_mb",
                "cpu_median_ms",
            ],
            restval="",
        )
        writer.writeheader()
        writer.writerows(rows)
    save_confusion_matrix(y_test, y_pred, labels, args.out_dir / "confusion_matrix.png")
    with (args.out_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true", "predicted", "confidence", "file", "observation"])
        for (path, y), pred, confidence in zip(test_items, y_pred, int8_probs.max(axis=1)):
            url = f"https://www.inaturalist.org/observations/{path.stem.split('_')[0]}"
            writer.writerow([labels[y], labels[pred], round(float(confidence), 4), path.name, url])

    meta = {
        "modelName": f"EcoWatch-{best_arch}-INT8",
        # The web app refuses a model that does not match this checksum, so a new label
        # list can never be used with an old model file (or the other way round).
        "modelSha256": hashlib.sha256(int8_path.read_bytes()).hexdigest(),
        "architecture": best_arch,
        "quantization": INT8_VARIANTS[best_int8][0],
        "inputSize": INPUT_SIZE,
        "labels": labels,
        "confidenceThreshold": CONFIDENCE_THRESHOLD,
        "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasetSplit": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "benchmark": benchmark,
    }
    (args.out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for row in rows:
        print("  " + " | ".join(f"{k}={v}" for k, v in row.items()))
    print("\nDone! Copy artifacts/model_int8.onnx and artifacts/model_meta.json into web/models/")


if __name__ == "__main__":
    main()
