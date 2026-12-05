#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import yaml

SPLIT_NAMES = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}

def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link to save disk space; fall back to copying."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def find_split_jsons(root: Path) -> dict[str, Path]:
    found = {}
    for js in root.rglob("*.json"):
        split = SPLIT_NAMES.get(js.parent.name.lower())
        if split and "annotation" in js.name.lower():
            found[split] = js
    if "train" not in found:
        raise SystemExit(f"No train/_annotations.coco.json found under {root}")
    return found


def build_class_list(jsons: dict[str, Path]) -> tuple[list[str], dict[int, int]]:
    names, used = {}, set()
    for js in jsons.values():
        data = json.loads(js.read_text())
        for c in data["categories"]:
            names[c["id"]] = c["name"]
        used.update(a["category_id"] for a in data["annotations"])
    kept = sorted(used)
    coco_to_yolo = {cid: i for i, cid in enumerate(kept)}
    dropped = [names[c] for c in names if c not in used]
    if dropped:
        print(f"Ignoring unused categories: {dropped}")
    return [names[c] for c in kept], coco_to_yolo


def convert_split(js: Path, out_split: Path, coco_to_yolo: dict[int, int]) -> Counter:
    data = json.loads(js.read_text())
    img_dir, lbl_dir = out_split / "images", out_split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    anns_by_img: dict[int, list] = {}
    for a in data["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    counts = Counter()
    for img in data["images"]:
        src = js.parent / img["file_name"]
        if not src.exists():
            print(f"  missing image, skipped: {src}")
            continue
        W, H = img["width"], img["height"]
        dst = img_dir / Path(img["file_name"]).name
        link_or_copy(src, dst)

        lines = []
        for a in anns_by_img.get(img["id"], []):
            x, y, w, h = a["bbox"]
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            if x1 <= x0 or y1 <= y0:
                continue
            cls = coco_to_yolo[a["category_id"]]
            cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
            bw, bh = (x1 - x0) / W, (y1 - y0) / H
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            counts[cls] += 1
        (lbl_dir / f"{dst.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts["images"] += 1
    return counts


def prepare_dataset(zip_path: Path, work_dir: Path) -> Path:
    raw = work_dir / "coco_raw"
    yolo = work_dir / "yolo"
    data_yaml = yolo / "data.yaml"
    if data_yaml.exists():
        print(f"Using already converted dataset: {data_yaml}")
        return data_yaml

    print(f"Unzipping {zip_path} ...")
    shutil.rmtree(raw, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw)

    jsons = find_split_jsons(raw)
    classes, coco_to_yolo = build_class_list(jsons)
    print(f"Classes: {classes}")

    for split, js in jsons.items():
        c = convert_split(js, yolo / split, coco_to_yolo)
        per_cls = ", ".join(f"{classes[i]}={c[i]}" for i in range(len(classes)))
        print(f"  {split}: {c['images']} images | {per_cls}")

    cfg = {
        "path": str(yolo.resolve()),
        "train": "train/images",
        "val": "valid/images" if "valid" in jsons else "train/images",
        "names": {i: n for i, n in enumerate(classes)},
    }
    if "test" in jsons:
        cfg["test"] = "test/images"
    if "valid" not in jsons:
        print("WARNING: no valid split; validating on train (scores will look too good).")
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {data_yaml}")
    return data_yaml

def train(args, data_yaml: Path) -> None:
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU found, training on CPU will be very slow.")
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch, 
        device=device,
        workers=args.workers,
        patience=25,        
        cos_lr=True,
        close_mosaic=10,       
        project=args.project,
        name=args.name,
        plots=True,
    )

    best = Path(model.trainer.best)
    print(f"\nBest weights: {best}")

    best_model = YOLO(best)
    cfg = yaml.safe_load(data_yaml.read_text())
    split = "test" if "test" in cfg else "val"
    m = best_model.val(data=str(data_yaml), split=split, imgsz=args.imgsz, device=device)
    print(f"\n{split} results: mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")
    for i, name in cfg["names"].items():
        print(f"  {name:<12} mAP50-95={m.box.maps[i]:.3f}")

    if args.export:
        best_model.export(format=args.export, half=(args.export == "engine"),
                          imgsz=args.imgsz, device=device)


if __name__ == "__main__": 
    ap = argparse.ArgumentParser(description="Train YOLO26 on a Roboflow COCO export")
    ap.add_argument("--zip", type=Path, required=True, help="Roboflow COCO .zip export")
    ap.add_argument("--work-dir", type=Path, default=Path("dataset"))
    ap.add_argument("--model", default="yolo26m.pt",
                    help="yolo26n/s/m/l/x.pt (m is a good fit for an 8 GB RTX 5050)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=float, default=8,
                    help="batch size, -1 for auto, or 0.7 to use ~70%% of GPU memory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", default="basketball")
    ap.add_argument("--name", default="yolo26")
    ap.add_argument("--export", choices=["onnx", "engine"], default=None)
    ap.add_argument("--prepare-only", action="store_true",
                    help="convert the dataset and stop (no training)")
    args = ap.parse_args()
    if args.batch.is_integer():
        args.batch = int(args.batch)

    data_yaml = prepare_dataset(args.zip, args.work_dir)
    if not args.prepare_only:
        train(args, data_yaml)