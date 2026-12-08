#  SETTINGS
# ============================================================
MODEL      = "yolo26m.pt"  
EPOCHS     = 100
IMG_SIZE   = 640      
BATCH = 0.80 
WORKERS    = 4       
PATIENCE   = 30         
RUN_NAME   = "basketball"

ZIP_PATH   = "dataset/Basketball Players.v3i.coco.zip"
WORK_DIR   = "dataset/yolo_format"  
# ============================================================

import json, shutil, zipfile
from pathlib import Path
from ultralytics import YOLO
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ZIP_PATH = BASE_DIR / "dataset" / "Basketball Players.v3i.coco.zip"
WORK_DIR = BASE_DIR / "YOLO NBA"   


def coco_to_yolo(zip_path, work_dir):
    work_dir = Path(work_dir)
    raw_dir = work_dir / "raw"
    if not raw_dir.exists():
        print("Unzipping...")
        zipfile.ZipFile(zip_path).extractall(raw_dir)

    jsons = {p.parent.name: p for p in raw_dir.rglob("_annotations.coco.json")}


    used_ids = set()
    for p in jsons.values():
        used_ids |= {a["category_id"] for a in json.load(open(p))["annotations"]}
    cats = sorted((c for c in json.load(open(next(iter(jsons.values()))))["categories"]
                   if c["id"] in used_ids), key=lambda c: c["id"])
    id_map = {c["id"]: i for i, c in enumerate(cats)}
    names = [c["name"] for c in cats]

    for split, json_path in jsons.items():
        data = json.load(open(json_path))
        img_out = work_dir / split / "images"
        lbl_out = work_dir / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        anns = {}
        for a in data["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)

        for img in data["images"]:
            src = json_path.parent / img["file_name"]
            shutil.copy(src, img_out / src.name)
            W, H = img["width"], img["height"]
            lines = []
            for a in anns.get(img["id"], []):
                if a["category_id"] not in id_map:
                    continue
                x, y, w, h = a["bbox"]
                cx = min(max((x + w / 2) / W, 0), 1)
                cy = min(max((y + h / 2) / H, 0), 1)
                lines.append(f"{id_map[a['category_id']]} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
            (lbl_out / (src.stem + ".txt")).write_text("\n".join(lines))
        print(f"{split}: {len(data['images'])} images")

    yaml_path = work_dir / "data.yaml"
    val = "valid" if "valid" in jsons else "test"
    yaml_path.write_text(
        f"path: {work_dir.resolve().as_posix()}\n"
        f"train: train/images\n"
        f"val: {val}/images\n"
        + (f"test: test/images\n" if "test" in jsons else "")
        + f"names: {names}\n"
    )
    print("Classes:", names)
    return yaml_path


if __name__ == "__main__":
    data_yaml = coco_to_yolo(ZIP_PATH, WORK_DIR)
    model = YOLO(MODEL)
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        workers=WORKERS,
        patience=PATIENCE,
        device=0,    
        name=RUN_NAME,
    )
