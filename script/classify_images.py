import shutil
import pickle
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import fcos_resnet50_fpn, FCOS_ResNet50_FPN_Weights

# Hardcoded inputs
SOURCE_DIR = Path("/u/fdammeier/data/NeuroFlow/nsd/subj01/test_img/")
OUTPUT_DIR = Path("/u/fdammeier/repositories/NeuroFlow/sample_data/classified2")
TARGET_LABEL = "person"  # COCO category name (case-insensitive) or class index as int

# Minimum detection score for the target class; None uses the model's default threshold
MIN_CONFIDENCE = 0.75

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
BATCH_SIZE = 16


def resolve_target_index(label, categories):
    if isinstance(label, int):
        return label
    lowered = [c.lower() for c in categories]
    if label.lower() not in lowered:
        raise ValueError(f"Unknown label '{label}'")
    return lowered.index(label.lower())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = FCOS_ResNet50_FPN_Weights.COCO_V1
    kwargs = {} if MIN_CONFIDENCE is None else {"score_thresh": MIN_CONFIDENCE}
    model = fcos_resnet50_fpn(weights=weights, **kwargs).eval().to(device)
    preprocess = weights.transforms()
    target_idx = resolve_target_index(TARGET_LABEL, weights.meta["categories"])

    hit_dir = OUTPUT_DIR / "target"
    miss_dir = OUTPUT_DIR / "other"
    hit_dir.mkdir(parents=True, exist_ok=True)
    miss_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in SOURCE_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    n_hit = 0
    hit_ids = []
    miss_ids = []
    for i in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[i : i + BATCH_SIZE]
        batch = [preprocess(Image.open(p).convert("RGB")).to(device) for p in batch_paths]
        with torch.no_grad():
            detections = model(batch)

        for path, det in zip(batch_paths, detections):
            is_target = bool((det["labels"] == target_idx).any())
            shutil.copy2(path, (hit_dir if is_target else miss_dir) / path.name)
            n_hit += is_target
            if is_target:
                hit_ids.append(int(path.name.split('.')[0]))
            else:
                miss_ids.append(int(path.name.split('.')[0]))

    print(f"{n_hit}/{len(paths)} images contain '{TARGET_LABEL}' -> {OUTPUT_DIR}")
    with open(OUTPUT_DIR / "hit_ids.pkl", "wb") as f:
        pickle.dump(hit_ids, f)
    with open(OUTPUT_DIR / "miss_ids.pkl", "wb") as f:
        pickle.dump(miss_ids, f)
    print(f"Miss IDs: {miss_ids}")

if __name__ == "__main__":
    main()
