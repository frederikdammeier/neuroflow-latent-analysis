"""Transform COCO 2017 instance annotations to the NSD 425x425 cropped image geometry.

NSD images are COCO images that were cropped to a square (along the longer axis only)
and then resized to 425x425. This script reproduces that geometry for the annotations of
the 1000 shared test images and writes a new COCO-style json file whose images are
the files `<index>.png` (0..999) in the test image folder.

Geometry (NSD `cropBox` = (top, bottom, left, right), fractions of the image size
removed from each side):
    x0 = round(left * W),  x1 = W - round(right * W)
    y0 = round(top * H),   y1 = H - round(bottom * H)

Each instance (polygon or RLE) is rasterised with pycocotools, cropped, resized to
425x425 with nearest neighbour sampling and stored as a compressed RLE mask.

Usage:
    python transform_coco_annotations.py
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

OUT_SIZE = 425


def crop_window(width, height, crop_box):
    """Return integer crop window (x0, y0, x1, y1) in original pixel coordinates."""
    top, bottom, left, right = crop_box
    x0, x1 = int(round(left * width)), width - int(round(right * width))
    y0, y1 = int(round(top * height)), height - int(round(bottom * height))
    return x0, y0, x1, y1


def ann_to_mask(ann, height, width):
    """Rasterise a COCO annotation (polygons or RLE) to a (h, w) uint8 mask."""
    seg = ann["segmentation"]
    if isinstance(seg, list):
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, height, width))
    elif isinstance(seg["counts"], list):
        rle = mask_utils.frPyObjects(seg, height, width)
    else:
        rle = seg
    return mask_utils.decode(rle)


def crop_resize_mask(mask, window, out_size):
    """Crop a mask to `window` and resize to out_size x out_size (nearest neighbour)."""
    x0, y0, x1, y1 = window
    crop = mask[y0:y1, x0:x1]
    # Sample the source pixel at each output pixel centre.
    rows = np.minimum(((np.arange(out_size) + 0.5) * crop.shape[0] / out_size).astype(int), crop.shape[0] - 1)
    cols = np.minimum(((np.arange(out_size) + 0.5) * crop.shape[1] / out_size).astype(int), crop.shape[1] - 1)
    return crop[np.ix_(rows, cols)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ordering", default="/u/fdammeier/repositories/NeuroFlow/sample_data/shared1000_nsd_id_ordering.pkl")
    ap.add_argument("--stim_info", default="/u/fdammeier/data/NeuroFlow/nsddata/experiments/nsd/nsd_stim_info_merged.pkl")
    ap.add_argument("--coco_ann", default="/u/fdammeier/data/COCO/annotations/instances_train2017.json")
    ap.add_argument("--output", default="/u/fdammeier/data/NeuroFlow/nsd/subj01/test_instances_425.json")
    ap.add_argument("--size", type=int, default=OUT_SIZE)
    args = ap.parse_args()

    with open(args.ordering, "rb") as f:
        nsd_ids_1based = [int(i) for i in pickle.load(f)]
    stim = pd.read_pickle(args.stim_info).set_index("nsdId")

    # coco id -> (target index, 0-based nsd id, crop box)
    targets = {}
    for idx, nsd_id in enumerate(nsd_ids_1based):
        row = stim.loc[nsd_id - 1]  # ordering is 1-indexed, nsdId is 0-indexed
        assert row["cocoSplit"] == "train2017", f"image {idx} not in train2017"
        targets[int(row["cocoId"])] = (idx, nsd_id - 1, tuple(float(v) for v in row["cropBox"]))

    with open(args.coco_ann) as f:
        coco = json.load(f)

    images, geometry = [], {}
    for img in coco["images"]:
        if img["id"] not in targets:
            continue
        idx, nsd_id, box = targets[img["id"]]
        window = crop_window(img["width"], img["height"], box)
        assert abs((window[2] - window[0]) - (window[3] - window[1])) <= 1, f"crop of image {idx} not square: {window}"
        geometry[img["id"]] = (window, img["height"], img["width"])
        images.append({
            "id": idx, "file_name": f"{idx}.png", "width": args.size, "height": args.size,
            "coco_id": img["id"], "nsd_id": nsd_id, "crop_window": list(window),
            "original_size": [img["width"], img["height"]],
        })
    assert len(images) == len(targets), "some target COCO images were not found"
    images.sort(key=lambda d: d["id"])

    annotations = []
    for ann in coco["annotations"]:
        if ann["image_id"] not in targets:
            continue
        window, h, w = geometry[ann["image_id"]]
        mask = crop_resize_mask(ann_to_mask(ann, h, w), window, args.size)
        if not mask.any():  # instance lies entirely outside the crop
            continue
        rle = mask_utils.encode(np.asfortranarray(mask))
        rle["counts"] = rle["counts"].decode("ascii")
        annotations.append({
            "id": ann["id"], "image_id": targets[ann["image_id"]][0], "category_id": ann["category_id"],
            "iscrowd": ann["iscrowd"], "segmentation": rle,
            "area": float(mask_utils.area(rle)), "bbox": [float(v) for v in mask_utils.toBbox(rle)],
        })

    out = {"info": {"description": "COCO train2017 instances transformed to NSD 425x425 crops"},
           "images": images, "annotations": annotations, "categories": coco["categories"]}
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"Wrote {len(images)} images, {len(annotations)} annotations to {args.output}")


if __name__ == "__main__":
    main()
