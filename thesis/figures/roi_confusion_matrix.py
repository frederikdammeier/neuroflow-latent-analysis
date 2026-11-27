"""Pairwise ROI intersection-over-reference matrices within the nsdgeneral mask.

Default mode writes one 2x2 figure with all subjects; --separate writes one
figure per subject. Figures are vector PDFs sized for a LaTeX text block.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


SUBJECTS = ("subj01", "subj02", "subj05", "subj07")
CATEGORIES = ("floc-bodies", "floc-faces", "floc-places")
NSD_ROOT = Path("/u/fdammeier/data/NeuroFlow/nsddata")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPOSITORY_ROOT / "thesis/figures"
TEXT_WIDTH_IN = 6.3  # approximate \textwidth of a 11/12pt article page
CMAP = "viridis"
MERGE_GROUPS = {"FBA": ("FBA-1", "FBA-2"), "FFA": ("FFA-1", "FFA-2")}

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    }
)


def read_labels(category):
    ctab_path = NSD_ROOT / "freesurfer" / "subj01" / "label" / f"{category}.mgz.ctab"
    labels = {}
    with ctab_path.open() as ctab:
        for line in ctab:
            parts = line.split()
            if len(parts) == 2 and int(parts[0]) != 0:
                labels[int(parts[0])] = parts[1]
    return labels


def load_roi_masks(subject, label_maps):
    """Return nsdgeneral-restricted boolean masks keyed by (ROI name)."""
    roi_dir = NSD_ROOT / "ppdata" / subject / "func1pt8mm" / "roi"
    nsd_img = nib.load(str(roi_dir / "nsdgeneral.nii.gz"))
    nsd_mask = np.asanyarray(nsd_img.dataobj) == 1

    masks = {}
    for category in CATEGORIES:
        roi_img = nib.load(str(roi_dir / f"{category}.nii.gz"))
        data = np.asanyarray(roi_img.dataobj)
        if data.shape != nsd_mask.shape or not np.allclose(
            roi_img.affine, nsd_img.affine
        ):
            raise ValueError(f"{subject} {category} does not match nsdgeneral grid")
        for roi_id, name in label_maps[category].items():
            masks[name] = (data == roi_id) & nsd_mask
    return masks


def merge_rois(masks, names):
    """Replace each group of sub-ROIs by their union, keeping ROI order."""
    merged_names = []
    merged_masks = {}
    for name in names:
        group = next((g for g, members in MERGE_GROUPS.items() if name in members), None)
        if group is None:
            merged_names.append(name)
            merged_masks[name] = masks[name]
        elif group not in merged_masks:
            merged_names.append(group)
            merged_masks[group] = np.logical_or.reduce(
                [masks[m] for m in MERGE_GROUPS[group] if m in masks]
            )
    return merged_masks, merged_names


def intersection_over_reference_matrix(masks, names):
    n = len(names)
    flat = np.stack([masks[name].ravel() for name in names]).astype(np.float64)
    intersection = flat @ flat.T
    reference_sizes = np.diag(intersection)
    return np.divide(
        intersection,
        reference_sizes[:, None],
        out=np.zeros((n, n)),
        where=reference_sizes[:, None] > 0,
    )


def draw_matrix(ax, matrix, names, title, show_ylabels=True):
    image = ax.imshow(matrix, cmap=CMAP, vmin=0.0, vmax=1.0)
    ticks = np.arange(len(names))
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, rotation=90)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names if show_ylabels else [])
    # ax.set_xlabel("Compared ROI")
    # if show_ylabels:
    #     ax.set_ylabel("Reference ROI")
    ax.tick_params(length=2)
    ax.set_title(title, fontsize=9)
    ax.set_xticks(ticks - 0.5, minor=True)
    ax.set_yticks(ticks - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    font_size = max(3.5, min(6.5, 90 / len(names)))
    for i in range(len(names)):
        for j in range(len(names)):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=font_size,
                color="black" if value > 0.6 else "white",
            )
    return image


def save(fig, name, formats):
    for fmt in formats:
        path = OUTPUT_DIR / f"{name}.{fmt}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02, dpi=300)
        print(f"Wrote {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--separate",
        action="store_true",
        help="write one figure per subject instead of a combined 2x2 figure",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["pdf"],
        help="output file formats (default: pdf)",
    )
    parser.add_argument(
        "--merge-subregions",
        action="store_true",
        help="combine FBA-1/FBA-2 into FBA and FFA-1/FFA-2 into FFA",
    )
    args = parser.parse_args()

    label_maps = {category: read_labels(category) for category in CATEGORIES}
    masks = {s: load_roi_masks(s, label_maps) for s in SUBJECTS}
    all_names = [n for c in CATEGORIES for n in label_maps[c].values()]
    names = [n for n in all_names if any(masks[s][n].any() for s in SUBJECTS)]
    if args.merge_subregions:
        merged = {s: merge_rois(masks[s], names) for s in SUBJECTS}
        masks = {s: merged[s][0] for s in SUBJECTS}
        names = merged[SUBJECTS[0]][1]
    suffix = "_merged" if args.merge_subregions else ""
    matrices = {
        s: intersection_over_reference_matrix(masks[s], names) for s in SUBJECTS
    }

    if args.separate:
        side = TEXT_WIDTH_IN * 0.7
        for subject in SUBJECTS:
            fig, ax = plt.subplots(figsize=(side, side), layout="constrained")
            image = draw_matrix(ax, matrices[subject], names, subject.capitalize())
            fig.colorbar(
                image, ax=ax, fraction=0.046, pad=0.03, label="Intersection / reference"
            )
            save(fig, f"roi_confusion_matrix{suffix}_{subject}", args.formats)
    else:
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.95),
            layout="constrained",
        )
        for ax, subject in zip(axes.ravel(), SUBJECTS):
            image = draw_matrix(ax, matrices[subject], names, subject.capitalize())
        fig.colorbar(
            image, ax=axes, fraction=0.03, pad=0.02, label="Intersection / reference"
        )
        save(fig, f"roi_confusion_matrix{suffix}", args.formats)


if __name__ == "__main__":
    main()
