from pathlib import Path

import nibabel as nib
import numpy as np


SUBJECTS = ("subj01", "subj02", "subj05", "subj07")
CATEGORIES = ("floc-bodies", "floc-faces", "floc-places")
NSD_ROOT = Path("/u/fdammeier/data/NeuroFlow/nsddata")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPOSITORY_ROOT / "thesis/tables" / "roi_sizes_across_subjects.tex"


def read_labels(category):
    ctab_path = (
        NSD_ROOT
        / "freesurfer"
        / "subj01"
        / "label"
        / f"{category}.mgz.ctab"
    )
    labels = {}
    with ctab_path.open() as ctab:
        for line in ctab:
            parts = line.split()
            if len(parts) == 2:
                roi_id, roi_name = parts
                labels[int(roi_id)] = roi_name
    return {roi_id: name for roi_id, name in labels.items() if roi_id != 0}


def count_voxels(subject, category, labels):
    roi_dir = NSD_ROOT / "ppdata" / subject / "func1pt8mm" / "roi"
    nsd_img = nib.load(str(roi_dir / "nsdgeneral.nii.gz"))
    nsd_mask = np.asanyarray(nsd_img.dataobj) == 1
    denominator = int(np.count_nonzero(nsd_mask))

    roi_img = nib.load(str(roi_dir / f"{category}.nii.gz"))
    roi_mask = np.asanyarray(roi_img.dataobj)
    if roi_mask.shape != nsd_mask.shape or not np.allclose(
        roi_img.affine, nsd_img.affine
    ):
        raise ValueError(f"{subject} {category} mask does not match nsdgeneral grid")
    if denominator == 0:
        raise ValueError(f"{subject} has an empty nsdgeneral mask")

    counts = {
        name: int(np.count_nonzero((roi_mask == roi_id) & nsd_mask))
        for roi_id, name in labels.items()
    }
    return denominator, counts


def format_value(count, denominator):
    percentage = 100 * count / denominator
    return rf"\num{{{count}}} [\num{{{percentage:.1f}}}\%]"


def render_table():
    label_maps = {category: read_labels(category) for category in CATEGORIES}
    subject_data = {}
    for subject in SUBJECTS:
        subject_data[subject] = {}
        for category in CATEGORIES:
            denominator, counts = count_voxels(
                subject, category, label_maps[category]
            )
            subject_data[subject][category] = (denominator, counts)

    lines = [
        r"\documentclass{article}",
        "",
        r"\usepackage{booktabs}",
        r"\usepackage{siunitx}",
        "",
        r"\sisetup{",
        r"  group-separator = {,},",
        r"  group-minimum-digits = 4,",
        r"  output-decimal-marker = {.}",
        r"}",
        "",
        r"\begin{document}",
        "",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{ROI voxel counts within each subject's \texttt{nsdgeneral} mask. Percentages in brackets are relative to the mask size.}",
        r"  \label{tab:roi-sizes-across-subjects}",
        r"  \begin{tabular}{lrrrr}",
        r"    \toprule",
        "    ROI & Subj01 & Subj02 & Subj05 & Subj07 \\\\",
        r"    \midrule",
    ]

    for category in CATEGORIES:
        group_name = category.removeprefix("floc-").capitalize()
        lines.append(rf"    \multicolumn{{5}}{{l}}{{\textbf{{{group_name}}}}} \\")
        labels = label_maps[category]
        for roi_id, roi_name in labels.items():
            cells = [
                format_value(
                    subject_data[subject][category][1][roi_name],
                    subject_data[subject][category][0],
                )
                for subject in SUBJECTS
            ]
            lines.append(f"    {roi_name} & " + " & ".join(cells) + r" \\")

        cells = []
        for subject in SUBJECTS:
            denominator, counts = subject_data[subject][category]
            group_count = sum(counts.values())
            cells.append(format_value(group_count, denominator))
        lines.append(
            rf"    \textbf{{{group_name} sum}} & "
            + " & ".join(cells)
            + r" \\"
        )
        if category != CATEGORIES[-1]:
            lines.append(r"    \midrule")

    nsdgeneral_cells = [
        format_value(
            subject_data[subject][CATEGORIES[0]][0],
            subject_data[subject][CATEGORIES[0]][0],
        )
        for subject in SUBJECTS
    ]
    lines.extend(
        [
            r"    \midrule",
            r"    \textbf{nsdgeneral} & " + " & ".join(nsdgeneral_cells) + r" \\",
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
            "",
            r"\end{document}",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    OUTPUT_PATH.write_text(render_table())
    print(f"Wrote {OUTPUT_PATH}")
