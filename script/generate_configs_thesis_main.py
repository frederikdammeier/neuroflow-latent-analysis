"""Generate configuration files for the thesis main rise experiment."""

from inference_utils import Config
import yaml
import numpy as np
import dacite
import os

CONFIG_PATH = "/u/fdammeier/repositories/NeuroFlow/configs/rise_attribution.yaml"
ORDER_PATH = "/u/fdammeier/repositories/NeuroFlow/sample_data/rise/target_orderings"
OUTPUT_PATH = "/u/fdammeier/repositories/NeuroFlow/configs/rise_thesis_main"

SUBJECTS = [1, 2, 5, 7]
ROIS = ["eba", "fba", "ofa", "ffa", "ppa", "opa"]
N_IMAGES = 20

def main():
    with open(CONFIG_PATH, "r") as f:
        config_dict = yaml.safe_load(f)

    config = dacite.from_dict(data_class=Config, data=config_dict)
    config.seed = 111111

    for subject in SUBJECTS:
        config.neurovae.checkpoint_path = f"/u/fdammeier/checkpoints/train_logs/neurovae-nsd-s{subject}-bs64-d1664-zscore-v10-cycle-proj/last.pth"
        config.neurovae.config_path = f"/u/fdammeier/repositories/NeuroFlow/configs/neurovae/neurovae_subj{subject}.yaml"
        config.xfm.checkpoint_path = f"/u/fdammeier/checkpoints/train_logs/fm-s{subject}-d12-h13-bs24-v-cos-uni-d1664-zscore-v10-cycle-reverse-proj/last.pt"

        for roi in ROIS:
            config.xai.roi_mask_dir = f"/u/fdammeier/repositories/NeuroFlow/sample_data/rise/2d_masks/subject_{subject}/mask_{roi}.pt"
            config.xai.baseline_dir = f"/u/fdammeier/repositories/NeuroFlow/sample_data/rise/target_orderings/subj0{subject}/{roi}_order.npy"

            # Load roi-specific image ordering
            order_path = os.path.join(ORDER_PATH, f"subj0{subject}", f"{roi}_order.npy")
            image_order = np.load(order_path)
            images = image_order[:N_IMAGES]

            output_dir = os.path.join(OUTPUT_PATH, f"subj0{subject}", roi)
            os.makedirs(output_dir, exist_ok=True)

            for i, image in enumerate(images):
                config.name = f"rise_subj0{subject}_{roi}_{image}"
                config.notes = f"Subject: {subject}, ROI: {roi}, Image: {image}"
                config.image_path = f"/u/fdammeier/data/NeuroFlow/nsd/subj01/test_img/{image}.png"

                config.save(os.path.join(output_dir, f"{i}.yaml"))

if __name__ == "__main__":
    main()