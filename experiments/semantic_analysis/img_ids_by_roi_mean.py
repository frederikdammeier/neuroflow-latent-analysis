# This script sorts the NSD test set images by the mean fMRI reconstruction response
# across rois and subjects nd saves them to a target location as txt and pkl for use in 
# RISE experiments.
import torch
import numpy as np
import os

MASK_DIR = "/u/fdammeier/repositories/NeuroFlow/sample_data/rise/2d_masks"
ARTIFACTS_DIR = "/u/fdammeier/artifacts"
OUTPUT_DIR = "/u/fdammeier/repositories/NeuroFlow/sample_data/rise/target_orderings"

SUBJECTS = [1, 2, 5, 7]
ROIS = ["fba", "eba", "ffa", "ofa", "ppa", "opa"]

def main():
    for roi in ROIS:
        for subj in SUBJECTS:
            # Mask and data are of shape N x T x V
            recon = torch.load(f"{ARTIFACTS_DIR}/subj0{subj}_full/reconstructed_fmri.pt").numpy()
            mask = torch.load(f"{MASK_DIR}/subject_{subj}/mask_{roi}.pt").numpy()

            masked = recon * mask
            mean = (masked.sum(axis=-1) / mask.sum()).mean(axis=-1) 

            order = np.argsort(mean)
            # flip the order to have descending mean response
            order = order[::-1]
            
            os.makedirs(f"{OUTPUT_DIR}/subj0{subj}", exist_ok=True)
            np.savetxt(f"{OUTPUT_DIR}/subj0{subj}/{roi}_order.txt", order, fmt="%d")
            with open(f"{OUTPUT_DIR}/subj0{subj}/{roi}_order.pkl", "wb") as f:
                import pickle
                pickle.dump(order, f)

if __name__ == "__main__":
    main()