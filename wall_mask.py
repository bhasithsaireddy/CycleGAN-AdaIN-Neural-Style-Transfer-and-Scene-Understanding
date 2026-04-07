import os
import cv2
import numpy as np

# input annotation folder
anno_folder = "subset/annotations"

# output wall mask folder
wall_mask_folder = "subset/wall_masks"

os.makedirs(wall_mask_folder, exist_ok=True)

files = os.listdir(anno_folder)

for file in files:

    path = os.path.join(anno_folder, file)

    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # wall class id in ADE20K
    wall_mask = (mask == 1).astype(np.uint8) * 255

    save_path = os.path.join(wall_mask_folder, file)

    cv2.imwrite(save_path, wall_mask)

print("Wall masks generated!")