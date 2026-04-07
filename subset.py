import os
import shutil
import random

# paths
dataset_root = r"A:\S6\CV\Style_Transfer\data\ADEChallengeData2016"
image_dir = os.path.join(dataset_root, "images", "training")
anno_dir = os.path.join(dataset_root, "annotations", "training")

scene_file = os.path.join(dataset_root, "sceneCategories.txt")

# output subset folders
out_img = "subset/images"
out_anno = "subset/annotations"

os.makedirs(out_img, exist_ok=True)
os.makedirs(out_anno, exist_ok=True)

# indoor scenes to keep
indoor_scenes = [
    "bedroom",
    "living_room",
    "kitchen",
    "office",
    "conference_room",
    "dining_room",
    "hotel_room",
    "corridor",
    "bathroom"
]

selected = []

# read scene category file
with open(scene_file, "r") as f:
    for line in f:
        img_name, scene = line.strip().split()
        
        for s in indoor_scenes:
            if s in scene:
                selected.append(img_name)
                break

print("Total indoor images found:", len(selected))

# choose subset
subset_size = 1500
subset = random.sample(selected, subset_size)

# copy images + masks
for name in subset:

    img_path = os.path.join(image_dir, name + ".jpg")
    anno_path = os.path.join(anno_dir, name + ".png")

    if os.path.exists(img_path) and os.path.exists(anno_path):
        shutil.copy(img_path, out_img)
        shutil.copy(anno_path, out_anno)

print("Subset created:", subset_size)