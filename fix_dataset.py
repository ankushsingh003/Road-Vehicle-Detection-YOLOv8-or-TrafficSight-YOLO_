import os
import yaml

base_dir = r"D:\road_vehicle_detection_YOLO_"
data_yaml_path = os.path.join(base_dir, "data.yaml")

# 1. Rename 'img' folders to 'images'
for split in ['train', 'valid']:
    img_dir = os.path.join(base_dir, split, 'img')
    images_dir = os.path.join(base_dir, split, 'images')
    
    if os.path.exists(img_dir) and not os.path.exists(images_dir):
        print(f"Renaming {img_dir} to {images_dir}")
        try:
            os.rename(img_dir, images_dir)
            print("Rename successful.")
        except OSError as e:
            print(f"Error renaming: {e}")
    elif os.path.exists(images_dir):
        print(f"{images_dir} already exists. Skipping rename.")
    else:
        print(f"Warning: Source {img_dir} not found. Skipping.")

# 2. Update data.yaml
data = {
    'path': 'D:/road_vehicle_detection_YOLO_',
    'train': 'train/images',
    'val': 'valid/images',
    'nc': 21,
    'names': ['ambulance', 'army vehicle', 'three wheelers -CNG-', 'bicycle', 'bus', 'car', 'garbage truck', 'human hauler', 'minibus', 'minivan', 'motorbike', 'pickup', 'police car', 'rickshaw', 'scooter', 'suv', 'taxi', 'auto rickshaw', 'tractor', 'truck', 'van']
}

print(f"Updating {data_yaml_path}...")
try:
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=None)
    print("data.yaml updated successfully.")
except Exception as e:
    print(f"Error updating yaml: {e}")
