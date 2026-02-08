import json
import os

src_path = r'D:\road_vehicle_detection_YOLO_\main.ipynb'
dst_path = r'D:\road_vehicle_detection_YOLO_\main_fixed.ipynb'

try:
    print(f"Reading from {src_path}...")
    with open(src_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    found = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            src = "".join(cell['source'])
            if 'from ultralytics import YOLO' in src:
                print("Found training cell.")
                
                new_source = []
                # Add fix first
                new_source.append("import os\n")
                new_source.append("os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'\n")
                new_source.append("\n")
                
                # Append original source
                for line in cell['source']:
                     new_source.append(line)
                
                cell['source'] = new_source
                found = True
                print("Injected OpenMP fix.")
                break
    
    if found:
        with open(dst_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
        print(f"Created {dst_path} successfully.")
    else:
        print("Training cell not found!")

except Exception as e:
    print(f"FAILED: {e}")
