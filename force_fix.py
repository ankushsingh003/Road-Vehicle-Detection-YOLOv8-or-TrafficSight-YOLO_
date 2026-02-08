import json
import os

nb_path = r'D:\road_vehicle_detection_YOLO_\main.ipynb'

try:
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    found = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            src = "".join(cell['source'])
            if 'from ultralytics import YOLO' in src:
                print("Found training cell.")
                # Always prepend the fix, even if it looks like it's there, to be sure.
                # But removing duplicates if they exist to be clean.
                
                new_source = []
                # Add fix first
                new_source.append("import os\n")
                new_source.append("os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'\n")
                new_source.append("\n")
                
                # Append original source, filtering out existing fix lines to avoid duplication if running multiple times
                for line in cell['source']:
                    if "KMP_DUPLICATE_LIB_OK" not in line and "import os" not in line:
                        new_source.append(line)
                
                cell['source'] = new_source
                found = True
                print("Injected OpenMP fix.")
                break
    
    if found:
        with open(nb_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
        print("Notebook saved successfully.")
    else:
        print("Training cell not found!")

except Exception as e:
    print(f"FAILED: {e}")
