import json
import os

notebook_path = r'D:\road_vehicle_detection_YOLO_\main.ipynb'

try:
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    modified = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source_lines = cell.get('source', [])
            source_text = "".join(source_lines)
            
            # Look for the cell that imports YOLO or calls train
            if 'from ultralytics import YOLO' in source_text or 'model.train' in source_text:
                # Check if fix is already there
                if 'KMP_DUPLICATE_LIB_OK' not in source_text:
                    print("Found training cell. Injecting OpenMP fix...")
                    
                    # Prepare the fix code
                    fix_code = [
                        "import os\n",
                        "os.environ[\"KMP_DUPLICATE_LIB_OK\"] = \"TRUE\"\n",
                        "\n"
                    ]
                    
                    # Insert at the very beginning of the cell
                    cell['source'] = fix_code + source_lines
                    modified = True
                    break
                else:
                    print("OpenMP fix already present.")

    if modified:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
        print(f"Successfully modified {notebook_path}")
    else:
        print("No changes needed or training cell not found.")

except Exception as e:
    print(f"Error modifying notebook: {e}")
