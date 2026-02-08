import os

# 1. Handle OpenMP library conflict (common cause of crashes)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO

def train():
    try:
        print("Loading model...")
        model = YOLO('yolov8n.pt')

        print("Starting training...")
        # 2. Run with settings to minimize memory usage and avoid cache issues
        results = model.train(
            data=r'D:\road_vehicle_detection_YOLO_\data.yaml',
            epochs=1,          # Reduced for quick debugging
            imgsz=128,         
            batch=2,           
            workers=0,         # Single-process data loading to pinpoint errors
            device='cpu',
            exist_ok=True,
            cache=False,       # Important: Don't use existing .cache files
            verbose=True
        )
        print("Training completed successfully (1 epoch).")
        
    except Exception as e:
        print(f"CRASH DETECTED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    train()
