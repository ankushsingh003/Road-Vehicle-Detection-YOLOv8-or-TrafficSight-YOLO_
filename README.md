# Road Vehicle Detection using YOLOv8

![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-blue)
![Python](https://img.shields.io/badge/Python-3.8%2B-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

## Project Overview

This project implements a **Road Vehicle Detection System** using the **YOLOv8n (Nano)** model. It is designed to detect and classify various types of vehicles commonly found in mixed traffic conditions, including specialized vehicles like rickshaws, CNGs, and human haulers.

The model is trained to recognize **21 distinct classes** of vehicles, making it suitable for traffic monitoring, surveillance, and analysis in diverse urban environments.

## Features

- **Real-time Object Detection**: Uses YOLOv8n for fast and accurate inference.
- **Custom Dataset**: Trained on a dataset specifically annotated for road vehicles.
- **21 Vehicle Classes**:
  - Ambulance, Army Vehicle, Auto Rickshaw, Bicycle, Bus, Car
  - Garbage Truck, Human Hauler, Minibus, Minivan, Motorbike
  - Pickup, Police Car, Rickshaw, Scooter, SUV
  - Taxi, Three Wheelers (CNG), Tractor, Truck, Van
- **Visualization**: Includes scripts to visualize training loss, confusion matrices, and validation predictions directly in Jupyter Notebook.

## Dataset Structure

The project expects the dataset to be organized as follows:

```
road_vehicle_detection_YOLO_/
├── train/
│   ├── images/  # Training images
│   └── labels/  # YOLO format annotations (.txt)
├── valid/
│   ├── images/  # Validation images
│   └── labels/  # YOLO format annotations (.txt)
└── data.yaml    # Dataset configuration file
```

## Installation

1.  **Clone the repository** (or download usage files):
    ```bash
    git clone <repository-url>
    cd road_vehicle_detection_YOLO_
    ```

2.  **Install Dependencies**:
    The project requires Python 3.8+ and the `ultralytics` package.
    
    ```bash
    pip install ultralytics pandas matplotlib opencv-python
    ```

## Usage

### 1. Training the Model

The main training logic is contained in `main.ipynb`. You can run the notebook or execute the training script directly if converted.

Key training parameters used:
*   **Model**: YOLOv8n (`yolov8n.pt`)
*   **Epochs**: 20 (adjustable)
*   **Image Size**: 192 (optimized for speed/memory on CPU)
*   **Batch Size**: 2

To start training via CLI (alternative):
```bash
yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=20 imgsz=192
```

### 2. Visualization

After training, you can visualize the results (Loss Curves, Confusion Matrix, Predictions) using the provided script:

```bash
python add_visualization.py
```

This will:
*   Read the training logs from `runs/detect/train/results.csv`.
*   Generate a detailed loss plot (`custom_loss_plot.png`).
*   Inject a new cell into `main.ipynb` to display all relevant evaluation metrics.

### 3. Inference

To run inference on a new image or video:

```python
from ultralytics import YOLO

# Load the trained model
model = YOLO('runs/detect/train/weights/best.pt')

# Run inference
results = model.predict('path/to/your/image.jpg', show=True)
```

## Results

Training artifacts are saved in the `runs/detect/train` directory, including:
*   `weights/best.pt`: Best performing model weights.
*   `results.csv`: Log of training metrics per epoch.
*   `confusion_matrix.png`: Class-wise performance.
*   `val_batch0_pred.jpg`: Sample validation predictions.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements.

---
*Created by Ankush Kumar Singh*
