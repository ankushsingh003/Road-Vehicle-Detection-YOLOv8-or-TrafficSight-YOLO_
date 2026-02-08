import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64

# Define paths
base_dir = r'D:\road_vehicle_detection_YOLO_'
nb_path = os.path.join(base_dir, 'main.ipynb')
results_dir = os.path.join(base_dir, r'runs\detect\train')
results_csv_path = os.path.join(results_dir, 'results.csv')

def plot_loss_curves(csv_path, save_path):
    """Reads results.csv and plots loss curves."""
    try:
        # Read CSV, stripping whitespace from column names
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        
        epochs = df['epoch']
        
        plt.figure(figsize=(15, 5))
        
        # Box Loss
        plt.subplot(1, 3, 1)
        plt.plot(epochs, df['train/box_loss'], label='Train Box Loss', marker='.')
        plt.plot(epochs, df['val/box_loss'], label='Val Box Loss', marker='.')
        plt.title('Box Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # Class Loss
        plt.subplot(1, 3, 2)
        plt.plot(epochs, df['train/cls_loss'], label='Train Cls Loss', marker='.')
        plt.plot(epochs, df['val/cls_loss'], label='Val Cls Loss', marker='.')
        plt.title('Class Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # DFL Loss
        plt.subplot(1, 3, 3)
        plt.plot(epochs, df['train/dfl_loss'], label='Train DFL Loss', marker='.')
        plt.plot(epochs, df['val/dfl_loss'], label='Val DFL Loss', marker='.')
        plt.title('DFL Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Loss plot saved to {save_path}")
        return True
    except Exception as e:
        print(f"Failed to plot loss curves: {e}")
        return False

# Generate the plot first
loss_plot_path = os.path.join(results_dir, 'custom_loss_plot.png')
plot_success = plot_loss_curves(results_csv_path, loss_plot_path)

try:
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # Clean up any previously added cells (optional, but good for idempotency)
    # For now, just append.

    source_code = [
        "from IPython.display import Image, display\n",
        "import os\n",
        "\n",
        f"results_path = r'{results_dir}'\n",
        "\n",
        "print('--- Training Results Visualization ---')\n"
    ]

    if plot_success:
        source_code.extend([
            "print('\\nCustom Loss Curves (Box, Class, DFL):')\n",
            "display(Image(filename=os.path.join(results_path, 'custom_loss_plot.png')))\n"
        ])
    else:
        source_code.extend([
            "print('\\n(Custom loss plot verification failed, checking for standard results.png)')\n"
        ])

    # Add standard YOLO results
    source_code.extend([
        "print('\\nStandard YOLO Results (P, R, mAP):')\n",
        "if os.path.exists(os.path.join(results_path, 'results.png')):\n",
        "    display(Image(filename=os.path.join(results_path, 'results.png')))\n",
        "\n",
        "print('\\nConfusion Matrix:')\n",
        "if os.path.exists(os.path.join(results_path, 'confusion_matrix.png')):\n",
        "    display(Image(filename=os.path.join(results_path, 'confusion_matrix.png')))\n",
        "\n",
        "print('\\nValidation Predictions:')\n",
        "if os.path.exists(os.path.join(results_path, 'val_batch0_pred.jpg')):\n",
        "    display(Image(filename=os.path.join(results_path, 'val_batch0_pred.jpg')))\n"
    ])

    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_code
    }

    nb['cells'].append(new_cell)
    
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    
    print(f"Added visualization cell to {nb_path}")

except Exception as e:
    print(f"Error modifying notebook: {e}")
