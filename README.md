# STAFF-Net-SAR: CNN-ViT Hybrid Deep Learning for SAR Ship Detection

A hybrid **Convolutional Neural Network + Vision Transformer** architecture with **RetinaNet** detector for ship detection in Synthetic Aperture Radar (SAR) imagery. This project combines the strengths of CNNs (local feature extraction) and ViTs (global context understanding) for robust maritime object detection.

## Key Features

- **Hybrid Backbone**: Dual-branch architecture fusing ConvNeXt (CNN) and MaxViT (ViT) features via learnable attention gates
- **Feature Pyramid Network**: Multi-scale feature handling for ships of varying sizes
- **RetinaNet Detector**: State-of-the-art focal loss for handling class imbalance
- **Comprehensive Interpretability**: Grad-CAM, feature ablation, and counterfactual analysis
- **Multi-Dataset Support**: Training and evaluation on FUSAR, HRSID, ISDD, SAR-Ship-Dataset, and SL-SSDD

## Model Architecture

```
┌─────────────────────────────────────────────┐
│         Input SAR Image (512×512)           │
└──────────────┬──────────────────────────────┘
               │
        ┌──────┴──────┐
        │             │
    CNN Branch    ViT Branch
    (ConvNeXt)   (MaxViT 224×224)
        │             │
        └──────┬──────┘
             Fusion
        (Learnable Weighted)
               │
         Feature Pyramid
         Network (FPN)
               │
          RetinaNet Head
               │
    ┌──────────┼──────────┐
    │          │          │
Classification Bbox Regression
    │          │
    └──────────┴──────────┘
        Detection Output
```

### Core Components

| Component | Description |
|-----------|-------------|
| **TimmDualBackboneFPN** | Dual-branch feature fusion with learnable gates per stage |
| **Stage Logits** | Per-stage fusion weights (4 stages) via learnable parameters |
| **FPN Channels** | 192-dimensional feature channels across pyramid levels |
| **Anchor Generator** | 4 scales × 5 aspect ratios = 20 anchors per location |

##  Getting Started

### Prerequisites

- Python 3.9+
- PyTorch 2.0+
- torchvision, timm, albumentations
- Jupyter Notebook (for analysis notebooks)

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/STAFF-Net-SAR.git
cd STAFF-Net-SAR

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start: Training

```python
# See SAR_CNN_VIT_train_eval.ipynb for complete training pipeline
from training import TrainConfig, train_model

config = TrainConfig(
    img_size=512,
    batch_size=2,
    epochs=15,
    lr=2e-4,
    score_thresh=0.20
)

model = train_model(config, train_loader, val_loader)
```

## 📚 Notebooks

| Notebook | Purpose |
|----------|---------|
| [SAR_CNN_VIT_train_eval.ipynb](SAR_CNN_VIT_train_eval.ipynb) | Main training & evaluation pipeline |
| [SAR_CNN_VIT-trained model.ipynb](SAR_CNN_VIT-trained%20model.ipynb) | Model architecture & inference |
| [SAR_CNN_VIT_train_eval_FUSAR_eval.ipynb](SAR_CNN_VIT_train_eval_FUSAR_eval.ipynb) | FUSAR dataset evaluation |
| [SAR_CNN_VIT_train_eval_HRSID_eval.ipynb](SAR_CNN_VIT_train_eval_HRSID_eval.ipynb) | HRSID dataset evaluation |
| [SAR_CNN_VIT_train_eval_ISDD_eval.ipynb](SAR_CNN_VIT_train_eval_ISDD_eval.ipynb) | ISDD dataset evaluation |
| [SAR_CNN_VIT_train_eval_SAR_Ship_Dataset_eval.ipynb](SAR_CNN_VIT_train_eval_SAR_Ship_Dataset_eval.ipynb) | SAR-Ship-Dataset evaluation |
| [SAR_CNN_VIT_train_eval_SL_SSDD_eval.ipynb](SAR_CNN_VIT_train_eval_SL_SSDD_eval.ipynb) | SL-SSDD dataset evaluation |

## Training Configuration

Key hyperparameters:

```python
img_size = 512              # Fixed input size
batch_size = 2              # GPU memory optimized
epochs = 15
lr = 2e-4                   # Learning rate
weight_decay = 1e-4
grad_accum_steps = 2        # Gradient accumulation
score_thresh = 0.20         # Detection confidence threshold
max_detections = 100        # Per image
```

### Training Strategy

- **Optimizer**: Adam
- **LR Scheduler**: OneCycleLR (10% warmup, cosine annealing)
- **Loss**: RetinaNet focal loss (classification + L1 bbox regression)
- **Device**: CUDA or MPS (Apple Silicon) with automatic fallback

## Supported Datasets

1. **FUSAR-Ship**: Chinese maritime dataset with detailed ship annotations
2. **HRSID**: High-Resolution SAR Images Dataset
3. **ISDD**: Icebreaker SAR Dataset
4. **SAR-Ship-Dataset**: General SAR ship detection benchmark
5. **SL-SSDD**: Semi-Longitude Sentinel SAR Ship Detection Dataset

### Data Format

Supports **YOLO format** annotations:
```
# label.txt (one detection per line)
class_id center_x center_y width height
# All coordinates normalized [0, 1]
```

Conversion utilities provided for COCO format (HRSID).

## Interpretability Analysis

### Grad-CAM (CNN Branch)
Gradient-weighted activation mapping for CNN branch attention visualization.

```python
from model import gradcam_cnn_branch

cam, anchor_iou, baseline_prob = gradcam_cnn_branch(
    model, image, target_box, device
)
```

### Feature Ablation (ViT Branch)
Region-based importance analysis for Vision Transformer features.

```python
from model import vit_feature_ablation_map

importance_grid, heatmap = vit_feature_ablation_map(
    model, image, num_regions=4
)
```

### Counterfactual Analysis
- Saliency masking: Zero top-k% important pixels
- Patch replacement: Replace ship with low-importance region
- Sensitivity tracking: Confidence drop → detection failure threshold

## Evaluation Metrics

- **Average Precision (AP)**: mAP@IoU=0.5 (IoU threshold configurable)
- **Precision-Recall Curve**: Detection threshold sweep
- **F1 Score Grid Search**: Optimal threshold discovery
- **Confusion Counts**: TP, FP, FN analysis

## Model Details

### Backbone: TimmDualBackboneFPN

- **CNN Branch**: ConvNeXt (full resolution 512×512)
- **ViT Branch**: MaxViT (downsampled 224×224 for MPS efficiency)
- **Fusion Strategy**: Per-stage learnable weighted fusion with normalized projections
- **Frozen Parameters**: Backbones mostly frozen (~160 params trainable per branch)
- **Projection Layers**: Always trainable for feature alignment

### Performance Optimizations

- **MPS Memory Management**: Automatic cache clearing, per-backbone optimization
- **Gradient Accumulation**: 2-step accumulation for effective batch size 4
- **Mixed Precision**: Compatible with automatic mixed precision (AMP)
- **Fixed Input Size**: Prevents dynamic resizing; all processing at 512×512

## Pre-trained Models

**Best Model**: `cnn_vit_retinanet_t4_best.pth`
- Trained on combined dataset
- Ready for inference and fine-tuning
- Size: ~450 MB

Loading:
```python
import torch
model.load_state_dict(torch.load('cnn_vit_retinanet_t4_best.pth', map_location=device))
model.to(device).eval()
```

## Key Insights & Design Decisions

1. **Asymmetric Branches**: CNN processes full resolution (detail), ViT processes downsampled (context)
2. **Learnable Fusion**: Stage-specific weights learned during training for adaptive feature combination
3. **Label Convention**: YOLO (0-indexed) → RetinaNet (1-indexed with 0=background)
4. **Box Filtering**: Post-augmentation validation removes boxes < 2 pixels
5. **Anchor Selection**: IoU + confidence hybrid metric for interpretability analysis

## Important Notes

- **Label Shift**: YOLO class 0 → RetinaNet class 1 (background=0)
- **Box Clamping**: Always clip predictions to image bounds after augmentation
- **Tiny Box Removal**: Width/height < 2 pixels filtered automatically
- **MPS Memory**: Frequent cache clearing needed on Apple Silicon
- **Backbone Freeze**: Don't modify without understanding training dynamics

## Citation

If you use STAFF-Net-SAR in your research, please cite:

```bibtex
@project{staff_net_sar_2026,
  title={STAFF-Net-SAR: Stage-wise feature fusion with hybrid CNN-ViT RetinaNet architecture for SAR-based ship detection },
  author={MYB Ranasinghe},
  year={2026},
  url={https://github.com/yasanranasinghe/STAFF-Net-SAR}
}
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Contact

For questions or collaborations, please open an issue on the repository.

## Acknowledgments

- **Datasets**: FUSAR-Ship, HRSID, ISDD, SAR-Ship-Dataset, SL-SSDD authors
- **Frameworks**: PyTorch, torchvision, timm, torchmetrics
- **Inspiration**: RetinaNet, Feature Pyramid Networks, Vision Transformers

---

**Last Updated**: May 2026  
**Status**: Active Development
