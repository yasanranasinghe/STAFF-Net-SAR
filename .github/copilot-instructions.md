# Copilot Instructions for SAR Ship Detection Project

## Project Overview
This is a **SAR (Synthetic Aperture Radar) ship detection system** using a hybrid CNN+ViT backbone with RetinaNet. The project trains and evaluates an object detector on a Kaggle dataset and includes extensive interpretability analysis (Ounter factual ExplanationGrad-CAM, feature ablation).

## Architecture: CNN-ViT Hybrid RetinaNet

### Core Components
- **Backbone** (`TimmDualBackboneFPN`): Dual-branch design fusing ConvNeXt and MaxViT features at 4 stages
- **Feature Fusion**: Learnable weighted alpha gates per stage (`stage_logits`) → concatenate normalized projections
- **FPN**: Feature Pyramid Network bridges scales (channels: 192 by default)
- **Detector**: RetinaNet head with custom anchor generator (4 scales, 5 aspect ratios)

### Key Design Decisions
- **Asymmetric branches**: CNN branch processes full resolution; ViT branch downsamples to 224×224 (MPS memory optimization)
- **Frozen backbones**: Only last 160 parameters trainable per backbone + projection layers always trainable
- **Fixed image size**: Input 512×512; both `min_size` and `max_size` set to 512 to prevent internal resizing
- **Label convention**: YOLO format (cls, xc_norm, yc_norm, w_norm, h_norm) → torchvision xyxy + labels += 1 (0=background)

## Data Pipeline

### Dataset Format
- **YOLO train/val splits** with separate image and label directories
- **Labels**: Text files with one detection per line: `cls x_c y_c w h` (all normalized)
- **Letterbox augmentation**: Preserves aspect ratio + center padding → reduces box distortion
- **Training augmentations**: Horizontal flip (50%), vertical flip (50%), 90° rotation (25%)

### Conversion Functions
- `load_yolo_txt()`: Reads YOLO annotations → (N, 5) numpy array
- `yolo_to_xyxy()`: Normalizes to pixel coordinates + applies RetinaNet label shift (cls → cls+1)

## Training Workflow

### Configuration (`TrainConfig`)
```python
img_size=512, batch_size=2, epochs=15, lr=2e-4, weight_decay=1e-4
grad_accum_steps=2, score_thresh=0.20, max_detections=100
```

### Training Loop
1. Forward images through model (train mode) → returns loss dict: `{classification, bbox_regression}`
2. Gradient accumulation every 2 steps
3. OneCycleLR scheduler: 10% warmup, cosine annealing
4. Validation at epoch end; save best checkpoint by validation loss

### Device Strategy
- Supports both CUDA and MPS (Apple Silicon)
- MPS memory management: `torch.mps.empty_cache()` after backbones
- CPU fallback for model saving/loading

## Evaluation & Metrics

### Detection Evaluation (`evaluate_on_val`)
- IoU threshold: configurable (default 0.5)
- Score filtering: predictions with confidence < threshold dropped
- Greedy matching: sort predictions by score, match to GTs (one-to-one, highest IoU wins)
- Output: (scores, tp_fp_binary_labels, total_gts) → Precision-Recall curve → AP

### Custom Metrics
- **F1 Score grid search**: `find_best_score_threshold()` sweeps confidence thresholds to maximize F1
- **Confusion counts**: `detection_confusion_counts()` returns TP, FP, FN for threshold analysis

## Interpretability Analysis

### Grad-CAM (CNN Branch)
- `gradcam_cnn_branch()`: Hook onto CNN projection layer → gradient-weighted activation map
- Selects anchor nearest to target box using learnable `select_anchor_for_box()`
- Returns: CAM heatmap, anchor IoU with target, baseline prediction probability

### Feature Ablation (ViT Branch)
- `vit_feature_ablation_map()`: Ablates 4×4 grid regions in ViT projection output
- Importance metric: drop in class logit probability when region is zeroed
- Returns: per-region importance grid + upsampled heatmap

### Counterfactual Edits
- **Saliency masking**: Zero/mean-fill top-k% most important pixels → measure detection drop
- **Patch replacement**: Find low-saliency image region, replace target box with it
- **Sensitivity analysis**: Compare: baseline prob → masked prob → post-NMS detection score

## Common Patterns & Conventions

### Box Representation
- Internal: **xyxy** (x1, y1, x2, y2) in pixel coordinates
- Always clamp to image bounds after transformations
- Filter out tiny boxes: width/height > 2 pixels

### Anchor Selection
- Dual metrics in `select_anchor_for_box()`: IoU(decoded_box, target) + 0.05 * sigmoid(class_logit)
- Balances spatial overlap with network confidence

### MPS Optimization
- Disable gradients in inference: `torch.inference_mode()`
- Batch ablations with `clear_mps_each_step=True` to free memory between iterations
- Monitor: `torch.mps.current_allocated_memory()`, `torch.mps.recommended_max_memory()`

### Model Loading
```python
model.load_state_dict(torch.load(save_path, map_location=device))
model.to(device).eval()
```

## Critical Files & Line References
- **Backbone architecture**: [TimmDualBackboneFPN class at lines 325–445](../Improved_SAR_CNN_VIT-trained%20model.ipynb#L325)
- **Dataset class**: [SARShipYoloDetDataset at lines 182–318](../Improved_SAR_CNN_VIT-trained%20model.ipynb#L182)
- **Evaluation functions**: [Box IoU & evaluate_on_val at lines 698–782](../Improved_SAR_CNN_VIT-trained%20model.ipynb#L698)
- **Grad-CAM & ablation**: [Interpretability analysis at lines 1140–1546](../Improved_SAR_CNN_VIT-trained%20model.ipynb#L1140)

## Gotchas & Common Mistakes
1. **Label mismatch**: Ensure label=0 in YOLO → label=1 in RetinaNet (background=0)
2. **Box clamping**: Always clip to image bounds after augmentation
3. **Filter tiny boxes**: Post-augmentation validation removes width/height < 2 pixels
4. **Frozen backbones**: Modification of backbone freeze logic can break training
5. **MPS memory leaks**: Delete intermediate tensors, call `torch.mps.empty_cache()` frequently
