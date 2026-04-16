# Background Remover

A DeepLabV3+ based background removal application consisting of a custom fine-tuning PyTorch pipeline and an interactive Streamlit inference web app.

## Project Overview

This project provides an end-to-end machine learning solution to segment out people from images and remove their backgrounds. It involves custom training of a PyTorch DeepLabV3+ semantic segmentation model and a front-end Streamlit application for real-time inference via camera or file upload.

## Training Pipeline (`training.ipynb`)

The model is fine-tuned to segment people from backgrounds using a custom PyTorch pipeline built around DeepLabV3+. Below is a comprehensive breakdown of the training methodology.

### 1. Dataset & Preprocessing
* **Source Dataset:** Supervisely Filtered Segmentation Person Dataset, consisting of 2,667 paired images and structural masks.
* **Dataset Splitting:** The data is split deterministically into a training set (85%) and a validation set (15%) using a defined seed (`42`) for reproducibility.
* **Data Loading:** A Custom PyTorch `Dataset` (`PersonSegDataset`) handles pairing a dynamic variety of image extensions with `.png` mask equivalents. Masks are strictly binarized (mask pixels > 127 are evaluated as class `1` (Person), else `0` (Background)).
* **Augmentations (Albumentations):** Heavy data augmentations run simultaneously to mitigate overfitting:
  * **Spatial:** Core resizing to $512 \times 384$, `HorizontalFlip` (50% prob), `ShiftScaleRotate` (15-degree rotation, 10% scaling limits).
  * **Color & Artifacts:** `RandomBrightnessContrast` (30%), `HueSaturationValue` (20%), and `GaussNoise` (20%).
  * **Regularization:** `CoarseDropout` (max holes=4, acting as Cutout) forcibly drops large pixel grids simulating occlusion.
* **Normalization:** Conforming input scales to the standard ImageNet configurations (Mean: `[0.485, 0.456, 0.406]`, Std: `[0.229, 0.224, 0.225]`).

### 2. Model Architecture Modifications
* **Base Architecture:** `DeepLabV3+` with a `ResNet-50` structure backbone, directly loaded with `COCO_WITH_VOC_LABELS_V1` pretrained weights for incredibly robust, generalized semantic feature extraction.
* **Classifier Replacement:** DeepLab natively predicts 21 Pascal VOC categories. We isolate and replace the bottleneck 4th layer of both `model.classifier` and `model.aux_classifier` with fresh `1x1 nn.Conv2d` layers reducing output channels dynamically to 2 (Background vs Person).

### 3. Advanced Loss Formulation
* **Combined Objective Loss:** The primary optimizer metric is a mathematically weighted 50/50 combination of overlapping losses:
  * `0.5 * CrossEntropyLoss`: Includes dynamically tracked *class weights* (sampled per epoch from the distributions). This highly penalizes false negatives on the foreground class, actively fighting intrinsic class imbalance where >70% of an image might just be empty background.
  * `0.5 * DiceLoss`: Solves the Soft-Dice coefficient constraint directly forcing the Intersection over Union boundaries to tighten spatially.
* **Auxiliary Loss:** DeepLab offers intermediate feature-map evaluations spanning its ResNet backbone block sequences. We calculate and incorporate Cross Entropy evaluation on these deep intermediate features with a scale-multiplier of `0.4` to effectively back-propagate stable bounds deeper into the model graph earlier.

### 4. Mixed Precision & Pipeline Optimizations
* **Optimizers:** Deep representations trained utilizing the `AdamW` optimizer initialized with an optimal `lr=1e-4` and robust `1e-4` weight decay.
* **Scheduler:** `CosineAnnealingLR` controls variable step decay, seamlessly oscillating learning rates downwards towards `1e-6` alongside the span of 30 defined epochs.
* **AMP (Automatic Mixed-Precision):** Employs PyTorch's `torch.cuda.amp.GradScaler` and `autocast`. Computing local batch interactions exclusively in highly concise FP16 sizes accelerates hardware training throughput drastically, cutting VRAM requirement halves.
* **Gradient Clipping:** Native PyTorch `clip_grad_norm_` (max normalized to `1.0`) prevents gradient detonation artifacts during early epoch convergence between uninitialized classifiers and highly trained backbones.

### 5. Flow Tracking, Metrics & Export Controls
* **Live Batch Metrics Tracking:** The custom loop continuously computes Pixel Accuracy, Intersection over Union (IoU), raw Dice limits, Precision, and Recall thresholds. Output is exposed gracefully via batch progress updates utilizing `tqdm`.
* **Dynamic Checkpointing:** Best structural state dictionaries (`state_dict`) are saved completely autonomously over checkpoints whenever the *Validation IoU* peaks beyond the internal historic maxima.
* **Patience & Early Stopping:** Training dynamically breaks if zero Validation IoU improvement occurs over an 8 epoch continuous progression parameter (`patience=8`).
* **Visualizations & State Extraction:** Checkpoints actively graph learning progression metrics into native UI plots (`training_curves.png`). Validation images additionally write side-by-side Ground Truth & Prediction approximations arrays directly. Reaching exit boundaries compiles down best validation check states automatically stripping auxiliary graph bindings, formatting solely back down natively into a lean `model_inference.pth` object payload explicitly targeted for production application streaming.

---

## Inference App (`main.py`)

A lightweight, interactive Streamlit application serving the fine-tuned model (`model_inference.pth`).

### 1. Device Selection
Automatically detects and selects the best hardware accelerator with the following priority stream:
1. `mps` (Apple Silicon optimizations)
2. `cuda` (NVIDIA GPUs)
3. `cpu` (Fallback)

### 2. Inference Processing
* **Input:** Users can upload an image (`.jpg`, `.png`, etc.) or capture an image directly from the device's webcam.
* **Transforms:** The image is resized to the expected $512 \times 384$ aspects, converted to a tensor, and normalized.
* **Prediction:** The model runs a fast forward pass (`torch.no_grad()`). The highest probability class per-pixel becomes the segmentation mask.
* **Post-processing:** The predicted mask is upscaled back to the original image dimensions via Nearest Neighbor interpolation. The mask acts as alpha transparency for the output image, perfectly masking out the background and allowing users to download the PNG.

---

## Installation & Setup

Install the required dependencies (Make sure your virtual environment is activated):

```bash
pip install -e .
# Or manually using:
pip install streamlit torch torchvision numpy Pillow
```

## Running the App

Run the Streamlit server natively:

```bash
streamlit run main.py
```

You can optionally specify a custom model checkpoint:

```bash
MODEL_PATH=custom_model.pth streamlit run main.py
```
