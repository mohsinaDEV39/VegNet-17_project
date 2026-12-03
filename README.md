# VegNet-17

**An explainable and leakage-aware deep learning approach for automated vegetable classification using Vision Transformers, modern CNNs and a hybrid CNN–ViT model.**

Final Year Design Project (B.Sc. in CSE), Daffodil International University.

## Contents

| Path | Description |
|---|---|
| `notebooks/VegNet17_Final_Project.ipynb` | Complete research pipeline for Google Colab + Google Drive (data checks, leakage-free split, augmentation, 9 models, evaluation, McNemar test, ablation, Grad-CAM / attention rollout) |
| `notebooks/VegNet17_GradCAM_Web.ipynb` | Gradio web demo: upload a photo, get the top-3 classes and a Grad-CAM heat-map |
| `demo/gradcam_core.py` | Grad-CAM implementation used by the demo |
| `demo/demo_cell2_code.py` | Full code of the demo's second cell |
| `results/` | Final result tables (model comparison, ablation, McNemar tests, per-class F1, split counts, run configuration) |

The dataset and trained weights are **not** included in this repository.

## Dataset

8,961 photos of 17 vegetables, all taken by the author with a Nothing Phone (1) smartphone (12.6 MP): Bean, Bitter Gourd, Brinjal, Carrot, Cucumber, Garlic, Ginger, Lady's finger, Lemon, Onion, Papaya, Pointed Gourd, Potato, Ridge gourd, Snake gourd, Spiny gourd and Tomato. Seven exact duplicates were removed and near-duplicates were kept in the same split. Stratified 70/15/15 split (seed 42): 6,273 / 1,344 / 1,344 images. Each training image received one seeded augmented copy (final training set: 12,546 images).

## Main results (test set, 1,344 images)

| Model | Accuracy | Macro-F1 | Params (M) | GFLOPs |
|---|---|---|---|---|
| Custom CNN | 99.63 % | 0.9959 | 4.85 | 6.56 |
| ResNet50 | 99.85 % | 0.9985 | 23.54 | 8.17 |
| VGG16 | 99.48 % | 0.9949 | 134.33 | 30.93 |
| DenseNet121 | 99.85 % | 0.9985 | 6.97 | 5.67 |
| MobileNetV2 | 99.70 % | 0.9971 | 2.25 | 0.60 |
| **EfficientNet-B0** | **99.93 %** | **0.9993** | 4.03 | 0.77 |
| InceptionV3 | 99.78 % | 0.9978 | 24.39 | 11.42 |
| ViT-B/16 | 99.93 % | 0.9993 | 85.81 | 35.13 |
| VegNet-17 Hybrid (EfficientNet-B0 + ViT-B/16) | 99.63 % | 0.9962 | 91.13 | 35.90 |

McNemar's test with Holm correction found no statistically significant difference between any of the 36 model pairs. EfficientNet-B0 gives the best accuracy–efficiency trade-off and is the recommended model for deployment.

## How to run

1. Upload the dataset (one folder per class) to Google Drive.
2. Open `notebooks/VegNet17_Final_Project.ipynb` in Google Colab, select a GPU runtime (L4 or T4), set `DATASET_DIR` in Cell 7 and choose **Runtime → Run all**. Results are written to `MyDrive/VegNet-17/outputs/`; interrupted runs resume automatically.
3. For the demo, open `notebooks/VegNet17_GradCAM_Web.ipynb` (CPU runtime is enough) and run both cells.

Main libraries: PyTorch, Torchvision, scikit-learn, pandas, matplotlib, seaborn, SciPy, Gradio.
