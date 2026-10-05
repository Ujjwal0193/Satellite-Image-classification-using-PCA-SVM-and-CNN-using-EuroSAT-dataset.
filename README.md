# Satellite Land-Cover Classification: PCA + SVM vs CNN (EuroSAT)

**Does deep learning really beat classical ML on satellite imagery, and why?**
A controlled, head-to-head comparison on the EuroSAT Sentinel-2 dataset: the same data split, the same preprocessing, two very different models.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

## Setup

| | |
|---|---|
| Dataset | [EuroSAT](https://github.com/phelber/EuroSAT) RGB: 27,000 Sentinel-2 images, 10 land-use classes (forest, river, highway, residential, …) |
| Input | 64 × 64 × 3, per-channel normalization |
| Split | 80 / 20 → 21,600 train, 5,400 test |

## Models

**1. PCA + SVM (classical baseline)**
- Flatten each image to a 12,288-dimensional vector
- PCA keeping 95% of the variance (over 96% dimensionality reduction)
- RBF-kernel SVM (`C=10`, `gamma="scale"`)

**2. CNN (deep learning)**
- 3 convolutional blocks: Conv 3×3 → BatchNorm → ReLU → MaxPool (32 → 64 → 128 channels)
- Head: FC 8192 → 512 → Dropout 0.5 → 10 classes; about 1.2M parameters
- Adam optimizer, StepLR (halve LR every 3 epochs), 10 epochs

## Results

| Model | Test accuracy |
|---|---|
| PCA + SVM | ~80–85% |
| **CNN** | **~90–95%** |

The script prints exact accuracy, a per-class classification report, and saves confusion matrices, PCA variance plots and CNN training curves. Details are in [`project_report.md`](project_report.md).

## What I learned

- **Flattening destroys spatial structure.** PCA treats every pixel independently, so the "shape" of a river or a road is lost; convolutions keep 2D neighbourhoods and learn edges → textures → objects.
- **The classical pipeline still has value.** PCA + SVM is far cheaper to train and its components are inspectable, which makes it a good baseline and a sanity check.

## Run it

```bash
pip install torch torchvision scikit-learn matplotlib numpy
python satellite_classification.py      # downloads EuroSAT to ./data on first run
```

A CUDA GPU is used automatically if available.
