# Satellite Image Classification using PCA, SVM, and CNN

This project focuses on classifying satellite imagery from the EuroSAT dataset using multiple machine learning and deep learning approaches:
- **PCA + SVM**: Principal Component Analysis for dimensionality reduction followed by Support Vector Machine classification.
- **CNN**: A Convolutional Neural Network for end-to-end feature extraction and classification.

## Dataset
The project uses the [EuroSAT dataset](https://github.com/phelber/EuroSAT), which consists of Sentinel-2 satellite images covering 10 different land cover classes.

## Features
- Data preprocessing and augmentation.
- Implementation of PCA for feature reduction.
- SVM classifier training and evaluation.
- CNN architecture design and training using TensorFlow/Keras.
- Comprehensive evaluation metrics and visualizations (Confusion Matrix, Training History, etc.).

## Files
- `satellite_classification.py`: The main script containing the model implementations and training logic.
- `project_report.md`: Detailed report on the methodology and results.
- `.gitignore`: Configured to exclude large data files.
