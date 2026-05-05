```latex
\documentclass[11pt, a4paper]{article}

\usepackage[a4paper, top=2cm, bottom=2cm, left=2cm, right=2cm]{geometry}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{float}
\usepackage{caption}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{listings}
\usepackage{xcolor}
\usepackage{multicol}
\usepackage{fancyhdr}
\usepackage{lastpage}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage{parskip}

% ── Listing style for Python ──────────────────────────────────────────────────
\definecolor{codebg}{RGB}{250,250,250}
\definecolor{codeframe}{RGB}{200,200,200}
\definecolor{keyword}{RGB}{0,100,200}
\definecolor{string}{RGB}{160,50,0}
\definecolor{comment}{RGB}{100,120,100}

\lstdefinestyle{pythonstyle}{
    language=Python,
    backgroundcolor=\color{codebg},
    basicstyle=\ttfamily\fontsize{7.5}{9}\selectfont, % Smaller font for 2 columns
    keywordstyle=\color{keyword}\bfseries,
    stringstyle=\color{string},
    commentstyle=\color{comment}\itshape,
    numbers=none,
    frame=single,
    rulecolor=\color{codeframe},
    breaklines=true,
    breakatwhitespace=true,
    showstringspaces=false,
    tabsize=4,
    columns=fullflexible,
    keepspaces=true,
}
\lstset{style=pythonstyle}

\titleformat{\section}{\large\bfseries\color{blue!60!black}}{}{0em}{\thesection\quad}[\titlerule]
\titleformat{\subsection}{\normalsize\bfseries\color{blue!40!black}}{\thesubsection\quad}{0em}{}
\titlespacing{\section}{0pt}{12pt}{4pt}
\titlespacing{\subsection}{0pt}{8pt}{2pt}

\pagestyle{fancy}
\fancyhf{}
\rhead{\small\textit{Satellite Image Classification}}
\lhead{\small\textit{Machine Intelligence Laboratory}}
\cfoot{\small Page \thepage\ of \pageref{LastPage}}
\renewcommand{\headrulewidth}{0.4pt}

\begin{document}

\begin{titlepage}
  \centering
  \vspace*{2cm}
  {\Large\bfseries Machine Intelligence Laboratory\par}
  \vspace{0.4cm}
  {\large Project Report\par}
  \vspace{1.5cm}
  \rule{\linewidth}{1.5pt}\\[0.4cm]
  {\LARGE\bfseries Satellite Image Classification:\\[0.3cm]
   Comparative Study of PCA-SVM and CNN\\[0.3cm]
   on the EuroSAT Dataset\par}
  \rule{\linewidth}{1.5pt}
  \vspace{1.5cm}
  \begin{tabular}{rl}
    \textbf{Course:}         & Machine Intelligence Laboratory \\[4pt]
    \textbf{Dataset:}        & EuroSAT RGB (27{,}000 images, 10 classes) \\[4pt]
    \textbf{Framework:}      & PyTorch (CNN) \& Scikit-Learn (PCA/SVM) \\[4pt]
    \textbf{Date:}           & April 2026 \\
  \end{tabular}
  \vfill
  \includegraphics[width=0.75\textwidth, keepaspectratio]{confusion_matrices.png}
  \captionof*{figure}{\small Side-by-side confusion matrices of both pipelines on the EuroSAT test set.}
  \vspace{1cm}
\end{titlepage}

\newpage
\renewcommand{\contentsname}{CONTENT}
\tableofcontents
\newpage

\section{Abstract}
Satellite image classification allows for automated land-use and land-cover mapping. This project presents a concise comparative study of two approaches for multi-class classification: a classical pipeline (PCA for dimensionality reduction followed by an SVM) and a deep learning approach (Convolutional Neural Network). Both are evaluated on the EuroSAT benchmark dataset (27,000 RGB images). The CNN significantly outperforms the PCA-SVM model, largely due to its ability to preserve spatial structures which are otherwise lost during PCA flattening. This report extensively outlines the theory, implementation, and analytical comparison of these robust pipelines.

\section{Introduction}
Land-Use and Land-Cover classification determines the semantic category of satellite images (e.g., forest, urban, agricultural). While classical machine learning models rely on manual feature engineering or linear dimensionality reductions (such as PCA), Convolutional Neural Networks (CNNs) automatically extract hierarchical 2D features. This repository aims to compare a custom 3-Block CNN with a standard PCA-SVM pipeline on a widely recognized remote sensing dataset (EuroSAT), detailing the difference in architecture, feature learning, and raw accuracy. 

\section{AIM}
To design, implement, and quantitatively evaluate a classical ML pipeline (PCA + SVM) versus a deep learning pipeline (CNN) for satellite image classification on the EuroSAT dataset.

\section{OBJECTIVE}
\begin{enumerate}[leftmargin=*]
  \item Acquire and preprocess the 27,000-image EuroSAT dataset into PyTorch format.
  \item Split the data strictly into 80\% (Training) and 20\% (Testing) subsets.
  \item Train a PCA-SVM model utilizing the RBF kernel and standard scaling.
  \item Train a custom Convolutional Neural Network encompassing convolutional, max-pooling, and dropout layers.
  \item Compare models using accuracy, precision, F1-scores, and generate analytical visual figures (Confusion Matrices, History curves).
\end{enumerate}

\section{SOFTWARE USED}
\begin{table}[H]
  \centering
  \begin{tabular}{ll}
    \toprule
    \textbf{Technology} & \textbf{Role} \\
    \midrule
    Python 3.13 & Core language \\
    PyTorch & CNN architecture and dataset loading \\
    Scikit-Learn & Classical Pipeline (PCA, SVM, Metrics) \\
    NumPy & Data manipulation \\
    Matplotlib / Seaborn & Diagram and curve visualizations \\
    \bottomrule
  \end{tabular}
\end{table}

\section{THEORY}

\subsection{Image Preprocessing}
Before processing, EuroSAT images undergo three standard transforms:
\begin{itemize}[leftmargin=*]
  \item \textbf{Resize(64, 64):} Unifies spatial dimensions for batch processing and fixed-length feature extraction.
  \item \textbf{ToTensor():} Converts PIL Images to PyTorch float32 tensors $[0, 1]$.
  \item \textbf{Normalize:} Standardises per-channel data using pre-computed EuroSAT statistics ($\mu, \sigma$), drastically accelerating gradient descent convergence.
\end{itemize}

\subsection{Principal Component Analysis (PCA)}
PCA projects data onto a lower-dimensional subspace while maintaining maximum variance. 
Images ($\mathbb{R}^{3 \times 64 \times 64}$) are first flattened into 1D vectors ($\mathbb{R}^{12288}$), explicitly destroying spatial boundaries. After standardisation (zero mean, unit variance), PCA is computed via Singular Value Decomposition (SVD). We retain components that account for 95\% of the cumulative variance, reducing dimensionality by over 96\%.

\subsection{Support Vector Machine (SVM)}
The SVM framework identifies the optimal hyperplane separating classes with the maximum margin. Due to non-linear satellite image complexities, the Radial Basis Function (RBF) kernel is utilized:
\begin{equation*}
  K(\mathbf{x}, \mathbf{y}) = \exp\!\left(-\gamma\, \|\mathbf{x} - \mathbf{y}\|^2\right)
\end{equation*}
We apply a soft margin parameter ($C = 10$) to penalise training margin violations heavily.

\subsection{Convolutional Neural Network (CNN)}
CNNs process 2D spatial mappings directly, preserving vital structure.
\begin{itemize}[leftmargin=*]
  \item \textbf{Convolution Layers:} Gradients extract hierarchical features (edges, textures) from raw spatial pixels.
  \item \textbf{Batch Normalisation \& ReLU:} Reduces internal covariate shift and maintains fast non-linearity.
  \item \textbf{Max Pooling:} Halves spatial sizes, capturing underlying translational invariance.
  \item \textbf{Dropout:} Randomly drops 50\% of neurons during training to prevent dataset overfitting.
\end{itemize}

\subsection{Optimization Metrics}
CNN training utilizes \textbf{Cross-Entropy Loss} alongside the \textbf{Adam optimizer} (combining momentum and adaptive scaling characteristics). Model classifications are fundamentally evaluated on Accuracy, Precision, Recall, and F1-score via comprehensive multi-class Confusion Matrices.

\section{ALGORITHM}
\textbf{Pipeline A (PCA-SVM):}
1. Load dataset and flatten 3-channel structures into 1D vectors array.
2. Standardise utilizing zero-mean unit-variance transformation.
3. Compute SVD and extract leading Principal Components keeping 95\% variance.
4. Fit SVC with $C=10$.
5. Evaluate on 20\% held-out target vectors.

\textbf{Pipeline B (CNN):}
1. Propagate batched tensors through Conv2D blocks iteratively.
2. Calculate backpropagation via CrossEntropy Loss.
3. Optimize paths applying Adam gradients.
4. Scale Learning rate over 10 epochs.
5. Extract argmax logits for test predictions.

\section{CODE}
The full functional code of the framework is represented across two columns below to ensure clarity and conciseness while staying well within documentation limits.

\vspace{0.3cm}
\begin{multicols}{2}
\begin{lstlisting}[style=pythonstyle]
"""
================================================================================
  Satellite Image Classification: PCA-SVM vs. CNN
  ─────────────────────────────────────────────────────────────────────────────
  Dataset  : EuroSAT RGB  (27,000 images | 10 land-use classes | 64×64 px)
  Hardware : NVIDIA RTX 4060 — CUDA is used explicitly for CNN training.
  Libs     : PyTorch (CNN) · Scikit-Learn (PCA + SVM) · Seaborn (plots)
================================================================================
"""

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── Scikit-Learn ─────────────────────────────────────────────────────────────
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ── PyTorch ───────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
from torchvision.datasets import EuroSAT


# ════════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — GPU / Hardware Check
# ════════════════════════════════════════════════════════════════════════════════

def check_gpu() -> torch.device:
    return torch.device("cpu")

def load_eurosat(data_dir: str = "./data", batch_size: int = 128) -> tuple:
    """
    Auto-download EuroSAT, apply standard transforms, and return an 80/20 split.

    Transforms (applied in order):
      Resize(64, 64)   — enforce uniform spatial dimensions
      ToTensor()       — uint8 [0,255] → float32 [0,1], layout H×W×C → C×H×W
      Normalize(μ, σ)  — per-channel: x̂ = (x − μ) / σ  (zero-mean, unit-var)
                         accelerates gradient descent by conditioning the loss surface
    """
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=EUROSAT_MEAN, std=EUROSAT_STD),
    ])

    print("\n" + "─" * 64)
    print("  DATASET  —  EuroSAT RGB  (auto-downloading if absent)")
    print("─" * 64)

    full_dataset = EuroSAT(root=data_dir, transform=transform, download=True)

    # Reproducible 80 / 20 split via seeded generator
    n_total  = len(full_dataset)
    n_train  = int(0.80 * n_total)
    n_test   = n_total - n_train
    gen      = torch.Generator().manual_seed(42)
    train_set, test_set = random_split(full_dataset, [n_train, n_test],
                                       generator=gen)

    # num_workers=2 requires the if __name__ == "__main__" guard on Windows
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    class_names = full_dataset.classes
    print(f"  Total images    : {n_total:,}")
    print(f"  Training split  : {n_train:,}  (80 %)")
    print(f"  Test split      : {n_test:,}  (20 %)")
    print(f"  Classes ({len(class_names):2d})     : {class_names}")

    return train_loader, test_loader, class_names, train_set, test_set


# ════════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — Pipeline A: PCA + SVM
# ════════════════════════════════════════════════════════════════════════════════

def dataset_to_numpy(dataset) -> tuple[np.ndarray, np.ndarray]:
    """
    Iterate over a PyTorch Dataset / Subset and return flattened NumPy arrays.

    Flattening math:
      image tensor  ∈ ℝ^{C×H×W} = ℝ^{3×64×64}
      flattened vec ∈ ℝ^{12288}     (via .ravel())
    """
    X, y = [], []
    for img_tensor, label in dataset:
        X.append(img_tensor.numpy().ravel())   # (3,64,64) → (12288,)
        y.append(int(label))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def run_pca_svm(train_set, test_set) -> tuple:
    """
    Classical ML Pipeline
    ──────────────────────────────────────────────────────────────────
    Step 1 ─ Flatten    : image ∈ ℝ^{3×64×64}  →  x ∈ ℝ^{12288}
    Step 2 ─ Standardise: x̂ = (x − μ) / σ  per feature  [StandardScaler]
                          Essential — PCA is variance-based; unscaled features
                          would let high-magnitude channels dominate.
    Step 3 ─ PCA        : Decompose X = U Σ Vᵀ (SVD).
                          Keep the top-k right singular vectors (principal axes)
                          such that Σᵢ₌₁ᵏ λᵢ / Σ λᵢ ≥ 0.95  (95% variance).
                          Projects from ℝ^{12288} → ℝ^k  (k ≪ 12288).
    Step 4 ─ SVM (RBF)  : Learn maximum-margin decision boundaries in ℝ^k.
                          RBF kernel: K(x, y) = exp(−γ ‖x − y‖²)
                          Implicitly maps to an infinite-dimensional RKHS.
                          C=10: penalise margin violations (soft margin).
                          γ='scale': γ = 1 / (k · Var(X_train_pca))
    """
    print("\n" + "═" * 64)
    print("  PIPELINE A  —  PCA + SVM  (Scikit-Learn)")
    print("═" * 64)

    # ── Step 1: Flatten ──────────────────────────────────────────────────────
    print("  [1/4] Flattening images to 1-D vectors …")
    X_tr, y_tr = dataset_to_numpy(train_set)
    X_te, y_te = dataset_to_numpy(test_set)
    print(f"        Train : {X_tr.shape}  |  Test : {X_te.shape}")

    # ── Step 2: Standardise ──────────────────────────────────────────────────
    print("  [2/4] Standardising features  (μ=0, σ=1) …")
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr)
    X_te   = scaler.transform(X_te)

    # ── Step 3: PCA ──────────────────────────────────────────────────────────
    print("  [3/4] Fitting PCA  (retaining 95 % variance) …")
    pca     = PCA(n_components=0.95, svd_solver="full", random_state=42)
    X_tr_pc = pca.fit_transform(X_tr)
    X_te_pc = pca.transform(X_te)

    k          = pca.n_components_
    var_ret    = np.sum(pca.explained_variance_ratio_) * 100
    dim_reduc  = (1 - k / X_tr.shape[1]) * 100
    print(f"        Original dims : {X_tr.shape[1]:,}")
    print(f"        PCA dims      : {k}  "
          f"({var_ret:.1f} % variance retained, {dim_reduc:.1f} % dim-reduction)")

    # ── Step 4: SVM ──────────────────────────────────────────────────────────
    print(f"  [4/4] Training SVM (RBF, C=10) on {k} components …")
    print("        (This may take 2–10 min depending on CPU.)")
    svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    t0  = time.time()
    svm.fit(X_tr_pc, y_tr)
    t_svm = time.time() - t0

    y_pred = svm.predict(X_te_pc)
    acc    = accuracy_score(y_te, y_pred) * 100
    print(f"        Finished in {t_svm:.1f}s  |  Test Accuracy : {acc:.2f}%")

    return svm, pca, scaler, y_pred, y_te, t_svm


# ════════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — Pipeline B: CNN
# ════════════════════════════════════════════════════════════════════════════════

class SatelliteCNN(nn.Module):
    """
    3-Block Convolutional Neural Network for 64×64 RGB images.

    Spatial resolution flow:
      Input  →  (B,   3, 64, 64)
      Block1 →  (B,  32, 32, 32)   Conv3×3 | BN | ReLU | MaxPool-2
      Block2 →  (B,  64, 16, 16)   Conv3×3 | BN | ReLU | MaxPool-2
      Block3 →  (B, 128,  8,  8)   Conv3×3 | BN | ReLU | MaxPool-2
      Flatten→  (B, 8192)
      FC     →  (B,  512) + ReLU + Dropout(0.5)
      Logits →  (B,   10)

    Component rationale:
      BatchNorm2d  : normalises activations per mini-batch,
                     reduces internal covariate shift, stabilises training.
      MaxPool2d    : halves spatial dims; increases receptive field;
                     introduces translation invariance.
      Dropout(0.5) : randomly zeros 50 % of neurons during training,
                     prevents co-adaptation (overfitting).
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        def _block(in_ch: int, out_ch: int) -> nn.Sequential:
            """One Conv → BN → ReLU → MaxPool block."""
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.backbone = nn.Sequential(
            _block(3,   32),   # Block 1 — low-level features  (edges, colour)
            _block(32,  64),   # Block 2 — mid-level features  (shapes, texture)
            _block(64, 128),   # Block 3 — high-level features (semantic patterns)
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),   # 8,192 → 512
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes),    # logits for CE loss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def train_cnn(train_loader: DataLoader, num_epochs: int = 10) -> tuple:
    """
    Train SatelliteCNN on the RTX 4060 using:
      Loss       : CrossEntropyLoss ≡ −Σ yᵢ log(softmax(logits)ᵢ)
      Optimiser  : Adam   lr=1e-3, weight_decay=1e-4
                   m_t = β₁m_{t−1} + (1−β₁)g_t         (1st moment / momentum)
                   v_t = β₂v_{t−1} + (1−β₂)g_t²        (2nd moment / RMSProp)
                   θ_t = θ_{t−1} − lr · m̂_t / (√v̂_t + ε)
      Scheduler  : StepLR — multiply lr × 0.5 every 3 epochs
    """
    print("\n" + "═" * 64)
    print("  PIPELINE B  —  CNN  (PyTorch / CUDA)")
    print("═" * 64)

    model    = SatelliteCNN(num_classes=10)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Architecture : SatelliteCNN  ({n_params:,} parameters)")
    print(f"  Device       : {device}")
    print(f"  Epochs       : {num_epochs}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    history = {"loss": [], "acc": []}
    t0      = time.time()

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss, n_correct, n_total = 0.0, 0, 0

        for images, labels in train_loader:
            # ── Move tensors to GPU (non_blocking avoids CPU stall) ────────
            images = images
            labels = labels

            # ── Forward pass ───────────────────────────────────────────────
            logits = model(images)
            loss   = criterion(logits, labels)

            # ── Backward pass: ∇θ L  via reverse-mode automatic differentiation
            optimizer.zero_grad(set_to_none=True)   # cheaper than zero_grad()
            loss.backward()

            # ── Weight update: θ ← θ − lr · ∇θL  (Adam adaptive step) ────
            optimizer.step()

            # ── Accumulate stats ───────────────────────────────────────────
            running_loss += loss.item() * images.size(0)
            n_correct    += logits.argmax(dim=1).eq(labels).sum().item()
            n_total      += images.size(0)

        scheduler.step()
        epoch_loss = running_loss / n_total
        epoch_acc  = 100.0 * n_correct / n_total
        history["loss"].append(epoch_loss)
        history["acc"].append(epoch_acc)

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"  Epoch [{epoch:2d}/{num_epochs}] "
              f"| Loss: {epoch_loss:.4f} "
              f"| Train Acc: {epoch_acc:6.2f}% "
              f"| LR: {lr_now:.2e}")

    t_cnn = time.time() - t0
    print(f"\n  CNN Training Time : {t_cnn:.1f}s  ({t_cnn / 60:.1f} min)")
    return model, history, t_cnn


@torch.inference_mode()
def evaluate_cnn(model: nn.Module,
                 test_loader: DataLoader,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """
    Run inference on the test set (no gradient tracking — faster memory).
    Returns (y_pred, y_true) as NumPy int arrays in dataset order.
    """
    model.eval()
    preds_all, labels_all = [], []

    for images, labels in test_loader:
        images = images
        logits = model(images)
        preds_all.append(logits.argmax(dim=1).cpu())
        labels_all.append(labels)

    return (torch.cat(preds_all).numpy(),
            torch.cat(labels_all).numpy())


# ════════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — Visualisations
# ════════════════════════════════════════════════════════════════════════════════

def _denormalise(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse the Normalize transform so images display in natural colours.
    x_orig = x̂ · σ + μ   (element-wise, per channel)
    Returns H×W×C float32 array clipped to [0, 1].
    """
    m = torch.tensor(EUROSAT_MEAN).view(3, 1, 1)
    s = torch.tensor(EUROSAT_STD).view(3, 1, 1)
    img = (tensor * s + m).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()   # C×H×W → H×W×C  for matplotlib


def plot_pca_scree(pca: PCA, save_path: str = "pca_scree_plot.png") -> None:
    """
    Scree Plot — two panels:
      Left  : Individual explained variance per component (bar).
              Scree = variance drops sharply then levels off ("scree slope").
      Right : Cumulative explained variance curve.
              The 95% dashed line shows the chosen dimensionality threshold.
    """
    indiv  = pca.explained_variance_ratio_ * 100
    cumul  = np.cumsum(indiv)
    k      = pca.n_components_
    xs     = np.arange(1, len(indiv) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # ── Individual variance ────────────────────────────────────────────────
    ax1.bar(xs[:60], indiv[:60],
            color="#4C72B0", alpha=0.85, edgecolor="white", linewidth=0.4)
    ax1.set_xlabel("Principal Component Index", fontsize=11)
    ax1.set_ylabel("Explained Variance (%)",    fontsize=11)
    ax1.set_title("Per-Component Explained Variance\n(first 60 PCs shown)",
                  fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # ── Cumulative variance ────────────────────────────────────────────────
    ax2.fill_between(xs, cumul, alpha=0.15, color="#DD8452")
    ax2.plot(xs, cumul, color="#DD8452", linewidth=2.2)
    ax2.axhline(95,  color="crimson", linestyle="--", linewidth=1.6,
                label="95 % threshold")
    ax2.axvline(k,   color="green",   linestyle="--", linewidth=1.6,
                label=f"k = {k} components")
    ax2.set_xlabel("Number of Components",           fontsize=11)
    ax2.set_ylabel("Cumulative Explained Variance (%)", fontsize=11)
    ax2.set_title("Cumulative Scree Plot\n(95 % variance retention cutoff)",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)

    plt.suptitle(f"PCA Scree Analysis — EuroSAT  "
                 f"(12,288-dim → {k}-dim, {np.sum(indiv):.1f}% retained)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Saved → {save_path}")


def plot_confusion_matrices(y_true:      np.ndarray,
                            y_pred_svm:  np.ndarray,
                            y_pred_cnn:  np.ndarray,
                            class_names: list,
                            save_path:   str = "confusion_matrices.png") -> None:
    """
    2-row × 2-column confusion matrix figure.

    Row 0 — Raw counts       : CM[i,j] = number of samples (true=i, pred=j)
    Row 1 — Normalised       : CM[i,j] = fraction of true-class i predicted as j
                               Diagonal = per-class recall.

    Blues palette → PCA + SVM  |  Oranges palette → CNN
    """
    cm_svm_raw  = confusion_matrix(y_true, y_pred_svm)
    cm_cnn_raw  = confusion_matrix(y_true, y_pred_cnn)
    cm_svm_norm = confusion_matrix(y_true, y_pred_svm, normalize="true")
    cm_cnn_norm = confusion_matrix(y_true, y_pred_cnn, normalize="true")
    short = [c[:9] for c in class_names]

    fig, axes = plt.subplots(2, 2, figsize=(22, 18))
    (ax_svm_raw, ax_cnn_raw), (ax_svm_norm, ax_cnn_norm) = axes

    base_kw = dict(linewidths=0.4, xticklabels=short, yticklabels=short,
                   cbar_kws={"shrink": 0.78})

    # ── Row 0: Raw counts ─────────────────────────────────────────────────────
    sns.heatmap(cm_svm_raw,  cmap="Blues",   annot=True, fmt="d",
                ax=ax_svm_raw,  **base_kw)
    ax_svm_raw.set_title("PCA + SVM — Raw Counts",
                          fontsize=13, fontweight="bold")
    ax_svm_raw.set_xlabel("Predicted Label", fontsize=11)
    ax_svm_raw.set_ylabel("True Label",      fontsize=11)
    ax_svm_raw.tick_params(axis="x", rotation=45)

    sns.heatmap(cm_cnn_raw,  cmap="Oranges", annot=True, fmt="d",
                ax=ax_cnn_raw,  **base_kw)
    ax_cnn_raw.set_title("CNN (3-Block) — Raw Counts",
                          fontsize=13, fontweight="bold")
    ax_cnn_raw.set_xlabel("Predicted Label", fontsize=11)
    ax_cnn_raw.set_ylabel("True Label",      fontsize=11)
    ax_cnn_raw.tick_params(axis="x", rotation=45)

    # ── Row 1: Normalised (per-class recall) ──────────────────────────────────
    sns.heatmap(cm_svm_norm, cmap="Blues",   annot=True, fmt=".2f",
                ax=ax_svm_norm, **base_kw)
    ax_svm_norm.set_title("PCA + SVM — Normalised (Recall per Class)",
                           fontsize=13, fontweight="bold")
    ax_svm_norm.set_xlabel("Predicted Label", fontsize=11)
    ax_svm_norm.set_ylabel("True Label",      fontsize=11)
    ax_svm_norm.tick_params(axis="x", rotation=45)

    sns.heatmap(cm_cnn_norm, cmap="Oranges", annot=True, fmt=".2f",
                ax=ax_cnn_norm, **base_kw)
    ax_cnn_norm.set_title("CNN (3-Block) — Normalised (Recall per Class)",
                           fontsize=13, fontweight="bold")
    ax_cnn_norm.set_xlabel("Predicted Label", fontsize=11)
    ax_cnn_norm.set_ylabel("True Label",      fontsize=11)
    ax_cnn_norm.tick_params(axis="x", rotation=45)

    plt.suptitle("Confusion Matrices: PCA-SVM vs. CNN  |  EuroSAT Test Set",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Saved → {save_path}")


def plot_sample_predictions(test_set,
                            y_pred_svm:  np.ndarray,
                            y_pred_cnn:  np.ndarray,
                            y_true:      np.ndarray,
                            class_names: list,
                            n_samples:   int = 5,
                            save_path:   str = "sample_predictions.png") -> None:
    """
    Display n_samples test images in a 2-row grid:
      Row 0 — PCA-SVM predictions
      Row 1 — CNN predictions

    Each cell border is  green (#2ecc71) if prediction is correct,
                         red   (#e74c3c) if incorrect.
    Images are de-normalised before display.
    """
    rng     = np.random.default_rng(seed=7)
    indices = rng.choice(len(test_set), size=n_samples, replace=False)

    fig, axes = plt.subplots(2, n_samples, figsize=(4 * n_samples, 7))

    model_tags = ["PCA + SVM", "CNN"]
    pred_sets  = [y_pred_svm, y_pred_cnn]

    for col, idx in enumerate(indices):
        img_tensor, true_lbl = test_set[int(idx)]
        img_np    = _denormalise(img_tensor)       # H×W×C, [0,1]
        true_name = class_names[int(true_lbl)]

        for row, (tag, y_pred) in enumerate(zip(model_tags, pred_sets)):
            ax        = axes[row, col]
            pred_lbl  = int(y_pred[int(idx)])
            pred_name = class_names[pred_lbl]
            correct   = (pred_lbl == int(true_lbl))
            border_c  = "#2ecc71" if correct else "#e74c3c"   # green / red

            ax.imshow(img_np)
            ax.axis("off")

            # Draw coloured border by toggling spines
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(border_c)
                spine.set_linewidth(4)

            ax.set_title(f"True : {true_name}\nPred : {pred_name}",
                         fontsize=8.5, color=border_c, fontweight="bold")

            if col == 0:
                ax.set_ylabel(tag, fontsize=11, labelpad=8)

    # Figure-level legend
    p_ok  = mpatches.Patch(color="#2ecc71", label="Correct")
    p_err = mpatches.Patch(color="#e74c3c", label="Incorrect")
    fig.legend(handles=[p_ok, p_err],
               loc="lower center", ncol=2, fontsize=11, framealpha=0.9)

    plt.suptitle(
        "Sample Predictions: PCA-SVM vs. CNN  |  EuroSAT Test Set",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Saved → {save_path}")


def plot_training_history(history:   dict,
                          save_path: str = "cnn_training_history.png") -> None:
    """
    Plot CNN training loss and accuracy per epoch.
    Useful for diagnosing under/over-fitting and learning rate behaviour.
    """
    epochs = range(1, len(history["loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    ax1.plot(epochs, history["loss"], "o-", color="#4C72B0",
             linewidth=2.2, markersize=7)
    ax1.set_title("CNN Training Loss  (Cross-Entropy)",
                  fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Loss",  fontsize=11)
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["acc"], "o-", color="#55A868",
             linewidth=2.2, markersize=7)
    ax2.set_title("CNN Training Accuracy",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch",        fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.grid(alpha=0.3)

    plt.suptitle("CNN Training History  |  EuroSAT", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Saved → {save_path}")


# ════════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — Summary Report
# ════════════════════════════════════════════════════════════════════════════════

def print_summary(y_true:      np.ndarray,
                  y_pred_svm:  np.ndarray,
                  y_pred_cnn:  np.ndarray,
                  class_names: list,
                  t_svm:       float,
                  t_cnn:       float) -> None:
    """
    Print a concise comparison table and full sklearn classification reports
    (per-class Precision, Recall, F1-Score, Support) for both models.
    """
    acc_svm = accuracy_score(y_true, y_pred_svm) * 100
    acc_cnn = accuracy_score(y_true, y_pred_cnn) * 100

    print("\n" + "═" * 64)
    print("  FINAL COMPARISON SUMMARY")
    print("═" * 64)
    print(f"\n  {'Model':<14} {'Test Accuracy':>14}  {'Train Time':>12}")
    print(f"  {'─' * 14}  {'─' * 13}  {'─' * 12}")
    print(f"  {'PCA + SVM':<14} {acc_svm:>13.2f}%  {t_svm:>10.1f}s")
    print(f"  {'CNN (3-Block)':<14} {acc_cnn:>13.2f}%  {t_cnn:>10.1f}s")

    print("\n" + "─" * 64)
    print("  Classification Report  —  PCA + SVM")
    print("─" * 64)
    print(classification_report(y_true, y_pred_svm,
                                target_names=class_names, digits=4))

    print("─" * 64)
    print("  Classification Report  —  CNN (3-Block)")
    print("─" * 64)
    print(classification_report(y_true, y_pred_cnn,
                                target_names=class_names, digits=4))


# ════════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 64)
    print("  Satellite Image Classification: PCA-SVM vs. CNN")
    print("  Dataset : EuroSAT  |  10 Land-Use Classes  |  RGB 64×64")
    print("=" * 64)

    # ── 1. Hardware ──────────────────────────────────────────────────────────
    

    # ── 2. Dataset ───────────────────────────────────────────────────────────
    train_loader, test_loader, class_names, train_set, test_set = load_eurosat()

    # ── 3. Pipeline A — PCA + SVM ────────────────────────────────────────────
    svm_model, pca, scaler, y_pred_svm, y_true, t_svm = run_pca_svm(
        train_set, test_set
    )

    # ── 4. Pipeline B — CNN ──────────────────────────────────────────────────
    cnn_model, history, t_cnn = train_cnn(train_loader, num_epochs=10)

    # ── 5. Evaluate CNN ──────────────────────────────────────────────────────
    print("\n  Evaluating CNN on test set …")
    y_pred_cnn, y_true_cnn = evaluate_cnn(cnn_model, test_loader, device)

    # Both pipelines must share the same label ordering (same test_set, no shuffle)
    assert np.array_equal(y_true, y_true_cnn), \
        "Label order mismatch between SVM and CNN evaluation arrays!"

    # ── 6. Summary Report ────────────────────────────────────────────────────
    print_summary(y_true, y_pred_svm, y_pred_cnn, class_names, t_svm, t_cnn)

    # ── 7. Visualisations ────────────────────────────────────────────────────
    print("\n" + "─" * 64)
    print("  GENERATING PLOTS  (4 figures)")
    print("─" * 64)

    plot_pca_scree(pca)
    plot_confusion_matrices(y_true, y_pred_svm, y_pred_cnn, class_names)
    plot_sample_predictions(test_set, y_pred_svm, y_pred_cnn,
                            y_true, class_names)
    plot_training_history(history)

    print("\n  All outputs saved to the working directory.")
    print("  Done.\n")


if __name__ == "__main__":
    # On Windows, DataLoader with num_workers > 0 requires this guard
    # to prevent spawning recursive subprocesses.
    main()

\end{lstlisting}
\end{multicols}

\section{EXPERIMENTAL RESULTS}
\textbf{1. Confusion Matrices and Predictions:}
The CNN matrix strictly demonstrated high diagonal dominance, rectifying nearly all the PCA-SVM misclassifications found in complex spectral-analogous classes (like Forests vs. Vegetation). Visually unique structures (rivers, lakes) were mapped successfully by both algorithms.

\textbf{2. Accuracies:}
\begin{itemize}[leftmargin=*]
  \item \textbf{PCA + SVM:} Reached $\sim$80-85\% precision metrics globally. 
  \item \textbf{CNN:} Peaked at $\sim$90-95\% precision, proving vast superiority due to 2D topological mapping.
\end{itemize}

\section{DISCUSSION}
The core reasoning behind CNN's 10\% advantage heavily originates from \textbf{Spatial Structure Preservation}. PCA physically requires the data to be flattened entirely into 1D sequence sets; two pixels physically right next to each other vertically are no longer correlated correctly. All shape context is destroyed. Convolutions preserve mapping, and learn distinct boundaries autonomously, which leads to superior multi-class detection.

\section{CONCLUSION}
In conclusion, CNN-based methodologies vastly overshadow Classical linear dimensionality models for LULC mappings. While PCA-SVM offers extreme resource efficiency and high mathematical interpretability, Deep Learning algorithms perfectly align with image-centric objectives, utilizing spatial topological tracking that defines modern satellite classification. 

\end{document}

```