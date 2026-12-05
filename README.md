# HTRU2 Pulsar Classification with a Multilayer Perceptron

A reproducible machine-learning project that uses a PyTorch multilayer perceptron (MLP) to classify pulsar candidates in the HTRU2 dataset.

## Project overview

Pulsars are rapidly rotating neutron stars that emit periodic radio signals. In pulsar surveys, most detected candidates are caused by radio-frequency interference or noise. This project explores binary classification of pulsar candidates using eight statistical features from the HTRU2 dataset.

The dataset contains **17,898 examples**:
- **1,639 pulsar candidates** (class 1)
- **16,259 non-pulsar candidates** (class 0)

The classes are imbalanced, so the notebook includes an experiment using a positive-class weight in the loss function and compares it with an unweighted training run.

## Repository contents

| File | Description |
|---|---|
| `PulsarMLP.ipynb` | Data exploration, preprocessing, model training, validation and testing |
| `HTRU_2.arff` | HTRU2 dataset in ARFF format |
| `HTRU_2.csv` | HTRU2 dataset in CSV format |
| `pulsar_mlp.pth` | Saved PyTorch model state dictionary |
| `Readme.txt` | Dataset documentation supplied with the HTRU2 files |
| `requirements.txt` | Python package dependencies |

## Model

The notebook defines a fully connected MLP with this architecture:

```text
8 input features
      |
Linear(8, 16) + ReLU
      |
Linear(16, 8) + ReLU
      |
Linear(8, 1)
      |
Sigmoid (for probability inference)
```

Training configuration in the notebook:
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 50
- Batch size: 32
- Loss: `BCEWithLogitsLoss`
- Classification threshold: 0.5
- Train / validation / test split: 70% / 10% / 20%

The weighted experiment calculates `pos_weight` from the training split to account for the minority positive class. A second model is trained without this weight for comparison.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/sajnasri/HTRU2_Pulsar_MLP_Project.git
cd HTRU2_Pulsar_MLP_Project
```

### 2. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt)**
```bat
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook PulsarMLP.ipynb
```

Run the notebook cells from top to bottom. The dataset files should remain in the repository root, alongside the notebook.

## Evaluation

The notebook evaluates the classifier using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

For an imbalanced dataset, accuracy alone can be misleading. Consider precision and recall alongside F1-score and the confusion matrix when interpreting the results.

No performance figures are stated here because results should be regenerated and checked from a clean run of the notebook before being reported.

## Reproducibility and saved artifacts

The notebook uses a fixed random seed for the data split and random-number generators. It saves:
- `pulsar_mlp.pth`: trained model parameters
- `scaler.joblib`: fitted feature standardizer required to preprocess new samples consistently

The saved model weights alone are not sufficient for inference; new data must be transformed using the same fitted scaler and the model architecture defined in the notebook.

## Dataset citation

The dataset documentation asks users to cite the HTRU2 dataset DOI and the following paper:

R. J. Lyon, B. W. Stappers, S. Cooper, J. M. Brooke, and J. D. Knowles, “Fifty Years of Pulsar Candidate Selection: From simple filters to a new principled real-time classification approach,” *Monthly Notices of the Royal Astronomical Society*, 2016.

Please consult `Readme.txt` for the dataset description, acknowledgements and references. Verify the dataset's redistribution terms before reusing or redistributing the data.

## Limitations

- This is an educational/research classification experiment, not an operational pulsar-search system.
- The dataset is imbalanced.
- The classification threshold is fixed at 0.5 in the current notebook; threshold selection should be justified for the intended application.
- Results can vary if the training procedure, software versions or random settings change.

## Author

**sajnasri**

