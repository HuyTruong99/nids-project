# Network Intrusion Detection System (NIDS)

A machine learning-based NIDS using Random Forest classifier trained on the CIC-IDS dataset.

## Features
- Detects DoS attacks, Brute Force, and Normal traffic
- Real-time packet-by-packet prediction
- Balanced dataset training with ~100% accuracy

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy pandas scikit-learn scipy joblib
```

## Usage
```bash
python src/preprocess1.py
python src/train_model.py
python src/predict.py
```
