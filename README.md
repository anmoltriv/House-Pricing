# House Price Prediction (Intermediate Project)

This is a clean intermediate-level ML project using the **Boston Housing** dataset.

## What it includes
- Load Boston Housing data from OpenML (cached locally after first run)
- Basic feature engineering (5 extra features)
- Baseline: Linear Regression
- Main model: Random Forest (light hyperparameter tuning)
- 5-fold cross-validation
- Metrics + top-5 feature importance plot

## Tech
- Python
- scikit-learn
- pandas
- NumPy
- Matplotlib

## Project files
- `run.py` -> main script
- `src/data_loading.py` -> dataset loading + caching
- `src/train.py` -> training pipeline
- `reports/metrics.json` -> saved metrics
- `reports/figures/top_5_feature_importance.png` -> plot
- `models/best_random_forest.joblib` -> trained model

## Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

## Notes
- First run needs internet to download from OpenML.
- Next runs use local cache in `data/boston_housing.csv`.
