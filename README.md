# Retail Sales Forecasting

A machine learning application for retail sales prediction and forecasting using multiple datasets, tree-based ensemble models, and an interactive Streamlit dashboard.

## Project Structure

```text
VS-Code/
├── app.py                          # Main Streamlit forecasting dashboard
├── train_models.py                 # CLI script to train & save models into models/
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
├── README.md                       # Project documentation
│
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server configuration
│
├── data/
│   ├── accounts.csv                # Customer account information
│   ├── orders.csv                  # Sales transaction data
│   ├── region.csv                  # Regional lookup table
│   ├── sales_reps.csv              # Sales representative details
│   ├── web_events.csv              # Web activity tracking
│   └── splits/                     # Pre-split 80-10-10 train/val/test CSVs + report
│
├── models/                         # Saved trained models & metadata
│   ├── gradient_boosting.pkl       # Trained order-level Gradient Boosting model
│   ├── random_forest.pkl           # Trained order-level Random Forest model
│   ├── model_metadata.json         # Splits, encodings, metrics & backtest results
│   └── other_models/               # Monthly forecasting trend + residual models
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py            # Data loading, cleaning & feature engineering
│   ├── forecasting.py              # Model training, saving, loading & prediction
│   └── visualization.py            # Plotly charts & dashboard visuals
│
├── frontend/                       # Static HTML/CSS frontend & design assets
│   ├── index.html
│   ├── login.html
│   ├── join.html
│   ├── account-recovery.html
│   └── Assets/                     # Frontend design docs & mockup images
│
├── assets/
│   ├── screenshots/                # Project & dashboard screenshots
│   └── ppt-images/                 # Presentation slide images (28 PNGs)
│
├── docs/                           # Track-record reports, guides & model_comparison_results.csv
└── legacy/                         # Previous scripts & v1–v3 Streamlit dashboards
```

## Datasets Used

All five core datasets live in `data/`:
- `orders.csv` (4,050 rows) — Sales transactions with timestamps, product quantities, and amounts (`total_amt_usd`)
- `accounts.csv` (351 rows) — Customer accounts with coordinates and assigned sales reps
- `sales_reps.csv` (50 rows) — Sales representative details and region mapping
- `region.csv` (4 rows) — Geographic regions (Northeast, Midwest, Southeast, West)
- `web_events.csv` (8,273 rows) — Account web events and channels

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model Evaluation Track Record

Previous model comparison results are preserved in [`docs/model_comparison_results.csv`](docs/model_comparison_results.csv) and [`docs/Context.md`](docs/Context.md):

| Model | Train R² | Val R² | Test R² | Test RMSE | Note |
|---|---|---|---|---|---|
| Gradient Boosting | 1.0000 | 0.9475 | 0.6979 | $8,219.28 | Selected winner |
| Random Forest | 0.9824 | 0.9438 | 0.6787 | $8,476.34 | Strong runner-up |
| XGBoost | 1.0000 | 0.8126 | 0.3924 | $11,657.26 | Overfit |
| Prophet | N/A | -0.0660 | -0.0128 | $15,050.22 | Poor fit for transaction data |
| Linear Regression | 1.0000 | 1.0000 | 1.0000 | $0.00 | Flagged for leakage |

## License

MIT License

## Author

Nityam A. Patel
