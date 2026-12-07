# Sales & Demand Forecasting for Businesses

**Future Interns – Machine Learning Task 1**

## Overview

A machine learning project that analyzes historical retail transactions and forecasts future daily sales revenue using time-based features and regression models.

## Problem Statement

To predict future sales revenue using historical retail data, helping businesses plan inventory, staffing, and purchasing.

## Dataset

**UCI Online Retail Dataset**

- Source: https://archive.ics.uci.edu/dataset/352/online+retail
- Original transactions: 541,909
- Period: December 2010 – December 2011

Download and extract the dataset into `data/raw/`. The pipeline expects `data/raw/Online Retail.xlsx`.

```powershell
New-Item -ItemType Directory -Force -Path "data\raw" | Out-Null
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/352/online+retail.zip" -OutFile "data\raw\online_retail.zip"
Expand-Archive -Path "data\raw\online_retail.zip" -DestinationPath "data\raw" -Force
```

The processed daily sales data is included in the repository. Raw data and trained model files are excluded.

## Technologies Used

- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook, pytest

## Project Structure

```text
FUTURE_ML_01/
├── data/
├── notebooks/
├── src/
├── models/
├── outputs/
├── tests/
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## Methodology

1. **Preprocessing:** Removed duplicates, cancelled transactions, invalid dates, and non-positive values.
2. **Feature Engineering:** Created date-based features, lag values, and rolling averages using past observations.
3. **Models:** Naive Forecast, Linear Regression, Random Forest, and Extra Trees.
4. **Evaluation:** Chronological holdout testing using MAE, RMSE, MAPE, and R².
5. **Forecasting:** Recursive prediction of future daily sales revenue.

## Model Results

| Model | One-step MAE (£) | Recursive MAE (£) |
|---|---:|---:|
| Extra Trees | 12,943.92 | 13,123.94 |
| Random Forest | 15,047.74 | 15,028.20 |
| Linear Regression | 16,521.53 | 18,880.94 |
| Naive | 29,825.09 | 26,740.42 |

**Selected Model:** Extra Trees Regressor

### 30-Day Forecast

- Period: 10 December 2011 – 8 January 2012
- Predicted total revenue: **£1,201,174.19**
- Average daily revenue: **£40,039.14**

These are model estimates, not guaranteed results.

## Installation

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the Project

Download and extract the dataset using the commands in the Dataset section, then run:

```bash
python main.py
```

Generate a 30-day forecast:

```bash
python main.py --horizon 30
```

## Run Tests

```bash
pytest -q
```

## Run Dashboard

```bash
streamlit run app.py
```

The Streamlit dashboard provides historical sales analysis, future forecasts, model performance, and business insights. Run the ML pipeline first to generate future forecasts on a fresh clone.

## Limitations

- Forecasts use historical aggregate revenue.
- External factors such as holidays and promotions are not included.
- Longer recursive forecasts may accumulate errors.

## Acknowledgements

- UCI Machine Learning Repository
- Dr. Daqing Chen
- Future Interns

## License

MIT License.
