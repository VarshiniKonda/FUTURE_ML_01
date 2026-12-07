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

The raw dataset is excluded from GitHub. Download and extract it into `data/raw/`. The pipeline expects `data/raw/Online Retail.xlsx`.

```powershell
New-Item -ItemType Directory -Force -Path "data\raw" | Out-Null
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/352/online+retail.zip" -OutFile "data\raw\online_retail.zip"
Expand-Archive -Path "data\raw\online_retail.zip" -DestinationPath "data\raw" -Force
```

The processed daily sales dataset is included in the repository.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- pytest

## Project Structure

```text
FUTURE_ML_01/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
├── models/
├── outputs/
│   ├── visualizations/
│   └── reports/
├── tests/
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## Data Preprocessing

- Removed duplicate and cancelled transactions.
- Handled missing and invalid dates.
- Removed non-positive quantities and unit prices.
- Calculated revenue using Quantity × Unit Price.
- Aggregated revenue by day and filled missing dates with zero.

## Exploratory Data Analysis

Analyzed daily and monthly revenue, sales distribution, weekday patterns, and top-selling products using visualizations.

## Feature Engineering

Created time-based features, lag features (1, 7, 14, and 30 days), and rolling averages (7, 14, and 30 days). All rolling features use past observations only to avoid data leakage.

## Machine Learning Models

The project compares four forecasting approaches:

- Naive Forecast
- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor

**Selected Model:** Extra Trees Regressor, based on the lowest recursive holdout MAE.

## Model Evaluation

Models are evaluated using chronological train-test splitting.

Two evaluation methods are used:

- **One-step-ahead:** Uses actual previous sales observations to predict each test day.
- **Recursive evaluation:** Uses previous predictions to generate subsequent forecasts.

Evaluation metrics include MAE, RMSE, MAPE, and R².

## Results

- Original transactions: 541,909
- Valid transactions after cleaning: 524,878
- Daily observations: 374
- Training days: 314
- Test days: 30

### Model Comparison

| Model | One-step MAE (£) | Recursive MAE (£) | Recursive RMSE (£) |
|---|---:|---:|---:|
| Extra Trees | 12,943.92 | 13,123.94 | 28,641.32 |
| Random Forest | 15,047.74 | 15,028.20 | 30,471.97 |
| Linear Regression | 16,521.53 | 18,880.94 | 33,279.89 |
| Naive | 29,825.09 | 26,740.42 | 39,347.27 |

### 30-Day Sales Forecast

- Forecast period: 10 December 2011 – 8 January 2012
- Predicted total revenue: **£1,201,174.19**
- Average daily revenue: **£40,039.14**
- Latest historical 30-day average: **£56,306.64**

These values are model estimates, not guaranteed results.

## Installation

Clone the repository:

```bash
git clone https://github.com/VarshiniKonda/FUTURE_ML_01.git
cd FUTURE_ML_01
```

Create a virtual environment and install dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the ML Pipeline

After downloading and extracting the dataset using the commands in the Dataset section:

```bash
python main.py
```

Generate a 30-day forecast:

```bash
python main.py --horizon 30
```

The pipeline preprocesses data, trains and evaluates models, and generates forecasts and visualizations.

## Run Tests

```bash
pytest -q
```

## Run Dashboard

```bash
streamlit run app.py
```

The Streamlit dashboard provides historical sales analysis, future forecasts, model performance, and business insights.

The included daily sales data supports historical dashboard views. Run the complete ML pipeline first to generate future forecasts on a fresh clone.

## Limitations

- Forecasts are based on historical aggregate revenue.
- External factors such as holidays and promotions are not included.
- Longer recursive forecasts may accumulate prediction errors.

## Acknowledgements

- UCI Machine Learning Repository
- Dr. Daqing Chen – Online Retail Dataset
- Future Interns

## License

MIT License. See [LICENSE](LICENSE).
