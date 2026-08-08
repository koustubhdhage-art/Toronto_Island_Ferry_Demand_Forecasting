# Toronto Island Ferry Demand Forecasting

A reproducible Streamlit project for the Unified Mentor forecasting assignment:

**Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System**

The project uses the supplied Toronto Island Ferry ticket dataset to forecast:

- Sales Count
- Redemption Count
- Total Demand (sales + redemptions)

Forecast horizons are 15 minutes, 30 minutes, 1 hour, and 2 hours.

## Features

- Chronological data preparation on a strict 15-minute grid
- Short-gap interpolation and longer-gap masking
- Lag features: t-1, t-2, t-4, t-8, t-12, t-24, and t-96
- Rolling mean, standard deviation, and maximum features
- Hour, weekday, month, weekend, and cyclical time features
- Naive and moving-average baselines
- Linear regression, random forest, gradient boosting, and optional XGBoost
- Time-based 80/20 validation without random shuffling
- MAE, RMSE, MAPE, peak miss rate, and prediction interval width
- 95% empirical prediction intervals from validation residuals
- Interactive Streamlit dashboard with CSV downloads

## Run in VS Code

### 1. Open the project folder

Open the extracted `ferry_demand_forecasting` folder in VS Code.

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the dashboard

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Project structure

```text
ferry_demand_forecasting/
├── app.py                         # Streamlit dashboard
├── forecasting.py                 # Data preparation, features, models, metrics
├── requirements.txt
├── README.md
├── REPORT.md                      # Academic project write-up
├── .gitignore
└── data/
    └── Toronto_Island_Ferry_Tickets.csv
```

## How to use the dashboard

1. Select a forecasting target in the sidebar.
2. Select a model and a forecast horizon.
3. Open the **Forecast** tab to view point forecasts and uncertainty bands.
4. Open **Model evaluation** and click **Run full model comparison** for a chronological comparison.
5. Download forecast or evaluation CSVs from the dashboard.

The full model comparison can take a few minutes on a personal computer because it trains multiple models over four horizons. The default training cap keeps the app responsive while retaining the most recent ordered training observations.

## Data note

The dataset is provided for this assignment and contains ferry ticket activity at 15-minute intervals. The app does not silently fill long periods with invented values. It only interpolates short internal gaps of up to four 15-minute intervals and masks longer gaps from the prepared modeling table.

Reference:
https://www.toronto.ca/city-government/accountability-operations-customer-service/city-administration/staff-directory-divisions-and-customer-service/parks-forestry-recreation/

## Academic integrity note

This project is a working implementation template and should be reviewed by the student before submission. Add your name, enrollment details, screenshots, and observations from the final model run to the report.