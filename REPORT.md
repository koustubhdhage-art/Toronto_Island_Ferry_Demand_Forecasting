# Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

## 1. Abstract

Ferry operations serving Toronto Island Park require decisions before demand is fully visible. This project develops a short-term forecasting and decision-support workflow using 15-minute ticket sales and redemption records. The workflow prepares the time series, creates lagged and calendar-based predictors, compares statistical baselines with machine-learning regressors, evaluates forecast horizons from 15 minutes to 2 hours, and communicates uncertainty through prediction intervals.

The companion Streamlit dashboard allows an operator or analyst to select the demand measure and forecasting method, inspect recent demand, view a forward forecast, compare model errors, and download results for further analysis.

## 2. Business context

Accurate short-term forecasts can support:

- Proactive ferry scheduling
- Staff readiness
- Queue and crowd management
- Safety preparedness during sudden demand spikes

The operational goal is not only to explain historical activity but to answer: **What demand is likely in the next 15 minutes, 30 minutes, 1 hour, and 2 hours?**

## 3. Problem statement

Historical ferry ticket records contain high-frequency information, but raw history alone does not provide a forward-looking view of upcoming congestion. A forecasting system is needed to transform ticket activity into actionable estimates and communicate the risk attached to each estimate.

## 4. Objectives

### Primary objectives

1. Forecast short-term ferry ticket sales and redemptions.
2. Predict demand for 15-minute to 2-hour windows.
3. Compare baseline, statistical, and machine-learning approaches.

### Secondary objectives

1. Quantify prediction uncertainty.
2. Support proactive operational planning.
3. Demonstrate a practical ML deployment using Streamlit.

## 5. Dataset

The supplied CSV contains:

| Column | Description |
|---|---|
| `_id` | Row identifier |
| `Timestamp` | 15-minute interval end time |
| `Sales Count` | Tickets sold in the interval |
| `Redemption Count` | Tickets redeemed in the interval |

The code reads the dataset from `data/Toronto_Island_Ferry_Tickets.csv`, orders records chronologically, and uses the timestamp as the time-series index.

## 6. Data preparation

1. Parse `Timestamp` as a datetime value.
2. Convert sales and redemption columns to numeric values.
3. Sort records in ascending timestamp order.
4. Aggregate duplicate timestamps if any are present.
5. Reindex on a strict 15-minute grid.
6. Interpolate only short internal gaps of up to four intervals.
7. Leave longer gaps masked instead of inventing an artificial demand pattern.
8. Create `Total Demand = Sales Count + Redemption Count`.

This approach preserves the distinction between a genuine low-demand period and a long period where no observation was available.

## 7. Feature engineering

For a target at time `t`, the model uses only information available before the forecast target:

- Lag values at 1, 2, 4, 8, 12, 24, and 96 intervals.
- Shifted rolling means, standard deviations, and maxima over 4, 8, 16, and 96 intervals.
- Hour of day.
- Day of week.
- Month.
- Weekend indicator.
- Sine/cosine encodings for hour and weekday cycles.
- An indicator showing whether the current interval was interpolated.

The rolling variables are shifted before aggregation to avoid leaking the current target into its own predictors.

## 8. Forecasting methods

### Baselines

- **Naive forecast:** repeats the latest observed target.
- **Moving average:** uses the recent four-interval mean.

### Machine-learning models

- **Linear regression:** standardized lag and calendar features.
- **Random forest:** nonlinear ensemble of decision trees.
- **Gradient boosting:** sequential tree ensemble with Huber loss.
- **XGBoost:** optional boosted-tree extension when installed.

Each non-baseline model is trained separately for each forecast horizon using a direct forecasting setup.

## 9. Train-test strategy

The dataset is split chronologically:

- First 80%: training period.
- Final 20%: test period.

No random shuffling is used. The test period therefore simulates future observations. The dashboard supports a maximum training-window setting so the user can balance runtime and history on their computer. The window always remains the most recent ordered portion of the training data.

## 10. Evaluation metrics

- **MAE:** average absolute forecast error.
- **RMSE:** square-root average squared error, emphasizing large misses.
- **MAPE:** average relative error on non-zero actual observations.
- **Peak miss rate:** percentage of actual high-demand intervals that the forecast fails to identify as high demand.
- **Prediction interval width:** uncertainty width based on validation residual variation.

The dashboard reports each metric by model and horizon, making short-horizon versus long-horizon degradation visible.

## 11. Uncertainty analysis

For each model and horizon, validation residuals are used to estimate a residual standard deviation. The forward dashboard forecast shows:

```text
lower bound = forecast - 1.96 × residual standard deviation
upper bound = forecast + 1.96 × residual standard deviation
```

The lower bound is clipped at zero because ticket demand cannot be negative. These bands are empirical decision-support intervals, not a formal guarantee of coverage.

## 12. Operational interpretation

An operator can use the forecast as an early-warning signal:

- A high point forecast suggests preparing capacity and staffing.
- A wide interval suggests that the decision carries more uncertainty.
- A high peak miss rate indicates that the model may be unsafe as a sole signal for surge preparation.
- If longer horizons degrade materially, the model should be refreshed frequently and used with a rolling update process.

The model should complement, not replace, operational knowledge about weather, special events, school holidays, ferry disruptions, and service capacity.

## 13. Limitations and future improvements

The supplied dataset does not include exogenous drivers such as weather, public holidays, special events, route capacity, service disruptions, or day-level visitor counts. Future work could add:

- Weather forecasts and temperature/rain indicators.
- Public holiday and school-break calendars.
- Toronto Island events and ferry schedule changes.
- SARIMA or Prophet benchmarks.
- Rolling-origin cross-validation rather than one holdout split.
- Quantile regression or conformal prediction for calibrated intervals.
- A scheduled data-refresh pipeline and model monitoring.

## 14. Reproducibility

All core logic is in `forecasting.py`, the dashboard is in `app.py`, and the exact CSV used for the project is included in `data/`. Install the pinned minimum dependencies in `requirements.txt` and run `streamlit run app.py`.

## 15. Reference

Toronto Parks, Forestry & Recreation:

https://www.toronto.ca/city-government/accountability-operations-customer-service/city-administration/staff-directory-divisions-and-customer-service/parks-forestry-recreation/

## 16. Submission checklist

- [ ] Add your name and student details.
- [ ] Run the dashboard locally.
- [ ] Run full model comparison.
- [ ] Add screenshots of the dashboard and evaluation table.
- [ ] Record the best model and metrics produced by your run.
- [ ] Commit the project to GitHub.
- [ ] Submit the GitHub repository link to your guide.