# Hyderabad PM2.5 Forecast

Time-series forecasting system for PM2.5 concentrations and overall AQI in Hyderabad.

## Overview
Builds predictive models to forecast fine particulate matter (PM2.5) and derived AQI values using historical pollution and meteorological data for Hyderabad city.

## Features
- Multi-step ahead forecasting (next 24h / 7 days)
- Models: LSTM, GRU, XGBoost, or Prophet
- Incorporation of weather features (temp, humidity, wind speed/direction)
- Evaluation dashboards and residual analysis
- Export of predictions for dashboard integration

## Tech Stack
- Python
- Pandas, NumPy
- TensorFlow/Keras or Scikit-learn + XGBoost
- Matplotlib / Plotly for visualization

## Workflow
1. Ingest historical PM2.5 and weather data
2. Preprocess and create lag features
3. Train and validate models
4. Generate forecasts and confidence intervals
5. Visualize results

## Getting Started
```bash
git clone https://github.com/chan424/hyderabad-pm25-forecast.git
cd hyderabad-pm25-forecast
pip install -r requirements.txt
python forecast.py
```

## Data Sources
CPCB stations in Hyderabad, OpenAQ, or local meteorological records.

## License
MIT
