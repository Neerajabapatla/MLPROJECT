# Household Appliance Energy Consumption Prediction (AIT511 Project-II)

Interactive Streamlit application predicting next-10-minute residential appliance energy consumption (Wh) using a pruned **Extra Trees Regressor** (Top 30 causal & season-invariant features, Test RMSE = 57.68 Wh, Test MAE = 24.87 Wh, Test R2 = 0.6003).

## Running Locally
1. Install dependencies:
   pip install -r requirements.txt
2. Launch the app:
   streamlit run app.py
