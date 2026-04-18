# Perishable Cargo Spoilage Prediction

A complete end-to-end Python machine learning project for Perishable Cargo Spoilage Prediction, designed for an agro-cargo airport (Gateway International Airport, Ogun State, Nigeria).

## Components
1. **Data Generator:** Simulates 5,000 realistic agro-cargo shipments.
2. **Machine Learning Model:** XGBoost classifier mapping conditions to spoilage risk.
3. **API Service:** FastAPI backend providing risk assessment.
4. **Interactive Dashboard:** a Streamlit app to interact with the backend API.

## How to Install Dependencies
```bash
cd spoilage_prediction
pip install -r requirements.txt
```

## How to Generate Data
Generates the initial `cargo_data.csv` synthetic dataset containing 5,000 records mapping spoilage correlations.
```bash
python data/generate_data.py
```

## How to Train the Model
Trains the XGBoost model utilizing `pandas` and `scikit-learn` for categorical encodings. Exports `.pkl` logic to `models/`.
```bash
python models/train_model.py
```

## How to Run the API
Boots the FastAPI backend onto `localhost:8000`.
```bash
uvicorn api.predict:app --host 0.0.0.0 --port 8000 --reload
```

## How to Run the Streamlit Dashboard
Execute the dashboard to view and upload batch inference CSVs locally!
```bash
streamlit run dashboard/app.py
```

## Example API Request
You can interact with the API natively via `curl` once the FastAPI server handles the `/predict` route:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
           "cargo_type": "fish",
           "temperature_celsius": 28.5,
           "humidity_percent": 85.0,
           "transit_hours": 12,
           "handling_stops": 3,
           "storage_condition": "ambient",
           "season": "wet",
           "weight_kg": 500.0,
           "origin_state": "Lagos"
         }'
```
