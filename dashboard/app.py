import streamlit as st
import pandas as pd
import requests
import plotly.graph_objects as go
from io import StringIO
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Cargo Spoilage Dashboard", layout="wide", page_icon="🍅")

st.title("🍅 Perishable Cargo Spoilage Prediction")
st.markdown("Gateway International Airport (Agro-Cargo) - Logistics AI Evaluator")

# Initialize Session State for Memory
if "history" not in st.session_state:
    st.session_state.history = []

def plot_gauge(probability: float):
    """Generates a Plotly gauge chart representing the probability."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Spoilage Likelihood (%)"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "black"},
            'steps': [
                {'range': [0, 40], 'color': "green"},
                {'range': [40, 70], 'color': "orange"},
                {'range': [70, 100], 'color': "red"}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70}
        }
    ))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    return fig

# -----------------
# MANUAL INFERENCE
# -----------------
st.header("Single Shipment Interface")

with st.form("cargo_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        cargo_type = st.selectbox("Cargo Type", ['tomatoes', 'mangoes', 'fish', 'pepper', 'yam', 'plantain'])
        season = st.selectbox("Season", ["dry", "wet"])
        origin_state = st.selectbox("Origin State", ['Ogun', 'Lagos', 'Oyo', 'Ondo', 'Kano', 'Kaduna'])
        
    with col2:
        temperature = st.slider("Temperature (°C)", -5.0, 45.0, 25.0)
        humidity = st.slider("Humidity (%)", 0.0, 100.0, 60.0)
        storage_condition = st.selectbox("Storage", ["refrigerated", "ambient"])
        
    with col3:
        transit_hours = st.number_input("Transit Hours", min_value=1, max_value=720, value=12)
        handling_stops = st.number_input("Handling Stops", min_value=0, max_value=20, value=2)
        weight_kg = st.number_input("Weight (KG)", min_value=1.0, max_value=50000.0, value=500.0)
        
    submit_btn = st.form_submit_button("Predict Spoilage Risk")

if submit_btn:
    payload = {
        "cargo_type": cargo_type,
        "temperature_celsius": temperature,
        "humidity_percent": humidity,
        "transit_hours": transit_hours,
        "handling_stops": handling_stops,
        "storage_condition": storage_condition,
        "season": season,
        "weight_kg": weight_kg,
        "origin_state": origin_state
    }
    
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        if response.status_code == 200:
            data = response.json()
            risk = data["spoilage_risk"]
            prob = data["probability"]
            rec = data["recommendation"]
            
            # Save to history
            record = payload.copy()
            record["Risk"] = risk
            record["Prob"] = f"{prob*100:.1f}%"
            st.session_state.history.insert(0, record)
            # Keep last 10
            st.session_state.history = st.session_state.history[:10]
            
            mc1, mc2 = st.columns([1, 1])
            with mc1:
                st.subheader("Result")
                if risk == "Low":
                    st.success(f"Risk: LOW ({prob*100:.1f}%)")
                elif risk == "Medium":
                    st.warning(f"Risk: MEDIUM ({prob*100:.1f}%)")
                else:
                    st.error(f"Risk: HIGH ({prob*100:.1f}%)")
                    
                st.info(f"**Action Required:** {rec}")
                
            with mc2:
                st.plotly_chart(plot_gauge(prob), use_container_width=True)
        else:
            st.error(f"Failed to fetch prediction. API returned: {response.status_code} - {response.text}")
    except requests.exceptions.RequestException as e:
         st.error(f"Cannot reach backend API at {API_URL}. Is it running? Error: {e}")

# -----------------
# LAST 10 SESSIONS
# -----------------
st.divider()
st.subheader("Session History (Last 10)")
if len(st.session_state.history) > 0:
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)
else:
    st.caption("No predictions made during this session yet.")

# -----------------
# BATCH INFERENCES
# -----------------
st.divider()
st.header("Batch Pipeline (CSV Upload)")

uploaded_file = st.file_uploader("Upload Cargo Roster (CSV)", type=["csv"])
if uploaded_file is not None:
    try:
        df_batch = pd.read_csv(uploaded_file)
        st.write("Preview of Source Data:")
        st.dataframe(df_batch.head())
        
        if st.button("Run Batch Inferences"):
            with st.spinner("Processing large queue..."):
                results = []
                for _, row in df_batch.iterrows():
                    # Format as dict
                    row_payload = row.to_dict()
                    try:
                        resp = requests.post(f"{API_URL}/predict", json=row_payload)
                        if resp.status_code == 200:
                            data = resp.json()
                            row_payload['Risk'] = data['spoilage_risk']
                            row_payload['Prob'] = data['probability']
                        else:
                            row_payload['Risk'] = "Error"
                            row_payload['Prob'] = 0.0
                    except Exception:
                        row_payload['Risk'] = "Timeout"
                        row_payload['Prob'] = 0.0
                    results.append(row_payload)
                
                df_results = pd.DataFrame(results)
                st.success("Batch Prediction Complete!")
                st.dataframe(df_results, use_container_width=True)
                
                # Make Downloadable
                csv_out = df_results.to_csv(index=False).encode('utf-8')
                st.download_button("Download Evaluated Manifest", data=csv_out, file_name="batch_inferences.csv", mime="text/csv")
                
    except Exception as e:
        st.error(f"Error parsing dataframe: {e}")
