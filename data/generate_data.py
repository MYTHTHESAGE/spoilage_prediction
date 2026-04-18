import pandas as pd
import numpy as np
import os

def generate_cargo_data(num_samples: int = 5000) -> pd.DataFrame:
    """
    Generates a realistic synthetic dataset for perishable agro-cargo shipments.
    """
    np.random.seed(42)
    
    cargo_types = ['tomatoes', 'mangoes', 'fish', 'pepper', 'yam', 'plantain']
    storage_conditions = ['refrigerated', 'ambient']
    seasons = ['dry', 'wet']
    origin_states = ['Ogun', 'Lagos', 'Oyo', 'Ondo', 'Kano', 'Kaduna']
    
    data = []
    
    for _ in range(num_samples):
        cargo = np.random.choice(cargo_types)
        storage = np.random.choice(storage_conditions, p=[0.6, 0.4])
        season = np.random.choice(seasons)
        state = np.random.choice(origin_states)
        
        # Temperature ranges based on storage
        # Refrigerated usually 2-8 C, Ambient usually 25-35 C in Nigeria
        if storage == 'refrigerated':
            temp = np.random.normal(loc=5.0, scale=2.0)
        else:
            temp = np.random.normal(loc=30.0, scale=4.0)
            
        humidity = np.random.normal(loc=80.0 if season == 'wet' else 50.0, scale=10.0)
        humidity = np.clip(humidity, 20.0, 100.0)
        
        transit_hours = int(np.abs(np.random.normal(loc=12, scale=8))) + 1
        handling_stops = int(np.random.poisson(lam=2))
        weight_kg = np.round(np.random.uniform(50.0, 2000.0), 2)
        
        # --- Spoilage Logic ---
        spoilage_score = 0.0
        
        # Intrinsic vulnerability
        if cargo == 'fish':
            spoilage_score += 2.0
        elif cargo == 'tomatoes':
            spoilage_score += 1.5
        elif cargo == 'mangoes':
            spoilage_score += 1.0
        elif cargo == 'pepper':
            spoilage_score += 0.8
        elif cargo in ['yam', 'plantain']: # Hardy crops
            spoilage_score += 0.2
            
        # Storage & temperature penalties
        if storage == 'ambient':
            spoilage_score += 1.0
        if temp > 25.0:
            spoilage_score += (temp - 25) * 0.1
            
        # Time and handling penalties
        spoilage_score += (transit_hours * 0.05)
        spoilage_score += (handling_stops * 0.3)
        
        # High humidity degrades tomatoes and mangoes faster in ambient heat
        if humidity > 85.0 and storage == 'ambient' and cargo in ['tomatoes', 'mangoes', 'pepper']:
            spoilage_score += 0.8
            
        # Add random noise
        spoilage_score += np.random.normal(0, 0.5)
        
        # Sigmoid probability
        prob = 1.0 / (1.0 + np.exp(-(spoilage_score - 3.5))) # threshold tuned empirically
        
        is_spoiled = 1 if prob > 0.5 else 0
        
        data.append({
            'cargo_type': cargo,
            'temperature_celsius': round(temp, 1),
            'humidity_percent': round(humidity, 1),
            'transit_hours': transit_hours,
            'handling_stops': handling_stops,
            'storage_condition': storage,
            'season': season,
            'weight_kg': weight_kg,
            'origin_state': state,
            'spoiled': is_spoiled
        })
        
    return pd.DataFrame(data)


if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    print("Generating simulated cargo spoilage dataset...")
    df = generate_cargo_data(5000)
    
    # Save to disk
    df.to_csv('data/cargo_data.csv', index=False)
    print(f"Summary generated: {len(df)} rows.")
    print("Spoilage ratio:")
    print(df['spoiled'].value_counts(normalize=True))
    print("Saved directly to data/cargo_data.csv!")
