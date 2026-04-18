import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, classification_report

def train_and_save_model():
    """
    Loads data, preprocesses features, trains an XGBoost model, and exports weights.
    """
    print("Loading data...")
    data_path = 'data/cargo_data.csv'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing {data_path}. Run generate_data.py first.")
    
    df = pd.read_csv(data_path)
    
    # Target and Features
    X = df.drop(columns=['spoiled'])
    y = df['spoiled']
    
    numeric_features = ['temperature_celsius', 'humidity_percent', 'transit_hours', 'handling_stops', 'weight_kg']
    categorical_features = ['cargo_type', 'storage_condition', 'season', 'origin_state']
    
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    print("Fitting preprocessor...")
    X_processed = preprocessor.fit_transform(X)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    # Build XGBoost Classifier
    print("Training XGBoost Classifier...")
    model = XGBClassifier(
        n_estimators=100, 
        max_depth=6, 
        learning_rate=0.1, 
        use_label_encoder=False, 
        eval_metric='logloss',
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Evaluating
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("-" * 40)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    
    print("-" * 40)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc:.4f}")
    print("-" * 40)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("-" * 40)
    
    # Save the Models
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, 'models/spoilage_model.pkl')
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    print("Successfully exported 'spoilage_model.pkl' and 'preprocessor.pkl'.")
    
    # Plot Feature Importance
    try:
        cat_encoder = preprocessor.named_transformers_['cat']
        encoded_cats = cat_encoder.get_feature_names_out(categorical_features)
        all_features = numeric_features + list(encoded_cats)
        
        feature_importances = model.feature_importances_
        sorted_idx = np.argsort(feature_importances)[-10:] # Top 10
        
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(sorted_idx)), feature_importances[sorted_idx], align='center')
        plt.yticks(range(len(sorted_idx)), [all_features[i] for i in sorted_idx])
        plt.title('Top 10 Feature Importances in Spoilage Evaluation')
        plt.xlabel('XGBoost Relative Importance Score')
        plt.tight_layout()
        
        plt.savefig('models/feature_importance.png')
        print("Exported Feature Importance chart to 'models/feature_importance.png'.")
    except Exception as e:
        print(f"Could not render feature importance plot: {e}")

if __name__ == "__main__":
    train_and_save_model()
