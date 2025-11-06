import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

def train_tumkur_crop_model():
    print("Loading Tumkur crop training data...")
    df = pd.read_csv('data/tumkur_crop_training.csv')
    
    print(f"Loaded {len(df)} samples")
    print(f"Crops: {df['crop'].unique()}")
    
    label_encoder = LabelEncoder()
    df['soil_type_encoded'] = label_encoder.fit_transform(df['soil_type'])
    
    feature_columns = [
        'ndvi_mean', 'ndvi_std', 'ndvi_min', 'ndvi_max',
        'soil_moisture', 'temperature', 'rainfall',
        'irrigation', 'soil_type_encoded'
    ]
    
    X = df[feature_columns]
    y = df['crop']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print(f"\nModel Performance:")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")
    
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance:")
    print(feature_importance)
    
    model_file = 'tumkur_crop_model.pkl'
    joblib.dump(model, model_file)
    print(f"\nModel saved to: {model_file}")
    
    encoder_file = 'soil_type_encoder.pkl'
    joblib.dump(label_encoder, encoder_file)
    print(f"Label encoder saved to: {encoder_file}")
    
    return model, label_encoder, test_accuracy

if __name__ == "__main__":
    print("=" * 60)
    print("Tumkur Crop Prediction Model Training")
    print("=" * 60)
    
    model, encoder, accuracy = train_tumkur_crop_model()
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Final Test Accuracy: {accuracy:.2%}")
    print("=" * 60)
