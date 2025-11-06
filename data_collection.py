import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_tumkur_crop_data():
    np.random.seed(42)
    
    crops = {
        "Ragi": {
            "ndvi_range": (0.6, 0.8),
            "season": "kharif",
            "months": (6, 11),
            "samples": 60
        },
        "Maize": {
            "ndvi_range": (0.5, 0.75),
            "season": "kharif",
            "months": (6, 9),
            "samples": 50
        },
        "Groundnut": {
            "ndvi_range": (0.4, 0.65),
            "season": "kharif",
            "months": (6, 10),
            "samples": 45
        },
        "Sunflower": {
            "ndvi_range": (0.45, 0.7),
            "season": "rabi",
            "months": (10, 2),
            "samples": 40
        },
        "Paddy": {
            "ndvi_range": (0.7, 0.9),
            "season": "kharif",
            "months": (6, 12),
            "samples": 50
        },
        "Cotton": {
            "ndvi_range": (0.5, 0.7),
            "season": "kharif",
            "months": (6, 1),
            "samples": 35
        },
        "Sugarcane": {
            "ndvi_range": (0.7, 0.85),
            "season": "whole_year",
            "months": (1, 12),
            "samples": 30
        },
        "Fallow": {
            "ndvi_range": (0.1, 0.3),
            "season": "all",
            "months": (1, 12),
            "samples": 20
        }
    }
    
    data = []
    
    for crop_name, crop_info in crops.items():
        for _ in range(crop_info["samples"]):
            ndvi_min, ndvi_max = crop_info["ndvi_range"]
            
            ndvi_mean = np.random.uniform(ndvi_min, ndvi_max)
            ndvi_std = np.random.uniform(0.02, 0.08)
            ndvi_min_obs = max(0, ndvi_mean - np.random.uniform(0.1, 0.2))
            ndvi_max_obs = min(1, ndvi_mean + np.random.uniform(0.1, 0.2))
            
            soil_moisture = ndvi_mean * 100 + np.random.normal(0, 10)
            soil_moisture = np.clip(soil_moisture, 10, 100)
            
            temp = np.random.uniform(20, 35)
            rainfall = np.random.uniform(10, 200) if crop_info["season"] == "kharif" else np.random.uniform(5, 50)
            
            irrigation = 1 if crop_name in ["Paddy", "Sugarcane"] else np.random.choice([0, 1], p=[0.6, 0.4])
            
            soil_types = ["Red Soil", "Black Soil", "Laterite", "Sandy Loam"]
            soil_type = np.random.choice(soil_types)
            
            area = np.random.uniform(0.5, 10)
            
            data.append({
                'crop': crop_name,
                'season': crop_info['season'],
                'ndvi_mean': round(ndvi_mean, 4),
                'ndvi_std': round(ndvi_std, 4),
                'ndvi_min': round(ndvi_min_obs, 4),
                'ndvi_max': round(ndvi_max_obs, 4),
                'soil_moisture': round(soil_moisture, 2),
                'temperature': round(temp, 2),
                'rainfall': round(rainfall, 2),
                'irrigation': irrigation,
                'soil_type': soil_type,
                'area_acres': round(area, 2)
            })
    
    df = pd.DataFrame(data)
    
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    print("Generating Tumkur crop training data...")
    
    df = generate_tumkur_crop_data()
    
    output_file = 'data/tumkur_crop_training.csv'
    df.to_csv(output_file, index=False)
    
    print(f"\nData generation complete!")
    print(f"Total samples: {len(df)}")
    print(f"Saved to: {output_file}")
    print("\nCrop distribution:")
    print(df['crop'].value_counts())
    print("\nSample data:")
    print(df.head(10))
    print("\nData statistics:")
    print(df.describe())
