import numpy as np
import pandas as pd
import folium
from folium import plugins
import plotly.graph_objects as go
from datetime import datetime, timedelta
import joblib
import os

TUMKUR_REGIONS = {
    "Tumkur": [77.0985, 13.3415, 77.1985, 13.4415],
    "Kunigal": [77.0255, 12.9255, 77.1255, 13.0255],
    "Tiptur": [76.4785, 13.2565, 76.5785, 13.3565],
    "Sira": [76.9095, 13.7455, 77.0095, 13.8455],
    "Pavagada": [77.1595, 14.0995, 77.2595, 14.1995],
    "Madhugiri": [77.1985, 13.6585, 77.2985, 13.7585],
    "Koratagere": [77.2585, 13.5285, 77.3585, 13.6285],
    "Gubbi": [76.9485, 13.3085, 77.0485, 13.4085],
    "Turuvekere": [76.9685, 13.1585, 77.0685, 13.2585],
    "C.N.Halli": [76.6285, 13.4085, 76.7285, 13.5085]
}

TUMKUR_CROPS = [
    "Ragi (Finger Millet)",
    "Maize",
    "Groundnut",
    "Sunflower",
    "Paddy (Rice)",
    "Cotton",
    "Sugarcane"
]

INDIAN_CROP_NDVI_RANGES = {
    "Ragi": {"min": 0.6, "max": 0.8, "color": "#8B4513"},
    "Maize": {"min": 0.5, "max": 0.75, "color": "#FFD700"},
    "Groundnut": {"min": 0.4, "max": 0.65, "color": "#D2691E"},
    "Sunflower": {"min": 0.45, "max": 0.7, "color": "#FFA500"},
    "Paddy": {"min": 0.7, "max": 0.9, "color": "#228B22"},
    "Cotton": {"min": 0.5, "max": 0.7, "color": "#F0F8FF"},
    "Sugarcane": {"min": 0.7, "max": 0.85, "color": "#90EE90"},
    "Fallow": {"min": 0.1, "max": 0.3, "color": "#8B7355"}
}

def get_tumkur_bbox(region_name):
    return TUMKUR_REGIONS.get(region_name, TUMKUR_REGIONS["Tumkur"])

def get_optimal_dates_for_tumkur(season):
    today = datetime.now()
    year = today.year
    
    if season.lower() == "kharif":
        start_date = datetime(year, 6, 1)
        end_date = datetime(year, 10, 31)
    elif season.lower() == "rabi":
        start_date = datetime(year, 10, 1)
        end_date = datetime(year + 1, 3, 31)
    elif season.lower() == "zaid":
        start_date = datetime(year, 3, 1)
        end_date = datetime(year, 6, 30)
    else:
        start_date = datetime(year, 1, 1)
        end_date = datetime(year, 12, 31)
    
    return start_date, end_date

def fetch_sentinel_images(bbox, start_date, end_date):
    np.random.seed(42)
    num_samples = 10
    dates = pd.date_range(start=start_date, end=end_date, periods=num_samples)
    
    images = []
    for date in dates:
        red = np.random.uniform(0.05, 0.15, (100, 100))
        nir = np.random.uniform(0.3, 0.6, (100, 100))
        images.append({
            'date': date,
            'red': red,
            'nir': nir,
            'bbox': bbox
        })
    
    return images

def compute_ndvi(red_array, nir_array):
    epsilon = 1e-10
    ndvi = (nir_array - red_array) / (nir_array + red_array + epsilon)
    ndvi = np.clip(ndvi, -1, 1)
    return ndvi

def get_indian_crop_ndvi_ranges():
    return INDIAN_CROP_NDVI_RANGES

def create_ndvi_map(ndvi_value, bbox, location_name="Tumkur"):
    center_lat = (bbox[1] + bbox[3]) / 2
    center_lon = (bbox[0] + bbox[2]) / 2
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    if ndvi_value < 0.3:
        color = '#8B4513'
        status = 'Fallow/Bare Soil'
    elif ndvi_value < 0.5:
        color = '#DAA520'
        status = 'Low Vegetation'
    elif ndvi_value < 0.7:
        color = '#90EE90'
        status = 'Moderate Vegetation'
    else:
        color = '#228B22'
        status = 'Healthy Vegetation'
    
    folium.Rectangle(
        bounds=[[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
        color=color,
        fill=True,
        fillColor=color,
        fillOpacity=0.6,
        popup=f"{location_name}<br>NDVI: {ndvi_value:.3f}<br>Status: {status}"
    ).add_to(m)
    
    folium.Marker(
        [center_lat, center_lon],
        popup=f"<b>{location_name}</b><br>NDVI: {ndvi_value:.3f}",
        icon=folium.Icon(color='green', icon='leaf', prefix='fa')
    ).add_to(m)
    
    return m

def plot_ndvi_trend(dates, ndvi_values, crop_season="kharif"):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=ndvi_values,
        mode='lines+markers',
        name='NDVI Values',
        line=dict(color='#2E8B57', width=3),
        marker=dict(size=8, color='#228B22')
    ))
    
    if crop_season.lower() == "kharif":
        season_color = 'rgba(46, 139, 87, 0.2)'
        season_name = 'Kharif (Monsoon)'
    elif crop_season.lower() == "rabi":
        season_color = 'rgba(255, 165, 0, 0.2)'
        season_name = 'Rabi (Winter)'
    else:
        season_color = 'rgba(135, 206, 235, 0.2)'
        season_name = 'Zaid (Summer)'
    
    fig.add_hrect(
        y0=0.6, y1=0.9,
        fillcolor=season_color,
        line_width=0,
        annotation_text=f"Optimal Range for {season_name}",
        annotation_position="top left"
    )
    
    fig.update_layout(
        title=f'NDVI Trend - {crop_season.capitalize()} Season',
        xaxis_title='Date',
        yaxis_title='NDVI Value',
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    return fig

def predict_crop_from_ndvi(ndvi_data, season="kharif", use_ml=True):
    if use_ml and os.path.exists('tumkur_crop_model.pkl'):
        try:
            model = joblib.load('tumkur_crop_model.pkl')
            
            if isinstance(ndvi_data, (int, float)):
                ndvi_mean = ndvi_data
            else:
                ndvi_mean = np.mean(ndvi_data)
            
            ndvi_std = 0.05
            ndvi_min = max(0, ndvi_mean - 0.1)
            ndvi_max = min(1, ndvi_mean + 0.1)
            soil_moisture = ndvi_mean * 100
            temperature = 28.0
            rainfall = 100.0 if season.lower() == "kharif" else 30.0
            irrigation = 1 if ndvi_mean > 0.7 else 0
            soil_type_encoded = 0
            
            feature_names = [
                'ndvi_mean', 'ndvi_std', 'ndvi_min', 'ndvi_max',
                'soil_moisture', 'temperature', 'rainfall',
                'irrigation', 'soil_type_encoded'
            ]
            
            features_df = pd.DataFrame([[
                ndvi_mean, ndvi_std, ndvi_min, ndvi_max,
                soil_moisture, temperature, rainfall,
                irrigation, soil_type_encoded
            ]], columns=feature_names)
            
            prediction = model.predict(features_df)[0]
            confidence = model.predict_proba(features_df).max() * 100
            
            return prediction, confidence
        except Exception as e:
            import warnings
            warnings.warn(f"ML prediction failed: {str(e)}. Using heuristic method.")
            pass
    
    if isinstance(ndvi_data, (int, float)):
        ndvi_mean = ndvi_data
    else:
        ndvi_mean = np.mean(ndvi_data)
    
    crop_calendar = get_tumkur_crop_calendar()
    season_crops = crop_calendar.get(season.lower(), [])
    
    best_match = "Fallow"
    best_score = 0
    
    for crop_name, ranges in INDIAN_CROP_NDVI_RANGES.items():
        if season_crops and crop_name not in season_crops:
            continue
            
        if ranges['min'] <= ndvi_mean <= ranges['max']:
            mid_point = (ranges['min'] + ranges['max']) / 2
            score = 1 - abs(ndvi_mean - mid_point) / (ranges['max'] - ranges['min'])
            
            if score > best_score:
                best_score = score
                best_match = crop_name
    
    confidence = best_score * 100
    return best_match, confidence

def get_tumkur_crop_calendar():
    return {
        "kharif": ["Ragi", "Maize", "Groundnut", "Cotton", "Paddy"],
        "rabi": ["Sunflower", "Chickpea", "Wheat"],
        "zaid": ["Vegetables", "Fodder Crops"],
        "whole year": ["Sugarcane", "Paddy"]
    }

def get_crop_health_status(ndvi_value):
    if ndvi_value < 0.2:
        return "Poor", "red"
    elif ndvi_value < 0.4:
        return "Fair", "orange"
    elif ndvi_value < 0.6:
        return "Good", "yellow"
    elif ndvi_value < 0.8:
        return "Very Good", "lightgreen"
    else:
        return "Excellent", "green"

def generate_sample_ndvi_data(taluk, season, num_points=10):
    np.random.seed(hash(taluk) % 10000)
    
    bbox = get_tumkur_bbox(taluk)
    start_date, end_date = get_optimal_dates_for_tumkur(season)
    
    dates = pd.date_range(start=start_date, end=end_date, periods=num_points)
    
    if season.lower() == "kharif":
        base_ndvi = 0.65
    elif season.lower() == "rabi":
        base_ndvi = 0.60
    else:
        base_ndvi = 0.55
    
    ndvi_values = []
    for i in range(num_points):
        variation = np.sin(i / num_points * np.pi) * 0.15
        noise = np.random.normal(0, 0.05)
        ndvi = base_ndvi + variation + noise
        ndvi_values.append(np.clip(ndvi, 0.1, 0.9))
    
    return dates, ndvi_values

def get_soil_moisture_estimate(ndvi_value):
    if ndvi_value < 0.3:
        return "Low", 25
    elif ndvi_value < 0.5:
        return "Moderate", 45
    elif ndvi_value < 0.7:
        return "Good", 65
    else:
        return "High", 85

def get_yield_prediction(crop, ndvi_value, area_acres=1.0):
    yield_factors = {
        "Ragi": 25,
        "Maize": 35,
        "Groundnut": 18,
        "Sunflower": 12,
        "Paddy": 45,
        "Cotton": 15,
        "Sugarcane": 350
    }
    
    base_yield = yield_factors.get(crop, 20)
    health_factor = min(ndvi_value / 0.8, 1.2)
    estimated_yield = base_yield * health_factor * area_acres
    
    return round(estimated_yield, 2)
