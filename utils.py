import numpy as np
import pandas as pd
import folium
from folium import plugins
import plotly.graph_objects as go
from datetime import datetime, timedelta
import joblib
import os
import logging
import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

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

def load_ml_model(model_path='tumkur_crop_model.pkl'):
    """
    Safely load ML model with comprehensive error handling.
    Returns tuple: (model, error_message)
    """
    if not os.path.exists(model_path):
        error_msg = f"Model file '{model_path}' not found. Using heuristic predictions."
        logger.warning(error_msg)
        return None, error_msg
    
    try:
        model = joblib.load(model_path)
        logger.info(f"Successfully loaded ML model from {model_path}")
        return model, None
    except Exception as e:
        error_msg = f"Failed to load model: {str(e)}. Using heuristic predictions."
        logger.error(error_msg)
        return None, error_msg

def predict_crop_from_ndvi(ndvi_data, season="kharif", use_ml=True):
    prediction_method = "heuristic"
    
    if use_ml:
        model, error_msg = load_ml_model('tumkur_crop_model.pkl')
        
        if model is not None:
            try:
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
                prediction_method = "ML model"
                
                logger.info(f"ML prediction: {prediction} with {confidence:.1f}% confidence for season {season}")
                return prediction, confidence, prediction_method
            except Exception as e:
                error_msg = f"ML prediction failed: {str(e)}. Using heuristic method."
                logger.error(error_msg)
        else:
            if 'model_warning_shown' not in st.session_state:
                st.session_state.model_warning_shown = True
    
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
    logger.info(f"Heuristic prediction: {best_match} with {confidence:.1f}% confidence for season {season}")
    return best_match, confidence, prediction_method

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

def validate_ndvi_value(ndvi):
    """Validate NDVI value is in acceptable range."""
    if not isinstance(ndvi, (int, float)):
        return False, "NDVI must be a number"
    if ndvi < -1 or ndvi > 1:
        return False, "NDVI must be between -1 and 1"
    if ndvi < 0:
        logger.warning(f"Negative NDVI value detected: {ndvi}")
    return True, ""

def validate_area(area):
    """Validate area input."""
    if not isinstance(area, (int, float)):
        return False, "Area must be a number"
    if area <= 0:
        return False, "Area must be greater than 0"
    if area > 10000:
        return False, "Area seems unusually large (>10000 acres)"
    return True, ""

def validate_season(season):
    """Validate season input."""
    valid_seasons = ["kharif", "rabi", "zaid", "whole year"]
    if season.lower() not in valid_seasons:
        return False, f"Season must be one of: {', '.join(valid_seasons)}"
    return True, ""

def validate_taluk(taluk):
    """Validate taluk input."""
    if taluk not in TUMKUR_REGIONS:
        return False, f"Taluk must be one of: {', '.join(TUMKUR_REGIONS.keys())}"
    return True, ""

def create_prediction_export_data(taluk, season, crop_type, current_ndvi, predicted_crop, 
                                   confidence, prediction_method, health_status, 
                                   avg_ndvi, moisture_status, moisture_percent):
    """Create a structured dictionary for exporting prediction results."""
    export_data = {
        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Taluk': taluk,
        'Season': season,
        'Crop Type': crop_type,
        'Current NDVI': round(current_ndvi, 3),
        'Average NDVI': round(avg_ndvi, 3),
        'Predicted Crop': predicted_crop,
        'Confidence (%)': round(confidence, 1),
        'Prediction Method': prediction_method,
        'Crop Health Status': health_status,
        'Soil Moisture Status': moisture_status,
        'Soil Moisture (%)': moisture_percent
    }
    logger.info(f"Export data created for {taluk}, {season} season")
    return export_data

def export_to_csv(data_dict):
    """Convert prediction data to CSV format."""
    df = pd.DataFrame([data_dict])
    return df.to_csv(index=False)

def create_crop_suitability_chart(ndvi_value, season="kharif"):
    """Create a bar chart showing suitability scores for all crops."""
    crop_calendar = get_tumkur_crop_calendar()
    season_crops = crop_calendar.get(season.lower(), [])
    
    crop_scores = []
    crop_names = []
    crop_colors = []
    
    for crop_name, ranges in INDIAN_CROP_NDVI_RANGES.items():
        if season_crops and crop_name not in season_crops:
            continue
        
        if ranges['min'] <= ndvi_value <= ranges['max']:
            mid_point = (ranges['min'] + ranges['max']) / 2
            score = (1 - abs(ndvi_value - mid_point) / (ranges['max'] - ranges['min'])) * 100
        else:
            if ndvi_value < ranges['min']:
                score = max(0, (1 - (ranges['min'] - ndvi_value) / 0.3) * 100)
            else:
                score = max(0, (1 - (ndvi_value - ranges['max']) / 0.3) * 100)
        
        crop_scores.append(score)
        crop_names.append(crop_name)
        crop_colors.append(ranges['color'])
    
    sorted_data = sorted(zip(crop_names, crop_scores, crop_colors), key=lambda x: x[1], reverse=True)
    crop_names, crop_scores, crop_colors = zip(*sorted_data)
    
    fig = go.Figure(data=[go.Bar(
        x=list(crop_scores),
        y=list(crop_names),
        orientation='h',
        marker=dict(
            color=list(crop_scores),
            colorscale='RdYlGn',
            showscale=True,
            colorbar=dict(title="Suitability %")
        ),
        text=[f"{score:.1f}%" for score in crop_scores],
        textposition='auto',
    )])
    
    fig.update_layout(
        title=f'Crop Suitability Analysis - {season.capitalize()} Season',
        xaxis_title='Suitability Score (%)',
        yaxis_title='Crop Type',
        height=400,
        template='plotly_white',
        showlegend=False
    )
    
    logger.info(f"Created crop suitability chart for NDVI {ndvi_value}, season {season}")
    return fig

def create_ndvi_health_gauge(ndvi_value):
    """Create a gauge chart showing NDVI health status."""
    health_status, _ = get_crop_health_status(ndvi_value)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=ndvi_value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "NDVI Health Index", 'font': {'size': 24}},
        delta={'reference': 0.7, 'increasing': {'color': "green"}},
        gauge={
            'axis': {'range': [0, 1], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 0.2], 'color': '#ffcccc'},
                {'range': [0.2, 0.4], 'color': '#ffe6cc'},
                {'range': [0.4, 0.6], 'color': '#ffffcc'},
                {'range': [0.6, 0.8], 'color': '#ccffcc'},
                {'range': [0.8, 1.0], 'color': '#99ff99'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 0.9
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=60, b=20),
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig
