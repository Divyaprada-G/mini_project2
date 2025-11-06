import streamlit as st
from components.user_profile import load_user_profile
import utils
import numpy as np
import pandas as pd
from streamlit_folium import st_folium
from datetime import datetime
from logging_config import interaction_logger

st.set_page_config(
    page_title="Crop Mapping - Tumkur District",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>
    .main > div {
        padding-top: 1rem;
    }
    .stButton button {
        width: 100%;
        border: 1px solid #2E8B57;
        color: #2E8B57;
        background-color: white;
    }
    .stButton button:hover {
        background-color: #2E8B57;
        color: white;
    }
    .uploadedFile {
        border: 1px solid #2E8B57;
    }
    .metric-card {
        background-color: #f0f8ff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
    }
    .info-box {
        background-color: #e8f5e9;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    load_user_profile()
    
    st.markdown("## 🌱 Configuration")
    
    taluk = st.selectbox(
        "📍 Select Taluk",
        ["Tumkur", "Tiptur", "Kunigal", "Sira", "Pavagada", "Madhugiri", "Koratagere", "Gubbi", "Turuvekere", "C.N.Halli"]
    )
    
    season = st.selectbox("🌾 Select Season", ["Kharif", "Rabi", "Whole Year"])
    
    crop_type = st.selectbox(
        "🌿 Select Crop Type", 
        ["All Crops", "Cereals", "Pulses", "Oil Seeds", "Commercial Crops"]
    )
    
    analysis_type = st.radio(
        "📊 Select Analysis Type",
        ["Crop Health", "Yield Prediction", "Soil Moisture", "Land Use"]
    )
    
    st.divider()
    
    st.markdown("### 📅 Crop Calendar")
    crop_calendar = utils.get_tumkur_crop_calendar()
    
    if season.lower() in crop_calendar:
        st.markdown(f"**{season} Season Crops:**")
        for crop in crop_calendar[season.lower()]:
            st.markdown(f"- {crop}")
    
    st.divider()
    
    st.markdown("### 📚 Quick Info")
    st.info("""
    **NDVI Ranges:**
    - 0.7-0.9: Excellent
    - 0.6-0.7: Very Good
    - 0.4-0.6: Good
    - 0.2-0.4: Fair
    - <0.2: Poor
    """)

st.title("🌾 Crop Mapping")
st.markdown(f"### 📍 Currently viewing data for: **{taluk}** Taluk")

dates, ndvi_values = utils.generate_sample_ndvi_data(taluk, season)
current_ndvi = ndvi_values[-1]
avg_ndvi = np.mean(ndvi_values)

bbox = utils.get_tumkur_bbox(taluk)
predicted_crop, confidence, prediction_method = utils.predict_crop_from_ndvi(current_ndvi, season)

user_name = st.session_state.get('user_name', 'Anonymous')
interaction_logger.log_prediction(
    taluk, season, crop_type, current_ndvi, predicted_crop, 
    confidence, prediction_method, user_name
)

if 'model_warning_shown' in st.session_state and st.session_state.model_warning_shown:
    st.warning("⚠️ ML model unavailable. Using heuristic prediction method based on NDVI ranges.")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Current NDVI",
        value=f"{current_ndvi:.3f}",
        delta=f"{current_ndvi - ndvi_values[-2]:.3f}" if len(ndvi_values) > 1 else None
    )

with col2:
    st.metric(
        label="Average NDVI",
        value=f"{avg_ndvi:.3f}"
    )

with col3:
    health_status, health_color = utils.get_crop_health_status(current_ndvi)
    st.metric(
        label="Crop Health",
        value=health_status
    )

with col4:
    st.metric(
        label="Predicted Crop",
        value=predicted_crop,
        delta=f"{confidence:.1f}% confidence"
    )

st.divider()

st.markdown("### 📊 Export Prediction Results")
col_export1, col_export2, col_export3 = st.columns([2, 1, 1])

with col_export1:
    st.info(f"**Prediction Method:** {prediction_method.upper()}")

with col_export2:
    moisture_status, moisture_percent = utils.get_soil_moisture_estimate(current_ndvi)
    export_data = utils.create_prediction_export_data(
        taluk, season, crop_type, current_ndvi, predicted_crop,
        confidence, prediction_method, health_status, avg_ndvi,
        moisture_status, moisture_percent
    )
    
    csv_data = utils.export_to_csv(export_data)
    if st.download_button(
        label="📥 Download CSV",
        data=csv_data,
        file_name=f"crop_prediction_{taluk}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True
    ):
        interaction_logger.log_export(taluk, season, 'CSV', user_name)

with col_export3:
    export_df = pd.DataFrame([export_data])
    if st.download_button(
        label="📋 Download Report",
        data=export_df.to_json(orient='records', indent=2),
        file_name=f"crop_report_{taluk}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        use_container_width=True
    ):
        interaction_logger.log_export(taluk, season, 'JSON', user_name)

st.divider()

interaction_logger.log_analysis_view(analysis_type, taluk, season, user_name)

if analysis_type == "Crop Health":
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 NDVI Trend Analysis")
        fig = utils.plot_ndvi_trend(dates, ndvi_values, season)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("#### 🌱 Crop Prediction Details")
        st.markdown(f"**Predicted Crop:** {predicted_crop}")
        st.markdown(f"**Confidence:** {confidence:.1f}%")
        st.markdown(f"**Health Status:** {health_status}")
        
        ndvi_ranges = utils.get_indian_crop_ndvi_ranges()
        if predicted_crop in ndvi_ranges:
            crop_range = ndvi_ranges[predicted_crop]
            st.markdown(f"**Expected NDVI Range:** {crop_range['min']:.2f} - {crop_range['max']:.2f}")
    
    with col2:
        st.subheader("🗺️ Spatial Distribution")
        ndvi_map = utils.create_ndvi_map(current_ndvi, bbox, taluk)
        st_folium(ndvi_map, width=600, height=500)
        
        st.markdown("#### 📊 Regional Statistics")
        stats_col1, stats_col2 = st.columns(2)
        
        with stats_col1:
            st.metric("Max NDVI", f"{max(ndvi_values):.3f}")
            st.metric("Min NDVI", f"{min(ndvi_values):.3f}")
        
        with stats_col2:
            st.metric("Std Dev", f"{np.std(ndvi_values):.3f}")
            st.metric("Variance", f"{np.var(ndvi_values):.4f}")
    
    st.markdown("---")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("🎯 Crop Suitability Analysis")
        suitability_fig = utils.create_crop_suitability_chart(current_ndvi, season)
        st.plotly_chart(suitability_fig, use_container_width=True)
        
        st.info("""
        **How to read:** Higher scores indicate crops better suited to current NDVI conditions.
        The top-ranked crop is your best choice for current field conditions.
        """)
    
    with col4:
        st.subheader("📊 NDVI Health Gauge")
        gauge_fig = utils.create_ndvi_health_gauge(current_ndvi)
        st.plotly_chart(gauge_fig, use_container_width=True)
        
        st.markdown("#### Health Assessment")
        if current_ndvi >= 0.7:
            st.success("✅ Excellent vegetation health. Crops are thriving!")
        elif current_ndvi >= 0.5:
            st.info("ℹ️ Good vegetation health. Monitor for improvements.")
        elif current_ndvi >= 0.3:
            st.warning("⚠️ Fair vegetation. Consider irrigation or fertilization.")
        else:
            st.error("❌ Poor vegetation health. Immediate action recommended.")

elif analysis_type == "Yield Prediction":
    st.subheader("🌾 Crop Yield Prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("#### Input Parameters")
        area_acres = st.number_input("Area (Acres)", min_value=0.1, max_value=10000.0, value=1.0, step=0.1)
        
        is_valid, error_msg = utils.validate_area(area_acres)
        if not is_valid:
            st.error(f"⚠️ {error_msg}")
            area_acres = 1.0
        
        selected_crop = st.selectbox("Select Crop", utils.TUMKUR_CROPS)
        
        crop_name = selected_crop.split(" (")[0]
        estimated_yield = utils.get_yield_prediction(crop_name, current_ndvi, area_acres)
        
        st.markdown("#### Predicted Yield")
        st.metric("Estimated Yield (Quintals)", f"{estimated_yield}")
        
        st.info(f"""
        **Calculation based on:**
        - Current NDVI: {current_ndvi:.3f}
        - Area: {area_acres} acres
        - Crop: {selected_crop}
        """)
    
    with col1:
        st.markdown("#### Yield Trend Projection")
        
        yield_data = []
        for i, ndvi_val in enumerate(ndvi_values):
            yield_val = utils.get_yield_prediction(crop_name, ndvi_val, area_acres)
            yield_data.append(yield_val)
        
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=yield_data,
            mode='lines+markers',
            name='Estimated Yield',
            line=dict(color='#FF8C00', width=3),
            marker=dict(size=8)
        ))
        fig.update_layout(
            title=f'Yield Projection for {selected_crop}',
            xaxis_title='Date',
            yaxis_title='Yield (Quintals)',
            hovermode='x unified',
            template='plotly_white',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("#### Crop-wise Yield Potential")
        yield_comparison = []
        for crop in utils.TUMKUR_CROPS:
            crop_short = crop.split(" (")[0]
            crop_yield = utils.get_yield_prediction(crop_short, current_ndvi, 1)
            yield_comparison.append({
                'Crop': crop,
                'Yield per Acre (Quintals)': crop_yield
            })
        
        yield_df = pd.DataFrame(yield_comparison)
        st.dataframe(yield_df, use_container_width=True)

elif analysis_type == "Soil Moisture":
    st.subheader("💧 Soil Moisture Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        moisture_status, moisture_percent = utils.get_soil_moisture_estimate(current_ndvi)
        
        st.markdown("#### Current Soil Moisture")
        st.metric("Moisture Level", moisture_status)
        st.metric("Estimated %", f"{moisture_percent}%")
        
        st.progress(moisture_percent / 100)
        
        if moisture_percent < 30:
            st.warning("⚠️ Low soil moisture. Consider irrigation.")
        elif moisture_percent < 60:
            st.info("ℹ️ Moderate soil moisture. Monitor regularly.")
        else:
            st.success("✅ Good soil moisture levels.")
        
        st.markdown("#### Moisture Recommendations")
        if season.lower() == "kharif":
            st.markdown("""
            - Monsoon season: Rely on rainfall
            - Supplement with irrigation during dry spells
            - Ensure proper drainage
            """)
        elif season.lower() == "rabi":
            st.markdown("""
            - Winter season: Regular irrigation needed
            - Drip irrigation recommended
            - Water conservation is key
            """)
        else:
            st.markdown("""
            - Summer season: Intensive irrigation required
            - Early morning/evening watering
            - Mulching to retain moisture
            """)
    
    with col2:
        st.markdown("#### Moisture Trend")
        
        moisture_data = []
        for ndvi_val in ndvi_values:
            _, moisture_val = utils.get_soil_moisture_estimate(ndvi_val)
            moisture_data.append(moisture_val)
        
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=moisture_data,
            fill='tozeroy',
            mode='lines',
            name='Soil Moisture',
            line=dict(color='#4169E1', width=2)
        ))
        
        fig.add_hline(y=30, line_dash="dash", line_color="red", 
                     annotation_text="Low Threshold")
        fig.add_hline(y=60, line_dash="dash", line_color="green", 
                     annotation_text="Optimal Threshold")
        
        fig.update_layout(
            title='Soil Moisture Trend',
            xaxis_title='Date',
            yaxis_title='Moisture %',
            hovermode='x unified',
            template='plotly_white',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

else:
    st.subheader("🗺️ Land Use Classification")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### Current Land Classification")
        
        if current_ndvi < 0.3:
            land_use = "Fallow/Bare Soil"
            color = "🟤"
            description = "Land is currently not under cultivation"
        elif current_ndvi < 0.5:
            land_use = "Sparse Vegetation"
            color = "🟡"
            description = "Low density vegetation or early crop stage"
        elif current_ndvi < 0.7:
            land_use = "Moderate Cropland"
            color = "🟢"
            description = "Active cultivation with moderate vegetation"
        else:
            land_use = "Dense Cropland"
            color = "🟩"
            description = "Healthy, dense vegetation cover"
        
        st.markdown(f"### {color} {land_use}")
        st.info(description)
        
        st.markdown("#### Land Use Statistics")
        st.metric("Classification", land_use)
        st.metric("NDVI Value", f"{current_ndvi:.3f}")
        st.metric("Season", season)
        st.metric("Predicted Crop", predicted_crop)
        
    with col2:
        st.markdown("#### Land Use Distribution (Simulated)")
        
        land_use_data = {
            'Category': ['Dense Cropland', 'Moderate Cropland', 'Sparse Vegetation', 'Fallow Land'],
            'Percentage': [35, 40, 15, 10],
            'Area (Acres)': [3500, 4000, 1500, 1000]
        }
        
        df_land_use = pd.DataFrame(land_use_data)
        
        import plotly.graph_objects as go
        fig = go.Figure(data=[go.Pie(
            labels=df_land_use['Category'],
            values=df_land_use['Percentage'],
            marker=dict(colors=['#228B22', '#90EE90', '#DAA520', '#8B4513']),
            hole=0.3
        )])
        fig.update_layout(
            title='Land Use Distribution',
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.dataframe(df_land_use, use_container_width=True)

st.divider()

st.markdown("### 📋 Additional Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 🌾 Seasonal Crops")
    if season.lower() in utils.get_tumkur_crop_calendar():
        for crop in utils.get_tumkur_crop_calendar()[season.lower()]:
            st.markdown(f"✓ {crop}")

with col2:
    st.markdown("#### 🏛️ Government Schemes")
    st.markdown("""
    - PM-KISAN Support
    - Crop Insurance (PMFBY)
    - Soil Health Card
    - MSP Benefits
    """)

with col3:
    st.markdown("#### 📞 Support")
    st.markdown("""
    - Agricultural Officer
    - Krishi Vigyan Kendra
    - Weather Helpline
    - Market Information
    """)

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Crop Mapping System - Tumkur District Agricultural Monitoring</div>",
    unsafe_allow_html=True
)
