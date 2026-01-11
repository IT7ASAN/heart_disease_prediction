"""
Heart Disease Prediction AI System - User Interface
Modern Streamlit interface for heart disease prediction
"""

import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json
import sys
import os
import io
import hashlib

# Add core library path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from core.ai_pipeline import HeartDiseasePredictor

# Page settings
st.set_page_config(
    page_title="Heart Disease Prediction AI System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern light theme
st.markdown("""
<style>
/* Modern light theme */
.main {
    background-color: #f8f9fa;
}

/* Header styling */
.css-1d391kg {
    background-color: #ffffff;
    border-bottom: 1px solid #e9ecef;
}

/* Sidebar styling */
.css-1cypcdb {
    background-color: #ffffff;
}

/* Card styling */
.card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
    margin: 10px 0;
    border: 1px solid #e9ecef;
    transition: transform 0.3s ease;
}

.card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 25px rgba(0, 0, 0, 0.1);
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px;
    padding: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
}

.metric-value {
    font-size: 32px;
    font-weight: bold;
    margin-bottom: 5px;
}

.metric-label {
    font-size: 14px;
    opacity: 0.9;
    margin-bottom: 0;
}

/* Risk level indicators */
.risk-high {
    background: linear-gradient(135deg, #FF416C 0%, #FF4B2B 100%);
    color: white;
    padding: 8px 16px;
    border-radius: 20px;
    font-weight: bold;
    display: inline-block;
}

.risk-medium {
    background: linear-gradient(135deg, #FFB347 0%, #FFCC33 100%);
    color: white;
    padding: 8px 16px;
    border-radius: 20px;
    font-weight: bold;
    display: inline-block;
}

.risk-low {
    background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%);
    color: white;
    padding: 8px 16px;
    border-radius: 20px;
    font-weight: bold;
    display: inline-block;
}

/* Status indicators */
.status-healthy {
    color: #28a745;
    font-weight: bold;
}

.status-sick {
    color: #dc3545;
    font-weight: bold;
}

/* Button styling */
.stButton > button {
    border-radius: 8px;
    border: none;
    padding: 10px 24px;
    font-weight: 600;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
}

/* Input styling */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div > select {
    border-radius: 8px;
    border: 1px solid #dee2e6;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 10px 20px;
}

/* Table styling */
.stDataFrame {
    border-radius: 8px;
    overflow: hidden;
}

/* Progress bar */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
}

/* Alert boxes */
.stAlert {
    border-radius: 8px;
}

/* Custom container for patient cards */
.patient-card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    margin: 10px 0;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    border-left: 5px solid #667eea;
}

.patient-card:hover {
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
}

/* Patient details within card */
.patient-details {
    background: #f8f9fa;
    border-radius: 8px;
    padding: 15px;
    margin-top: 10px;
    border-left: 3px solid #667eea;
}

/* Expandable card */
.expandable-card {
    cursor: pointer;
    transition: all 0.3s ease;
}

.expandable-card:hover {
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
}

/* Form containers */
.form-container {
    background: white;
    border-radius: 12px;
    padding: 25px;
    margin: 15px 0;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
}

/* Badge styling */
.badge {
    display: inline-block;
    padding: 4px 8px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
    margin: 2px;
}

.badge-training {
    background: #e3f2fd;
    color: #1976d2;
}

.badge-testing {
    background: #fff3e0;
    color: #f57c00;
}

.badge-validation {
    background: #f3e5f5;
    color: #7b1fa2;
}

/* Delete button */
.delete-button {
    background: #dc3545;
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 14px;
    margin-top: 10px;
    transition: all 0.3s ease;
}

.delete-button:hover {
    background: #c82333;
    transform: translateY(-1px);
}

/* Details container */
.details-container {
    background: white;
    border-radius: 10px;
    padding: 20px;
    margin-top: 15px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    border: 1px solid #e9ecef;
}

/* Filter chips */
.filter-chip {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
    margin: 2px;
    background: #e9ecef;
    color: #495057;
    cursor: pointer;
    transition: all 0.3s ease;
}

.filter-chip:hover {
    background: #dee2e6;
}

.filter-chip.active {
    background: #667eea;
    color: white;
}

/* System status */
.system-online {
    color: #28a745;
    font-weight: bold;
    background: #d4edda;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
}

.system-offline {
    color: #dc3545;
    font-weight: bold;
    background: #f8d7da;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    try:
        # Create necessary folders
        os.makedirs('data', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        os.makedirs('backups', exist_ok=True)
        
        # Create predictor instance
        st.session_state.predictor = HeartDiseasePredictor()
        
        # Try to load pre-trained models
        loaded = st.session_state.predictor.load_models()
        
        if not loaded:
            # If no models, create sample data and train models
            st.session_state.predictor.load_and_preprocess_data()
            st.session_state.predictor.train_ml_models()
            st.session_state.predictor.evaluate_models()
            st.session_state.predictor.save_models()
        else:
            # Load data without updating from history
            st.session_state.predictor.load_and_preprocess_data(update_from_history=False)
            
    except Exception as e:
        st.error(f"Model loading error: {str(e)}")
        # Create new instance with basic initialization
        st.session_state.predictor = HeartDiseasePredictor()
        st.session_state.predictor.load_and_preprocess_data()
        st.session_state.predictor.train_ml_models()
        st.session_state.predictor.evaluate_models()
        st.session_state.predictor.save_models()

if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

if 'batch_predictions' not in st.session_state:
    st.session_state.batch_predictions = []

if 'system_stats' not in st.session_state:
    st.session_state.system_stats = {}

if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False

if 'selected_patient' not in st.session_state:
    st.session_state.selected_patient = None

if 'recent_patients' not in st.session_state:
    st.session_state.recent_patients = None

if 'expanded_patients' not in st.session_state:
    st.session_state.expanded_patients = {}

if 'selected_records' not in st.session_state:
    st.session_state.selected_records = set()

if 'show_training_data' not in st.session_state:
    st.session_state.show_training_data = False

class HeartDiseaseUI:
    def __init__(self):
        self.predictor = st.session_state.predictor
        
    def create_header(self):
        """Create page header"""
        col1, col2, col3 = st.columns([6, 2, 1])
        
        with col1:
            st.title("❤️ Heart Disease Prediction AI System")
            st.caption("Advanced AI System for Heart Disease Risk Assessment")
        
        with col2:
            # System status
            if self.predictor.ml_models:
                st.markdown('<div class="system-online">✅ Online</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="system-offline">❌ Offline</div>', unsafe_allow_html=True)
        
        with col3:
            if st.button("🔄 Refresh", key="refresh_btn", use_container_width=True):
                st.session_state.data_loaded = False
                st.rerun()
    
    def create_sidebar(self):
        """Create sidebar with statistics"""
        with st.sidebar:
            st.markdown("## 🏥 Heart Disease AI")
            st.markdown("---")
            
            # System information
            st.markdown("### 📊 System Info")
            
            try:
                data_stats = self.predictor.get_data_statistics()
                model_stats = self.predictor.get_model_statistics()
                
                st.markdown(f"""
                **Version:** 2.3.1  
                **Models:** {len(model_stats.get('models_trained', []))} trained  
                **Target Accuracy:** ≥ 90%  
                **Last Updated:** {data_stats.get('last_updated', datetime.now().strftime('%Y-%m-%d %H:%M'))}
                """)
                
                # Total patients
                total_all = data_stats.get('total_all_patients', 0)
                st.metric("Total Patients", total_all)
                
            except Exception as e:
                st.markdown(f"""
                **Version:** 2.3.1  
                **Models:** 3 trained  
                **Target Accuracy:** ≥ 90%  
                **Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}
                """)
            
            st.markdown("---")
            
            # Quick statistics
            st.markdown("### 📈 Quick Stats")
            
            try:
                data_stats = self.predictor.get_data_statistics()
                if data_stats:
                    recent_stats = data_stats.get('recent_patients_stats', {})
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        total_patients = data_stats.get('total_patients', 0)
                        st.metric("System Patients", total_patients)
                    with col2:
                        sick_patients = recent_stats.get('sick_count', 0)
                        st.metric("Sick Patients", sick_patients)
                    
                    # Historical records
                    historical = data_stats.get('historical_records', 0)
                    st.metric("Prediction Records", historical)
                    
                    # Best model accuracy
                    model_stats = self.predictor.get_model_statistics()
                    best_acc = model_stats.get('best_accuracy', 0)
                    st.metric("Best Accuracy", f"{best_acc:.1%}")
            except Exception as e:
                st.info("Loading statistics...")
            
            st.markdown("---")
            
            # System controls
            st.markdown("### ⚙️ System Controls")
            
            if st.button("🔄 Update System", use_container_width=True, type="secondary"):
                try:
                    with st.spinner("Updating system..."):
                        # Don't update training data with history
                        self.predictor.load_and_preprocess_data(update_from_history=False)
                        st.success("✅ System updated successfully!")
                        st.session_state.data_loaded = False
                        st.rerun()
                except Exception as e:
                    st.error(f"Error: {str(e)}")
            
            # Retrain models button
            if st.button("🤖 Retrain Models", use_container_width=True, type="secondary"):
                try:
                    with st.spinner("Retraining models for better accuracy..."):
                        self.predictor.train_ml_models(retrain=True)
                        self.predictor.evaluate_models()
                        self.predictor.save_models()
                        st.success("✅ Models retrained successfully!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error retraining models: {str(e)}")
            
            st.markdown("---")
            
            # Medical disclaimer
            st.warning("""
            ⚕️ **Medical Disclaimer**
            
            This system is a decision support tool and not a substitute for professional medical diagnosis. 
            Always consult with a healthcare professional.
            """)
    
    def render_dashboard(self):
        """Display dashboard page with comprehensive statistics"""
        st.header("📊 Dashboard")
        
        try:
            # Update statistics
            self.update_system_statistics()
            
            # Get statistics
            data_stats = self.predictor.get_data_statistics()
            model_stats = self.predictor.get_model_statistics()
            
            # Get recent patients (last 100)
            recent_patients = self.predictor.get_recent_patients(100)
            recent_stats = self.predictor.get_patient_statistics(100)
            
            # System overview cards
            st.subheader("🏥 System Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_all_patients = data_stats.get('total_all_patients', 0)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{total_all_patients}</div>
                    <div class="metric-label">Total Patients</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                training_samples = data_stats.get('training_samples', 0)
                total_system = data_stats.get('total_patients', 1)
                training_percent = (training_samples / total_system) * 100 if total_system > 0 else 0
                    
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{training_samples}</div>
                    <div class="metric-label">Training Data</div>
                    <div style="font-size: 12px; opacity: 0.8;">({training_percent:.0f}%)</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                testing_samples = data_stats.get('testing_samples', 0)
                testing_percent = (testing_samples / total_system) * 100 if total_system > 0 else 0
                    
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{testing_samples}</div>
                    <div class="metric-label">Testing Data</div>
                    <div style="font-size: 12px; opacity: 0.8;">({testing_percent:.0f}%)</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                best_model = model_stats.get('best_model', 'N/A')
                best_accuracy = model_stats.get('best_accuracy', 0)
                
                # Extract short model name
                if best_model and best_model != 'N/A':
                    if best_model == 'LogisticRegression':
                        short_model = 'Logistic'
                    elif best_model == 'RandomForest':
                        short_model = 'Random Forest'
                    elif best_model == 'GradientBoosting':
                        short_model = 'Gradient Boost'
                    else:
                        short_model = best_model[:12]
                else:
                    short_model = 'N/A'
                    
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{short_model}</div>
                    <div class="metric-label">Best Model</div>
                    <div style="font-size: 12px; opacity: 0.8;">{best_accuracy:.1%} accuracy</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Detailed statistics in tabs
            st.markdown("---")
            tab1, tab2, tab3 = st.tabs(["📈 Data Statistics", "🤖 Model Performance", "👥 Recent Patients"])
            
            with tab1:
                col1, col2 = st.columns(2)
                
                with col1:
                    # Data quality card
                    data_quality = data_stats.get('data_quality', 'Unknown')
                    quality_color = {
                        'Good': '#28a745',
                        'Has Missing Values': '#ffc107',
                        'Unknown': '#6c757d',
                        'No Data': '#6c757d',
                        'Error': '#dc3545'
                    }.get(data_quality, '#6c757d')
                    
                    st.markdown(f"""
                    <div class="card">
                        <h4>📊 Data Quality</h4>
                        <p><strong style="color: {quality_color}">{data_quality}</strong></p>
                        <p>🔢 System Patients: <strong>{data_stats.get('total_patients', 0)}</strong></p>
                        <p>📁 Prediction Records: <strong>{data_stats.get('historical_records', 0)}</strong></p>
                        <p>📈 Total Patients (All): <strong>{data_stats.get('total_all_patients', 0)}</strong></p>
                        <p>📊 Features: <strong>{data_stats.get('features_count', 0)}</strong></p>
                        <p>✅ Positive Cases: <strong>{data_stats.get('positive_cases', 0)} ({data_stats.get('positive_percentage', 0):.1f}%)</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    # Recent patients statistics
                    st.markdown(f"""
                    <div class="card">
                        <h4>👥 Recent System Patients (Last 100)</h4>
                        <p>🟢 Healthy: <strong>{recent_stats.get('healthy_count', 0)}</strong></p>
                        <p>🔴 Sick: <strong>{recent_stats.get('sick_count', 0)} ({recent_stats.get('sick_percentage', 0):.1f}%)</strong></p>
                        <p>⚠️ High Risk: <strong>{recent_stats.get('high_risk_count', 0)}</strong></p>
                        <p>📊 Average Age: <strong>{recent_stats.get('avg_age', 0):.1f}</strong></p>
                        <p>🎯 Training: <strong>{recent_stats.get('training_count', 0)}</strong></p>
                        <p>🧪 Testing: <strong>{recent_stats.get('testing_count', 0)}</strong></p>
                        <p>📋 Validation: <strong>{recent_stats.get('validation_count', 0)}</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Feature distribution
                st.subheader("📊 Feature Distribution")
                if self.predictor.data is not None and not self.predictor.data.empty:
                    numeric_features = [col for col in self.predictor.data.columns 
                                      if col not in ['patient_id', 'patient_name', 'target', 'record_type'] and 
                                      self.predictor.data[col].dtype in ['int64', 'float64']]
                    
                    if numeric_features:
                        selected_feature = st.selectbox("Select Feature", numeric_features[:6], key="feature_select")
                        
                        fig = px.histogram(
                            self.predictor.data,
                            x=selected_feature,
                            color='target',
                            nbins=30,
                            title=f'Distribution of {selected_feature}',
                            labels={'target': 'Status', selected_feature: selected_feature.replace('_', ' ').title()},
                            color_discrete_map={0: '#00b09b', 1: '#ff416c'},
                            opacity=0.7
                        )
                        
                        fig.update_layout(
                            height=400,
                            plot_bgcolor='rgba(240, 240, 240, 0.5)',
                            paper_bgcolor='rgba(255, 255, 255, 0.9)',
                            font=dict(size=12)
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No numeric features available for visualization.")
                else:
                    st.info("No data available for feature distribution.")
            
            with tab2:
                # Model performance metrics
                if model_stats.get('testing_metrics'):
                    models = list(model_stats['testing_metrics'].keys())
                    metrics_data = []
                    
                    for model in models:
                        metrics = model_stats['testing_metrics'][model]
                        metrics_data.append({
                            'Model': model,
                            'Accuracy': metrics.get('accuracy', 0) * 100,
                            'Precision': metrics.get('precision', 0) * 100,
                            'Recall': metrics.get('recall', 0) * 100,
                            'F1-Score': metrics.get('f1_score', 0) * 100,
                            'AUC': metrics.get('auc', 0) * 100
                        })
                    
                    if metrics_data:
                        metrics_df = pd.DataFrame(metrics_data)
                        
                        # Bar chart
                        fig = px.bar(
                            metrics_df.melt(id_vars=['Model'], var_name='Metric', value_name='Value'),
                            x='Model',
                            y='Value',
                            color='Metric',
                            barmode='group',
                            title='Model Performance Metrics',
                            labels={'Value': 'Percentage (%)'},
                            color_discrete_sequence=['#667eea', '#764ba2', '#ff416c', '#ffb347', '#00b09b']
                        )
                        
                        fig.add_hline(
                            y=90,
                            line_dash="dash",
                            line_color="green",
                            annotation_text="90% Target",
                            annotation_position="top right",
                            annotation_font=dict(color="green", size=12)
                        )
                        
                        fig.update_layout(
                            height=500,
                            xaxis_title="Models",
                            yaxis_title='Percentage (%)',
                            legend_title="Metrics",
                            hovermode='x unified',
                            plot_bgcolor='rgba(240, 240, 240, 0.5)',
                            paper_bgcolor='rgba(255, 255, 255, 0.9)'
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Metrics table
                        styled_df = metrics_df.style.format({
                            'Accuracy': '{:.2f}',
                            'Precision': '{:.2f}',
                            'Recall': '{:.2f}',
                            'F1-Score': '{:.2f}',
                            'AUC': '{:.2f}'
                        }).background_gradient(
                            subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'],
                            cmap='RdYlGn'
                        )
                        
                        st.dataframe(
                            styled_df,
                            use_container_width=True,
                            hide_index=True
                        )
                        
                        # Model recommendation
                        best_model_name = model_stats.get('best_model', '')
                        best_accuracy_val = model_stats.get('best_accuracy', 0)
                        
                        if best_accuracy_val >= 0.9:
                            st.success(f"✅ **{best_model_name}** achieved target accuracy of ≥90%!")
                        elif best_accuracy_val >= 0.85:
                            st.info(f"⚠️ **{best_model_name}** is close to target accuracy. Consider retraining models.")
                        else:
                            st.warning(f"⚠️ **{best_model_name}** needs improvement. Accuracy: {best_accuracy_val:.1%}")
                            
                    else:
                        st.info("No model performance metrics available.")
                else:
                    st.info("Model performance metrics not available yet.")
            
            with tab3:
                # Display recent patients
                st.subheader("👥 Recent System Patients (Last 100)")
                
                if recent_patients is not None and not recent_patients.empty:
                    # Filter options
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        show_status = st.selectbox("Filter by Status", ["All", "Healthy", "Sick"], key="status_filter")
                    
                    with col2:
                        show_risk = st.selectbox("Filter by Risk", ["All", "High Risk", "Medium Risk", "Low Risk"], key="risk_filter")
                    
                    with col3:
                        show_type = st.selectbox("Filter by Type", ["All", "Training", "Testing", "Validation"], key="type_filter")
                    
                    # Apply filters
                    filtered_data = recent_patients.copy()
                    
                    if show_status != "All":
                        filtered_data = filtered_data[filtered_data['status'] == show_status]
                    
                    if show_risk != "All":
                        filtered_data = filtered_data[filtered_data['risk_assessment'] == show_risk]
                    
                    if show_type != "All":
                        filtered_data = filtered_data[filtered_data['record_type'] == show_type]
                    
                    # Display statistics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Showing", len(filtered_data))
                    with col2:
                        healthy_count = len(filtered_data[filtered_data['status'] == 'Healthy']) if 'status' in filtered_data.columns else 0
                        st.metric("Healthy", healthy_count)
                    with col3:
                        sick_count = len(filtered_data[filtered_data['status'] == 'Sick']) if 'status' in filtered_data.columns else 0
                        st.metric("Sick", sick_count)
                    with col4:
                        avg_age = filtered_data['age'].mean() if 'age' in filtered_data.columns and not filtered_data.empty else 0
                        st.metric("Avg Age", f"{avg_age:.1f}")
                    
                    # Display patient cards
                    st.markdown("---")
                    
                    if filtered_data.empty:
                        st.info("No patients match the selected filters.")
                    else:
                        for idx, row in filtered_data.iterrows():
                            # Determine card color based on risk
                            risk_level = row['risk_assessment'] if 'risk_assessment' in row else 'Unknown'
                            if risk_level == 'High Risk':
                                card_color = "#ff416c"
                                risk_class = "risk-high"
                            elif risk_level == 'Medium Risk':
                                card_color = "#ffb347"
                                risk_class = "risk-medium"
                            else:
                                card_color = "#00b09b"
                                risk_class = "risk-low"
                            
                            # Determine record type badge
                            record_type = row['record_type'] if 'record_type' in row else 'Unknown'
                            if record_type == 'Training':
                                badge_class = "badge-training"
                                badge_text = "Training"
                            elif record_type == 'Testing':
                                badge_class = "badge-testing"
                                badge_text = "Testing"
                            else:
                                badge_class = "badge-validation"
                                badge_text = "Validation"
                            
                            # Create patient card
                            patient_id = f"patient_{row['patient_id']}"
                            
                            col1, col2 = st.columns([4, 2])
                            
                            with col1:
                                st.markdown(f"""
                                <div class="patient-card">
                                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
                                        <div style="font-size: 24px; color: {'#dc3545' if row['status'] == 'Sick' else '#28a745'};">{"❤️" if row['status'] == 'Sick' else "💚"}</div>
                                        <div>
                                            <h4 style="margin: 0;">{row['patient_name']}</h4>
                                            <p style="margin: 0; font-size: 12px; color: #666;">ID: {row['patient_id']}</p>
                                        </div>
                                    </div>
                                    <div style="display: flex; gap: 10px; flex-wrap: wrap;">
                                        <span class="{risk_class}">{risk_level}</span>
                                        <span class="badge {badge_class}">{badge_text}</span>
                                    </div>
                                    <div style="margin-top: 10px; font-size: 14px;">
                                        <p style="margin: 2px 0;">Age: {row['age']} | BP: {row['blood_pressure']} | Chol: {row['cholesterol']}</p>
                                        <p style="margin: 2px 0;">HR: {row['heart_rate']} | BS: {row['blood_sugar']}</p>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            with col2:
                                # Export button
                                if st.button("📤 Export", key=f"export_{patient_id}", use_container_width=True):
                                    self.export_single_patient(row)
                                
                                # Delete button for system patients
                                if st.button("🗑️ Delete", key=f"delete_sys_{patient_id}", use_container_width=True):
                                    if st.warning("Are you sure you want to delete this patient from system data?"):
                                        if self.predictor.delete_system_patient(row['patient_id']):
                                            st.success("Patient deleted successfully!")
                                            st.rerun()
                            
                            st.markdown("---")
                    
                    # Export all option
                    if st.button("📥 Export All to Excel", key="export_all"):
                        csv = filtered_data.to_csv(index=False)
                        st.download_button(
                            label="Download CSV",
                            data=csv,
                            file_name=f"system_patients_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                else:
                    st.info("No recent patient data available.")
            
            # System health
            st.markdown("---")
            st.subheader("🩺 System Health")
            
            health_cols = st.columns(4)
            
            with health_cols[0]:
                # Data health
                data_health = "Excellent" if data_stats.get('data_quality') == 'Good' else "Good" if data_stats.get('total_patients', 0) > 100 else "Needs Attention"
                health_score = 100 if data_health == "Excellent" else 80 if data_health == "Good" else 60
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=health_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Data Health"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#28a745" if health_score >= 80 else "#ffc107" if health_score >= 60 else "#dc3545"},
                        'steps': [
                            {'range': [0, 60], 'color': "#dc3545"},
                            {'range': [60, 80], 'color': "#ffc107"},
                            {'range': [80, 100], 'color': "#28a745"}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 2},
                            'thickness': 0.75,
                            'value': health_score
                        }
                    }
                ))
                
                fig.update_layout(height=200)
                st.plotly_chart(fig, use_container_width=True)
            
            with health_cols[1]:
                # Model health
                model_health_score = model_stats.get('best_accuracy', 0) * 100
                model_health = "Excellent" if model_health_score >= 90 else "Good" if model_health_score >= 85 else "Needs Training"
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=model_health_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Model Health"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#28a745" if model_health_score >= 90 else "#ffc107" if model_health_score >= 85 else "#dc3545"},
                        'steps': [
                            {'range': [0, 85], 'color': "#dc3545"},
                            {'range': [85, 90], 'color': "#ffc107"},
                            {'range': [90, 100], 'color': "#28a745"}
                        ]
                    }
                ))
                
                fig.update_layout(height=200)
                st.plotly_chart(fig, use_container_width=True)
            
            with health_cols[2]:
                # System activity
                if self.predictor.patient_history:
                    try:
                        timestamps = []
                        for p in self.predictor.patient_history:
                            ts = p.get('timestamp', '')
                            if ts:
                                try:
                                    if 'Z' in ts:
                                        ts = ts.replace('Z', '+00:00')
                                    timestamps.append(datetime.fromisoformat(ts))
                                except:
                                    pass
                        
                        if timestamps:
                            first_pred = min(timestamps)
                            uptime_days = (datetime.now() - first_pred).days
                            
                            fig = go.Figure(go.Indicator(
                                mode="number",
                                value=uptime_days,
                                domain={'x': [0, 1], 'y': [0, 1]},
                                title={'text': "System Activity"},
                                number={'suffix': " days"}
                            ))
                            
                            fig.update_layout(height=200)
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.metric("System Activity", "N/A")
                    except:
                        st.metric("System Activity", "N/A")
                else:
                    st.metric("System Activity", "0 days")
            
            with health_cols[3]:
                # Active predictions
                if self.predictor.patient_history:
                    try:
                        recent_predictions = []
                        for p in self.predictor.patient_history:
                            ts = p.get('timestamp', '')
                            if ts:
                                try:
                                    if 'Z' in ts:
                                        ts = ts.replace('Z', '+00:00')
                                    pred_date = datetime.fromisoformat(ts)
                                    if (datetime.now() - pred_date).days <= 7:
                                        recent_predictions.append(p)
                                except:
                                    pass
                        
                        weekly_count = len(recent_predictions)
                        
                        fig = go.Figure(go.Indicator(
                            mode="number",
                            value=weekly_count,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "Weekly Predictions"},
                            number={'suffix': " predictions"}
                        ))
                        
                        fig.update_layout(height=200)
                        st.plotly_chart(fig, use_container_width=True)
                    except:
                        st.metric("Weekly Predictions", "0")
                else:
                    st.metric("Weekly Predictions", "0")
            
            # Update system statistics
            st.session_state.system_stats = {
                'data_stats': data_stats,
                'model_stats': model_stats,
                'patient_history_count': len(self.predictor.patient_history),
                'recent_patients_count': len(recent_patients) if recent_patients is not None else 0,
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        
        except Exception as e:
            st.error(f"Error loading dashboard: {str(e)}")
            st.info("Please try refreshing the page or updating system data.")
    
    def export_single_patient(self, patient_data):
        """Export single patient data to Excel"""
        try:
            # Create DataFrame with patient data
            export_data = pd.DataFrame([{
                'Patient ID': patient_data['patient_id'],
                'Patient Name': patient_data['patient_name'],
                'Age': patient_data['age'],
                'Blood Pressure': patient_data['blood_pressure'],
                'Cholesterol': patient_data['cholesterol'],
                'Heart Rate': patient_data['heart_rate'],
                'Blood Sugar': patient_data['blood_sugar'],
                'Chest Pain': patient_data['chest_pain'],
                'Exercise Angina': patient_data['exercise_angina'],
                'ST Depression': patient_data['st_depression'],
                'Vessels Colored': patient_data['vessels_colored'],
                'Thalassemia': patient_data['thalassemia'],
                'Status': patient_data['status'],
                'Risk Assessment': patient_data.get('risk_assessment', 'N/A'),
                'Record Type': patient_data.get('record_type', 'N/A')
            }])
            
            # Create Excel file
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                export_data.to_excel(writer, index=False, sheet_name='Patient Data')
                writer._save()
            
            # Provide download button
            st.download_button(
                label="📥 Download Patient Data",
                data=output.getvalue(),
                file_name=f"patient_{patient_data['patient_name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            
        except Exception as e:
            st.error(f"Error exporting patient data: {str(e)}")
    
    def update_system_statistics(self):
        """Update system statistics"""
        try:
            # Load data if not loaded
            if not st.session_state.data_loaded:
                self.predictor.load_and_preprocess_data(update_from_history=False)
                st.session_state.data_loaded = True
            
            # Update statistics
            data_stats = self.predictor.get_data_statistics()
            model_stats = self.predictor.get_model_statistics()
            
            st.session_state.system_stats = {
                'data_stats': data_stats,
                'model_stats': model_stats,
                'patient_history': self.predictor.patient_history,
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
        except Exception as e:
            st.error(f"Error updating statistics: {str(e)}")
    
    def render_manual_input(self):
        """Display manual input page"""
        st.header("🩺 Manual Patient Analysis")
        
        # Medical disclaimer
        st.warning("⚕️ **Medical Disclaimer**: This tool is for decision support only. Always consult healthcare professionals.")
        
        # Patient information form
        st.subheader("Patient Information - All Parameters")
        
        # Use form for better organization
        with st.form("patient_form", clear_on_submit=False):
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                # Patient name
                patient_name = st.text_input(
                    "Patient Name *",
                    placeholder="Enter patient name",
                    help="Full name of the patient",
                    key="patient_name_input"
                )
                
                # Age with tooltip
                age = st.number_input(
                    "Age (years) *",
                    min_value=20,
                    max_value=100,
                    value=50,
                    help="Patient age in years (20-100)",
                    key="age_input"
                )
                
                # Blood pressure with tooltip
                blood_pressure = st.number_input(
                    "Blood Pressure (mmHg) *",
                    min_value=80,
                    max_value=200,
                    value=120,
                    help="Systolic blood pressure measurement (80-200 mmHg)",
                    key="bp_input"
                )
            
            with col2:
                # Cholesterol with tooltip
                cholesterol = st.number_input(
                    "Cholesterol (mg/dL) *",
                    min_value=120,
                    max_value=400,
                    value=200,
                    help="Total cholesterol level (120-400 mg/dL)",
                    key="chol_input"
                )
                
                # Heart rate with tooltip
                heart_rate = st.number_input(
                    "Heart Rate (bpm) *",
                    min_value=40,
                    max_value=130,
                    value=75,
                    help="Resting heart rate (40-130 beats per minute)",
                    key="hr_input"
                )
                
                # Blood sugar with tooltip
                blood_sugar = st.number_input(
                    "Blood Sugar (mg/dL) *",
                    min_value=60,
                    max_value=300,
                    value=100,
                    help="Fasting blood glucose level (60-300 mg/dL)",
                    key="bs_input"
                )
            
            with col3:
                # Chest pain type
                chest_pain_options = [
                    "0 - No pain",
                    "1 - Atypical pain",
                    "2 - Non-anginal pain",
                    "3 - Typical angina"
                ]
                
                chest_pain_display = st.selectbox(
                    "Chest Pain Type *",
                    options=chest_pain_options,
                    index=0,
                    help="Type of chest pain experienced",
                    key="cp_input"
                )
                
                # Extract numeric value
                chest_pain = int(chest_pain_display.split(' - ')[0])
                
                # Exercise induced angina
                exercise_angina = st.radio(
                    "Exercise Induced Angina *",
                    options=["No", "Yes"],
                    horizontal=True,
                    help="Chest pain during physical activity",
                    key="exang_input"
                )
                exercise_angina = 1 if exercise_angina == "Yes" else 0
                
                # ST depression
                st_depression = st.slider(
                    "ST Depression (mm) *",
                    min_value=0.0,
                    max_value=6.0,
                    value=0.0,
                    step=0.1,
                    help="ST segment depression on ECG (0-6 mm)",
                    key="st_input"
                )
            
            with col4:
                # Thalassemia
                thalassemia_options = [
                    "0 - Normal",
                    "1 - Fixed defect",
                    "2 - Reversible defect"
                ]
                
                thalassemia_display = st.selectbox(
                    "Thalassemia *",
                    options=thalassemia_options,
                    index=0,
                    help="Thalassemia status",
                    key="thal_input"
                )
                
                # Extract numeric value
                thalassemia = int(thalassemia_display.split(' - ')[0])
                
                # BMI (Body Mass Index)
                bmi = st.number_input(
                    "BMI (kg/m²) *",
                    min_value=10.0,
                    max_value=60.0,
                    value=25.0,
                    step=0.1,
                    help="Body Mass Index (10-60)",
                    key="bmi_input"
                )
                
                # Smoking status
                smoking_options = [
                    "0 - Never smoked",
                    "1 - Former smoker",
                    "2 - Current smoker"
                ]
                
                smoking_display = st.selectbox(
                    "Smoking Status *",
                    options=smoking_options,
                    index=0,
                    help="Smoking status of the patient",
                    key="smoking_input"
                )
                
                # Extract numeric value
                smoking_status = int(smoking_display.split(' - ')[0])
            
            # Form buttons
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                col_left, col_right = st.columns(2)
                
                with col_left:
                    analyze_btn = st.form_submit_button(
                        "Search Analyze Patient",
                        type="primary",
                        use_container_width=True
                    )
                
                with col_right:
                    clear_btn = st.form_submit_button(
                        "Clear Form",
                        type="secondary",
                        use_container_width=True
                    )
        
        if clear_btn:
            st.rerun()
        
        if analyze_btn:
            # Validate required fields
            if not patient_name.strip():
                st.error("Patient name is required!")
                return
            
            # Prepare patient data
            patient_data = {
                'patient_name': patient_name.strip(),
                'age': age,
                'blood_pressure': blood_pressure,
                'cholesterol': cholesterol,
                'heart_rate': heart_rate,
                'blood_sugar': blood_sugar,
                'chest_pain': chest_pain,
                'exercise_angina': exercise_angina,
                'st_depression': st_depression,
                'vessels_colored': 0,  # Default value since removed from UI
                'thalassemia': thalassemia,
                'BMI': bmi,
                'smoking_status': smoking_status
            }
            
            # Perform prediction
            with st.spinner("جاري تحليل بيانات المريض..."):
                try:
                    # Ensure models are loaded
                    if not self.predictor.ml_models:
                        st.info("⏳ تحميل النماذج...")
                        loaded = self.predictor.load_models()
                        if not loaded:
                            st.warning("⚠️ لم يتم العثور على نماذج محفوظة. جاري التدريب...")
                            self.predictor.load_and_preprocess_data()
                            self.predictor.train_ml_models()
                            self.predictor.save_models()
                            st.success("✅ تم تدريب النماذج بنجاح!")
                    
                    prediction = self.predictor.predict_patient(patient_data, save_to_history=True)
                    
                    # Display results
                    self.display_prediction_results(prediction, patient_data)
                    
                    # Force update of system statistics
                    st.session_state.data_loaded = False
                    st.session_state.system_stats = {}
                    
                    # Show success message
                    st.success(f"✅ Patient '{patient_name}' added to history!")
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    def display_prediction_results(self, prediction, patient_data):
        """Display prediction results"""
        st.success("✅ Analysis Complete!")
        
        # Display results in tabs
        tab1, tab2, tab3 = st.tabs([
            "📊 Prediction Results",
            "⚠️ Risk Factors",
            "💡 Recommendations"
        ])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                # Final prediction
                st.subheader("Final Prediction")
                
                final_pred = prediction.get('final_prediction', -1)
                avg_prob = prediction.get('avg_probability', 0.0)
                risk_level = prediction.get('risk_level', 'Unknown')
                
                # Debug info (will remove later)
                if final_pred == -1 or avg_prob == 0.0:
                    st.warning(f"⚠️ Debug: Models may not be loaded. final_pred={final_pred}, avg_prob={avg_prob}")
                    st.info("Attempting to reload models...")
                    try:
                        self.predictor.load_models()
                        st.success("Models reloaded successfully!")
                    except Exception as e:
                        st.error(f"Error reloading models: {str(e)}")
                
                # Determine colors based on risk level
                if "HIGH" in risk_level.upper() or "CRITICAL" in risk_level.upper():
                    color = "#ff416c"
                    bg_color = "#ff416c20"
                elif "MODERATE" in risk_level.upper() or "MEDIUM" in risk_level.upper():
                    color = "#ffb347"
                    bg_color = "#ffb34720"
                elif "MILD" in risk_level.upper() or "LOW" in risk_level.upper():
                    color = "#00b09b"
                    bg_color = "#00b09b20"
                else:
                    color = "#808080"
                    bg_color = "#80808020"
                
                # Determine prediction text
                if final_pred == 1:
                    pred_text = "🔴 مريض (Sick)"
                elif final_pred == 0:
                    pred_text = "🟢 بصحة جيدة (Healthy)"
                else:
                    pred_text = "⚪ غير معروف (Unknown)"
                
                # Display result card
                st.markdown(f"""
                <div style="background-color:{bg_color}; padding:25px; border-radius:12px; text-align:center; border-left:5px solid {color}; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
                    <h1 style="color:{color}; margin-bottom:10px;">{pred_text}</h1>
                    <h3 style="color:{color}; margin-top:0;">{risk_level}</h3>
                    <div style="font-size:20px; margin:15px 0;">
                        الاحتمالية: <b style="color:{color};">{avg_prob:.2%}</b>
                    </div>
                    <div style="color:#666; font-size:14px;">
                        التاريخ: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Export button
                export_data = pd.DataFrame([{
                    'Patient Name': patient_data['patient_name'],
                    'Age': patient_data['age'],
                    'Blood Pressure': patient_data['blood_pressure'],
                    'Cholesterol': patient_data['cholesterol'],
                    'Final Prediction': "Sick" if final_pred == 1 else "Healthy",
                    'Probability': f"{avg_prob:.2%}",
                    'Risk Level': risk_level,
                    'Analysis Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }])
                
                csv = export_data.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name=f"prediction_{patient_data['patient_name'].replace(' ', '_')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                # Model predictions
                st.subheader("Model Predictions")
                
                model_results = []
                for model_name, model_pred in prediction['all_predictions'].items():
                    model_results.append({
                        'Model': model_name,
                        'Prediction': "Sick" if model_pred['prediction'] == 1 else "Healthy",
                        'Probability': f"{model_pred['probability']:.2%}",
                        'Confidence': model_pred['confidence']
                    })
                
                if model_results:
                    model_df = pd.DataFrame(model_results)
                    st.dataframe(
                        model_df,
                        use_container_width=True,
                        hide_index=True
                    )
                    
                    # Probability gauge
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=avg_prob * 100,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Risk Probability"},
                        gauge={
                            'axis': {'range': [0, 100], 'tickwidth': 1},
                            'bar': {'color': color},
                            'steps': [
                                {'range': [0, 30], 'color': "#00b09b"},
                                {'range': [30, 70], 'color': "#ffb347"},
                                {'range': [70, 100], 'color': "#ff416c"}
                            ],
                            'threshold': {
                                'line': {'color': "black", 'width': 4},
                                'thickness': 0.75,
                                'value': avg_prob * 100
                            }
                        }
                    ))
                    
                    fig.update_layout(height=250)
                    st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            # Risk factors
            st.subheader("Risk Factors")
            
            risk_factors = prediction.get('risk_factors', [])
            
            if risk_factors:
                st.warning(f"⚠️ **{len(risk_factors)} Risk Factors Detected:**")
                
                for factor in risk_factors:
                    st.write(f"• {factor}")
                
                # Risk analysis
                st.markdown("---")
                st.subheader("Risk Analysis")
                
                # Create risk score
                risk_score = min(len(risk_factors) * 10, 100)
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Risk Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#ff416c" if risk_score > 70 else "#ffb347" if risk_score > 40 else "#00b09b"},
                        'steps': [
                            {'range': [0, 30], 'color': "#00b09b"},
                            {'range': [30, 70], 'color': "#ffb347"},
                            {'range': [70, 100], 'color': "#ff416c"}
                        ]
                    }
                ))
                
                fig.update_layout(height=250)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("✅ **No Significant Risk Factors Detected**")
        
        with tab3:
            # Recommendations
            st.subheader("Recommendations")
            
            if prediction['final_prediction'] == 1:
                st.error("**High Risk Recommendations:**")
                recommendations = [
                    "Consult a cardiologist immediately",
                    "Schedule an ECG examination",
                    "Complete blood work required",
                    "Monitor blood pressure daily",
                    "Avoid strenuous activities",
                    "Follow a heart-healthy diet",
                    "Take prescribed medications regularly",
                    "Schedule follow-up within a week"
                ]
            else:
                st.success("**Prevention Advice:**")
                recommendations = [
                    "Annual health checkup recommended",
                    "Regular blood pressure monitoring",
                    "Maintain balanced diet",
                    "Exercise 30 minutes daily",
                    "Maintain healthy weight",
                    "Avoid smoking and limit alcohol",
                    "Manage stress effectively",
                    "Get adequate sleep (7-8 hours)"
                ]
            
            for i, rec in enumerate(recommendations, 1):
                st.write(f"{i}. {rec}")
    
    def render_batch_prediction(self):
        """Display batch prediction page"""
        st.header("📁 Batch Prediction")
        
        st.info("""
        💡 **Information:**
        
        1. Supported formats: CSV, Excel (.xlsx, .xls)
        2. File Requirements: Must contain patient data columns
        3. File should contain at least: Age, Blood Pressure, Cholesterol
        4. Patient Name is optional but recommended
        """)
        
        # File upload
        uploaded_file = st.file_uploader(
            "📤 Upload File",
            type=['csv', 'xlsx', 'xls'],
            help="Upload CSV or Excel file with patient data"
        )
        
        if uploaded_file is not None:
            try:
                # Read file based on extension
                file_ext = uploaded_file.name.split('.')[-1].lower()
                
                if file_ext == 'csv':
                    df = pd.read_csv(uploaded_file)
                else:  # Excel files
                    df = pd.read_excel(uploaded_file)
                
                st.success(f"✅ Success - {len(df)} records loaded")
                
                # Data preview
                with st.expander("👁️ Data Preview"):
                    st.dataframe(df.head(), use_container_width=True)
                    
                    # Display file information
                    st.write(f"**Columns:** {', '.join(df.columns.tolist())}")
                    st.write(f"**Rows:** {len(df)}")
                    st.write(f"**File Type:** {file_ext.upper()}")
                
                # Check required columns
                required_columns = ['age', 'blood_pressure', 'cholesterol']
                missing_columns = [col for col in required_columns if col not in df.columns]
                
                if missing_columns:
                    st.error(f"❌ Missing columns: {', '.join(missing_columns)}")
                    st.info("⚠️ Please add the missing columns to your file")
                    return
                
                # Start batch analysis
                if st.button("🚀 Process Batch", type="primary"):
                    try:
                        # Clear any previous errors
                        st.session_state.batch_error = None
                        
                        # Process each patient
                        predictions_list = []
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for idx, row in df.iterrows():
                            # Convert row to dictionary
                            patient_data = row.to_dict()
                            
                            # Ensure patient name exists
                            if 'patient_name' not in patient_data:
                                patient_data['patient_name'] = f"Patient_{idx + 1}"
                            
                            # Get prediction
                            prediction = self.predictor.predict_patient(patient_data, save_to_history=True)
                            
                            # Add patient info
                            prediction['patient_info'] = {
                                'patient_number': idx + 1,
                                'patient_name': patient_data.get('patient_name', f'Patient_{idx + 1}'),
                                'age': patient_data.get('age', 'N/A'),
                                'blood_pressure': patient_data.get('blood_pressure', 'N/A'),
                                'cholesterol': patient_data.get('cholesterol', 'N/A')
                            }
                            
                            predictions_list.append(prediction)
                            
                            # Update progress bar
                            progress_bar.progress((idx + 1) / len(df))
                            status_text.text(f"Processing {idx + 1} / {len(df)}")
                        
                        # Store in session state
                        st.session_state.batch_predictions = predictions_list
                        
                        # Clear progress
                        progress_bar.empty()
                        status_text.empty()
                        
                        # Update system statistics
                        st.session_state.data_loaded = False
                        st.session_state.system_stats = {}
                        
                        # Display results
                        self.display_batch_results(predictions_list)
                        
                    except Exception as e:
                        st.error(f"Error processing batch: {str(e)}")
                        st.info("Please check your file format and try again.")
            
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
                st.info("Please ensure the file is in correct format (CSV or Excel).")
    
    def display_batch_results(self, predictions_list):
        """Display batch prediction results"""
        st.subheader("📊 Batch Results")
        
        # Prepare results data
        results_data = []
        
        for pred in predictions_list:
            patient_info = pred.get('patient_info', {})
            results_data.append({
                'ID': patient_info.get('patient_number', ''),
                'Patient Name': patient_info.get('patient_name', ''),
                'Age': patient_info.get('age', ''),
                'Blood Pressure': patient_info.get('blood_pressure', ''),
                'Cholesterol': patient_info.get('cholesterol', ''),
                'Prediction': "Sick" if pred['final_prediction'] == 1 else "Healthy",
                'Probability': f"{pred['avg_probability']:.2%}",
                'Risk Level': pred.get('risk_level', 'Unknown'),
                'Risk Factors': len(pred.get('risk_factors', [])),
            })
        
        results_df = pd.DataFrame(results_data)
        
        # Display results table
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        
        # Statistics
        st.subheader("📈 Batch Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_patients = len(predictions_list)
            st.metric("Total Patients", total_patients)
        
        with col2:
            sick_patients = sum(1 for p in predictions_list if p['final_prediction'] == 1)
            sick_percentage = (sick_patients / total_patients * 100) if total_patients > 0 else 0
            st.metric("Sick Patients", sick_patients, f"{sick_percentage:.1f}%")
        
        with col3:
            avg_prob = np.mean([p['avg_probability'] for p in predictions_list])
            st.metric("Average Probability", f"{avg_prob:.2%}")
        
        with col4:
            high_risk = sum(1 for p in predictions_list if p['avg_probability'] > 0.7)
            st.metric("High Risk Patients", high_risk)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Prediction distribution
            if 'Prediction' in results_df.columns:
                pred_dist = results_df['Prediction'].value_counts()
                if not pred_dist.empty:
                    fig = px.pie(
                        values=pred_dist.values,
                        names=pred_dist.index,
                        title="Prediction Distribution",
                        color=pred_dist.index,
                        color_discrete_map={
                            'Sick': '#ff416c',
                            'Healthy': '#00b09b'
                        }
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Risk level distribution
            if 'Risk Level' in results_df.columns:
                risk_dist = results_df['Risk Level'].value_counts()
                if not risk_dist.empty:
                    fig = px.bar(
                        x=risk_dist.index,
                        y=risk_dist.values,
                        title="Risk Level Distribution",
                        labels={'x': 'Risk Level', 'y': 'Count'},
                        color=risk_dist.index,
                        color_discrete_map={
                            'High Risk': '#ff416c',
                            'Medium Risk': '#ffb347',
                            'Low Risk': '#00b09b'
                        }
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        # Export options
        st.markdown("---")
        st.subheader("📤 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Export to Excel
            if st.button("📊 Export to Excel", use_container_width=True):
                try:
                    filename = f"data/batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                    
                    # Use predictor export method
                    success = self.predictor.export_predictions_to_excel(predictions_list, filename)
                    
                    if success:
                        # Read file and display for download
                        with open(filename, 'rb') as f:
                            excel_data = f.read()
                        
                        st.download_button(
                            label="📥 Download Excel File",
                            data=excel_data,
                            file_name=filename,
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True
                        )
                except Exception as e:
                    st.error(f"Error exporting to Excel: {str(e)}")
        
        with col2:
            # Export to CSV
            if not results_df.empty:
                csv = results_df.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📄 Export to CSV",
                    data=csv,
                    file_name=f"data/batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
    
    def render_reports(self):
        """Display reports page with delete functionality"""
        st.header("📋 Reports & Analytics")
        
        # Get patient history
        patient_history = self.predictor.patient_history
        
        if not patient_history:
            st.info("📭 No prediction history available. Perform some analyses first.")
            return
        
        # Report type selection
        report_type = st.selectbox(
            "Report Type",
            options=[
                "Daily Report",
                "Weekly Report",
                "Monthly Report",
                "Custom Date Range"
            ],
            index=0
        )
        
        # Date range selection based on report type
        today = datetime.now().date()
        
        if report_type == "Daily Report":
            start_date = today
            end_date = today
            date_label = "Today"
        elif report_type == "Weekly Report":
            start_date = today - timedelta(days=7)
            end_date = today
            date_label = "Last 7 Days"
        elif report_type == "Monthly Report":
            start_date = today - timedelta(days=30)
            end_date = today
            date_label = "Last 30 Days"
        else:  # Custom Date Range
            col1, col2 = st.columns(2)
            with col1:
                start_date = st.date_input("Start Date", today - timedelta(days=7))
            with col2:
                end_date = st.date_input("End Date", today)
            date_label = f"{start_date} to {end_date}"
        
        # Filter records by date
        filtered_records = []
        for record in patient_history:
            try:
                ts = record.get('timestamp', '')
                if ts:
                    # Handle different timestamp formats
                    if 'Z' in ts:
                        ts = ts.replace('Z', '+00:00')
                    record_date = datetime.fromisoformat(ts).date()
                    if start_date <= record_date <= end_date:
                        filtered_records.append(record)
            except:
                pass
        
        if not filtered_records:
            st.warning(f"⚠️ No records found for {date_label}")
            return
        
        # Report statistics
        st.subheader(f"📊 Report Statistics - {date_label}")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_patients = len(filtered_records)
            st.metric("Total Patients", total_patients)
        
        with col2:
            sick_patients = sum(1 for r in filtered_records if r.get('prediction', {}).get('final_prediction') == 1)
            sick_percentage = (sick_patients / total_patients * 100) if total_patients > 0 else 0
            st.metric("Sick Patients", sick_patients, f"{sick_percentage:.1f}%")
        
        with col3:
            avg_prob = np.mean([r.get('prediction', {}).get('avg_probability', 0) for r in filtered_records])
            st.metric("Average Probability", f"{avg_prob:.2%}")
        
        with col4:
            high_risk = sum(1 for r in filtered_records if r.get('prediction', {}).get('avg_probability', 0) > 0.7)
            st.metric("High Risk Patients", high_risk)
        
        # Selection for deletion
        st.markdown("---")
        st.subheader("🗑️ Manage Records")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Select all checkbox
            select_all = st.checkbox("Select All Records", key="select_all_records")
        
        with col2:
            if st.button("🗑️ Delete Selected", type="secondary", use_container_width=True):
                if select_all:
                    record_ids = list(range(len(filtered_records)))
                else:
                    record_ids = list(st.session_state.selected_records)
                
                if record_ids:
                    confirm = st.warning(f"Are you sure you want to delete {len(record_ids)} records?")
                    if confirm:
                        success, deleted = self.predictor.delete_multiple_predictions(record_ids)
                        if success:
                            st.success(f"✅ Deleted {len(deleted)} records successfully!")
                            st.session_state.selected_records = set()
                            st.rerun()
                else:
                    st.warning("Please select records to delete.")
        
        # Detailed report table with checkboxes
        st.markdown("---")
        st.subheader("📋 Detailed Report")
        
        report_data = []
        for idx, record in enumerate(filtered_records):
            patient_data = record.get('patient_data', {})
            prediction = record.get('prediction', {})
            
            # Format timestamp
            timestamp = record.get('timestamp', '')
            if timestamp:
                try:
                    if 'Z' in timestamp:
                        timestamp = timestamp.replace('Z', '+00:00')
                    formatted_date = datetime.fromisoformat(timestamp).strftime('%Y-%m-%d %H:%M')
                except:
                    formatted_date = timestamp[:19].replace('T', ' ')
            else:
                formatted_date = 'N/A'
            
            report_data.append({
                'Select': idx in st.session_state.selected_records,
                'ID': record.get('id', ''),
                'Patient Name': patient_data.get('patient_name', ''),
                'Age': patient_data.get('age', 'N/A'),
                'Blood Pressure': patient_data.get('blood_pressure', 'N/A'),
                'Date': formatted_date,
                'Prediction': "Sick" if prediction.get('final_prediction') == 1 else "Healthy",
                'Probability': f"{prediction.get('avg_probability', 0):.2%}",
                'Risk Level': prediction.get('risk_level', ''),
                'Risk Factors': len(prediction.get('risk_factors', []))
            })
        
        if report_data:
            # Create DataFrame
            report_df = pd.DataFrame(report_data)
            
            # Display editable table
            edited_df = st.data_editor(
                report_df,
                use_container_width=True,
                column_config={
                    "Select": st.column_config.CheckboxColumn(
                        "Select",
                        help="Select records to delete",
                        default=False,
                    )
                },
                hide_index=True
            )
            
            # Update selection
            if select_all:
                st.session_state.selected_records = set(range(len(filtered_records)))
            else:
                selected_indices = edited_df[edited_df['Select']].index.tolist()
                st.session_state.selected_records = set(selected_indices)
        
        # Charts
        st.markdown("---")
        st.subheader("📈 Analytics Charts")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Daily trend
            if len(filtered_records) > 1:
                dates = []
                for r in filtered_records:
                    ts = r.get('timestamp', '')
                    if ts:
                        try:
                            if 'Z' in ts:
                                ts = ts.replace('Z', '+00:00')
                            dates.append(datetime.fromisoformat(ts).date())
                        except:
                            pass
                
                if dates:
                    date_counts = pd.Series(dates).value_counts().sort_index()
                    
                    fig = px.line(
                        x=date_counts.index.astype(str),
                        y=date_counts.values,
                        title=f"Daily Trend - {date_label}",
                        labels={'x': 'Date', 'y': 'Count'},
                        markers=True,
                        line_shape='spline'
                    )
                    
                    fig.update_layout(
                        plot_bgcolor='rgba(240, 240, 240, 0.5)',
                        paper_bgcolor='rgba(255, 255, 255, 0.9)'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Risk level distribution
            risk_levels = [r.get('prediction', {}).get('risk_level', '') for r in filtered_records]
            if risk_levels:
                risk_counts = pd.Series(risk_levels).value_counts()
                
                if not risk_counts.empty:
                    fig = px.pie(
                        values=risk_counts.values,
                        names=risk_counts.index,
                        title="Risk Level Distribution",
                        color_discrete_sequence=['#ff416c', '#ffb347', '#00b09b']
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
        
        # Export options
        st.markdown("---")
        st.subheader("📤 Export Report")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Export to Excel
            if st.button("📊 Export to Excel", use_container_width=True):
                # Remove selection column for export
                export_df = report_df.drop('Select', axis=1) if 'Select' in report_df.columns else report_df
                
                filename = f"data/report_{report_type.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                
                # Create Excel file
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    # Main report
                    export_df.to_excel(writer, sheet_name='Report', index=False)
                    
                    # Summary sheet
                    summary_data = {
                        'Metric': [
                            'Report Period',
                            'Total Patients',
                            'Sick Patients',
                            'Healthy Patients',
                            'Average Probability',
                            'High Risk Patients'
                        ],
                        'Value': [
                            date_label,
                            total_patients,
                            sick_patients,
                            total_patients - sick_patients,
                            f"{avg_prob:.2%}",
                            high_risk
                        ]
                    }
                    summary_df = pd.DataFrame(summary_data)
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
                    writer._save()
                
                st.download_button(
                    label="📥 Download Report",
                    data=output.getvalue(),
                    file_name=filename,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
        
        with col2:
            # Export to CSV
            if not report_df.empty:
                export_df = report_df.drop('Select', axis=1) if 'Select' in report_df.columns else report_df
                csv = export_df.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📄 Export to CSV",
                    data=csv,
                    file_name=f"data/report_{report_type.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
    
    def render_patient_records(self):
        """Display patient records page with improved organization"""
        st.header("📁 Patient Records")
        
        # Toggle for showing training data
        col1, col2 = st.columns([3, 1])
        
        with col1:
            search_query = st.text_input(
                "🔍 Search by name or ID",
                placeholder="Enter patient name or ID..."
            )
        
        with col2:
            st.session_state.show_training_data = st.checkbox(
                "Show Training Data",
                value=False,
                help="Show system training/testing patients"
            )
        
        # Filter options
        col1, col2, col3 = st.columns(3)
        
        with col1:
            filter_status = st.selectbox(
                "Filter by Status",
                options=["All", "Sick", "Healthy"],
                index=0
            )
        
        with col2:
            filter_risk = st.selectbox(
                "Filter by Risk",
                options=["All", "High Risk", "Medium Risk", "Low Risk"],
                index=0
            )
        
        with col3:
            show_limit = st.slider(
                "Show Records",
                min_value=10,
                max_value=200,
                value=50,
                step=10
            )
        
        # Get patient history (predictions)
        patient_history = self.predictor.patient_history
        
        # Filter prediction records
        prediction_records = []
        if patient_history:
            for record in patient_history:
                patient_data = record.get('patient_data', {})
                prediction = record.get('prediction', {})
                
                # Apply filters
                if search_query:
                    search_lower = search_query.lower()
                    patient_name = patient_data.get('patient_name', '').lower()
                    patient_id = str(record.get('id', ''))
                    if search_lower not in patient_name and search_lower not in patient_id:
                        continue
                
                if filter_status != "All":
                    pred_status = "Sick" if prediction.get('final_prediction') == 1 else "Healthy"
                    if pred_status != filter_status:
                        continue
                
                if filter_risk != "All":
                    risk_level = prediction.get('risk_level', '')
                    if risk_level != filter_risk:
                        continue
                
                prediction_records.append(record)
        
        # Display prediction records
        st.subheader(f"👥 Prediction Records ({len(prediction_records)})")
        
        if prediction_records:
            # Create cards for each patient
            display_records = prediction_records[-show_limit:]  # Show limited records
            
            for record in reversed(display_records):
                patient_data = record.get('patient_data', {})
                prediction = record.get('prediction', {})
                
                # Determine card color based on risk
                risk_prob = prediction.get('avg_probability', 0)
                if risk_prob > 0.7:
                    card_color = "#ff416c"
                    risk_class = "risk-high"
                elif risk_prob > 0.4:
                    card_color = "#ffb347"
                    risk_class = "risk-medium"
                else:
                    card_color = "#00b09b"
                    risk_class = "risk-low"
                
                # Format timestamp
                timestamp = record.get('timestamp', '')
                if timestamp:
                    try:
                        if 'Z' in timestamp:
                            timestamp = timestamp.replace('Z', '+00:00')
                        formatted_date = datetime.fromisoformat(timestamp).strftime('%Y-%m-%d %H:%M')
                    except:
                        formatted_date = timestamp[:19].replace('T', ' ')
                else:
                    formatted_date = 'N/A'
                
                col1, col2, col3 = st.columns([4, 2, 1])
                
                with col1:
                    st.markdown(f"""
                    <div class="patient-card">
                        <div style="display: flex; justify-content: space-between; align-items: start;">
                            <div>
                                <h4 style="margin: 0;">{patient_data.get('patient_name', 'Unknown')}</h4>
                                <p style="margin: 0; font-size: 12px; color: #666;">ID: {record.get('id', 'N/A')} | 📅 {formatted_date}</p>
                            </div>
                            <span class="{risk_class}">{prediction.get('risk_level', '')}</span>
                        </div>
                        <div style="margin-top: 10px;">
                            <p style="margin: 5px 0;"><strong>Prediction:</strong> <span class="{'status-sick' if prediction.get('final_prediction') == 1 else 'status-healthy'}">{"Sick" if prediction.get('final_prediction') == 1 else "Healthy"}</span></p>
                            <p style="margin: 5px 0;"><strong>Probability:</strong> {prediction.get('avg_probability', 0):.1%}</p>
                            <p style="margin: 5px 0;"><strong>Risk Factors:</strong> {len(prediction.get('risk_factors', []))}</p>
                        </div>
                        <div style="font-size: 12px; color: #666; margin-top: 10px;">
                            Age: {patient_data.get('age', 'N/A')} | BP: {patient_data.get('blood_pressure', 'N/A')} | Chol: {patient_data.get('cholesterol', 'N/A')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    # Export button
                    if st.button("📤 Export", key=f"export_pred_{record.get('id')}", use_container_width=True):
                        self.export_prediction_record(record)
                
                with col3:
                    # Delete button
                    if st.button("🗑️", key=f"delete_pred_{record.get('id')}", use_container_width=True):
                        if st.warning(f"Delete prediction for {patient_data.get('patient_name', 'Unknown')}?"):
                            success, deleted = self.predictor.delete_prediction_record(prediction_records.index(record))
                            if success:
                                st.success("Record deleted successfully!")
                                st.rerun()
                
                st.markdown("---")
        else:
            st.info("📭 No prediction records found matching the filters.")
        
        # Show system patients if enabled
        if st.session_state.show_training_data:
            st.markdown("---")
            st.subheader("📊 System Patients (Training/Testing Data)")
            
            # Get system patients
            recent_patients = self.predictor.get_recent_patients(show_limit)
            
            if recent_patients is not None and not recent_patients.empty:
                # Apply filters to system patients
                filtered_system = recent_patients.copy()
                
                if search_query:
                    search_lower = search_query.lower()
                    filtered_system = filtered_system[
                        filtered_system['patient_name'].str.lower().str.contains(search_lower) |
                        filtered_system['patient_id'].astype(str).str.contains(search_query)
                    ]
                
                if filter_status != "All":
                    status_map = {"Sick": "Sick", "Healthy": "Healthy"}
                    if filter_status in status_map:
                        filtered_system = filtered_system[filtered_system['status'] == status_map[filter_status]]
                
                if filter_risk != "All":
                    filtered_system = filtered_system[filtered_system['risk_assessment'] == filter_risk]
                
                for idx, row in filtered_system.iterrows():
                    # Determine card color based on status
                    if row['status'] == 'Sick':
                        card_color = "#ff416c"
                        status_class = "status-sick"
                    else:
                        card_color = "#00b09b"
                        status_class = "status-healthy"
                    
                    # Determine record type badge
                    record_type = row['record_type'] if 'record_type' in row else 'Unknown'
                    if record_type == 'Training':
                        badge_class = "badge-training"
                        badge_text = "Training"
                    elif record_type == 'Testing':
                        badge_class = "badge-testing"
                        badge_text = "Testing"
                    else:
                        badge_class = "badge-validation"
                        badge_text = "Validation"
                    
                    col1, col2 = st.columns([4, 1])
                    
                    with col1:
                        st.markdown(f"""
                        <div class="patient-card">
                            <div style="display: flex; justify-content: space-between; align-items: start;">
                                <div>
                                    <h4 style="margin: 0;">{row['patient_name']}</h4>
                                    <p style="margin: 0; font-size: 12px; color: #666;">System ID: {row['patient_id']}</p>
                                </div>
                                <span class="badge {badge_class}">{badge_text}</span>
                            </div>
                            <div style="margin-top: 10px;">
                                <p style="margin: 5px 0;"><strong>Status:</strong> <span class="{status_class}">{row['status']}</span></p>
                                <p style="margin: 5px 0;"><strong>Risk Assessment:</strong> {row['risk_assessment']}</p>
                                <p style="margin: 5px 0;"><strong>Age:</strong> {row['age']} | <strong>BP:</strong> {row['blood_pressure']}</p>
                            </div>
                            <div style="font-size: 12px; color: #666; margin-top: 10px;">
                                Chol: {row['cholesterol']} | HR: {row['heart_rate']} | BS: {row['blood_sugar']}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        # Export button
                        if st.button("📤 Export", key=f"export_sys_{row['patient_id']}", use_container_width=True):
                            self.export_single_patient(row)
                        
                        # Delete button
                        if st.button("🗑️", key=f"delete_sys_{row['patient_id']}", use_container_width=True):
                            if st.warning(f"Delete system patient {row['patient_name']}?"):
                                if self.predictor.delete_system_patient(row['patient_id']):
                                    st.success("System patient deleted successfully!")
                                    st.rerun()
                    
                    st.markdown("---")
            else:
                st.info("No system patient data available.")
        
        # Export all option
        if prediction_records:
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                # Export prediction records
                export_data = []
                for record in prediction_records:
                    patient_data = record.get('patient_data', {})
                    prediction = record.get('prediction', {})
                    
                    export_data.append({
                        'Record ID': record.get('id', ''),
                        'Patient Name': patient_data.get('patient_name', ''),
                        'Age': patient_data.get('age', 'N/A'),
                        'Blood Pressure': patient_data.get('blood_pressure', 'N/A'),
                        'Cholesterol': patient_data.get('cholesterol', 'N/A'),
                        'Prediction': "Sick" if prediction.get('final_prediction') == 1 else "Healthy",
                        'Probability': f"{prediction.get('avg_probability', 0):.2%}",
                        'Risk Level': prediction.get('risk_level', ''),
                        'Risk Factors': len(prediction.get('risk_factors', [])),
                        'Date': record.get('timestamp', '')[:19].replace('T', ' ')
                    })
                
                export_df = pd.DataFrame(export_data)
                csv = export_df.to_csv(index=False, encoding='utf-8-sig')
                
                st.download_button(
                    label="📥 Export All Predictions",
                    data=csv,
                    file_name=f"prediction_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                # Delete all option (with confirmation)
                if st.button("🗑️ Delete All Prediction Records", type="secondary", use_container_width=True):
                    st.warning("This will delete ALL prediction records. This action cannot be undone!")
                    confirm = st.text_input("Type 'DELETE' to confirm:")
                    if confirm == "DELETE":
                        self.predictor.patient_history = []
                        self.predictor.save_patient_history()
                        st.success("All prediction records deleted successfully!")
                        st.rerun()
    
    def export_prediction_record(self, record):
        """Export single prediction record"""
        try:
            patient_data = record.get('patient_data', {})
            prediction = record.get('prediction', {})
            
            # Create DataFrame
            export_data = pd.DataFrame([{
                'Record ID': record.get('id', ''),
                'Patient Name': patient_data.get('patient_name', ''),
                'Age': patient_data.get('age', 'N/A'),
                'Blood Pressure': patient_data.get('blood_pressure', 'N/A'),
                'Cholesterol': patient_data.get('cholesterol', 'N/A'),
                'Heart Rate': patient_data.get('heart_rate', 'N/A'),
                'Blood Sugar': patient_data.get('blood_sugar', 'N/A'),
                'Chest Pain': patient_data.get('chest_pain', 'N/A'),
                'Exercise Angina': patient_data.get('exercise_angina', 'N/A'),
                'ST Depression': patient_data.get('st_depression', 'N/A'),
                'Vessels Colored': patient_data.get('vessels_colored', 'N/A'),
                'Thalassemia': patient_data.get('thalassemia', 'N/A'),
                'Prediction': "Sick" if prediction.get('final_prediction') == 1 else "Healthy",
                'Probability': f"{prediction.get('avg_probability', 0):.2%}",
                'Risk Level': prediction.get('risk_level', ''),
                'Risk Factors': ', '.join(prediction.get('risk_factors', [])),
                'Analysis Date': record.get('timestamp', '')[:19].replace('T', ' ')
            }])
            
            # Create Excel file
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                export_data.to_excel(writer, index=False, sheet_name='Prediction Record')
                writer._save()
            
            # Provide download button
            st.download_button(
                label="📥 Download Prediction Record",
                data=output.getvalue(),
                file_name=f"prediction_{patient_data.get('patient_name', 'unknown').replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            
        except Exception as e:
            st.error(f"Error exporting prediction record: {str(e)}")
    
    def run(self):
        """Run the application"""
        # Create header
        self.create_header()
        
        # Create sidebar
        self.create_sidebar()
        
        # Navigation menu
        menu_options = [
            "📊 Dashboard",
            "🩺 Manual Input",
            "📁 Batch Prediction",
            "📋 Reports",
            "👥 Patient Records"
        ]
        
        selected = option_menu(
            menu_title=None,
            options=menu_options,
            icons=['speedometer2', 'input-cursor-text', 'file-earmark-arrow-up', 'clipboard-data', 'person-lines-fill'],
            menu_icon="cast",
            default_index=0,
            orientation="horizontal",
            styles={
                "container": {"padding": "0!important", "background-color": "#ffffff"},
                "icon": {"color": "#667eea", "font-size": "18px"},
                "nav-link": {
                    "font-size": "16px", 
                    "text-align": "center", 
                    "margin": "0px",
                    "--hover-color": "#667eea"
                },
                "nav-link-selected": {"background-color": "#667eea"},
            }
        )
        
        # Display selected page
        if selected == "📊 Dashboard":
            self.render_dashboard()
        elif selected == "🩺 Manual Input":
            self.render_manual_input()
        elif selected == "📁 Batch Prediction":
            self.render_batch_prediction()
        elif selected == "📋 Reports":
            self.render_reports()
        elif selected == "👥 Patient Records":
            self.render_patient_records()
        
        # Footer with medical disclaimer only
        st.markdown("---")
        st.markdown("""
        ### ⚕️ Medical Disclaimer
        
        **This system is a decision support tool and not a substitute for professional medical diagnosis. 
        Always consult with a healthcare professional.**
        """)

# Run the application
if __name__ == "__main__":
    try:
        ui = HeartDiseaseUI()
        ui.run()
    except Exception as e:
        st.error(f"Application Error: {str(e)}")
        st.info("Please ensure all dependencies are installed.")