"""
Heart Disease Prediction AI System
Comprehensive AI system for heart disease prediction using machine learning
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
import json
from datetime import datetime
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
import time

# XGBoost import with fallback
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    XGBClassifier = None

# Ignore warnings
warnings.filterwarnings('ignore')

class HeartDiseasePredictor:
    def __init__(self, data_path='data/patients.csv', history_path='data/patient_history.json'):
        """
        Initialize Heart Disease Prediction System
        
        Parameters:
        -----------
        data_path : str
            Path to patient data file
        history_path : str
            Path to patient history file
        """
        self.data_path = data_path
        self.history_path = history_path
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.scaler = StandardScaler()
        self.ml_models = {}
        self.results = {}
        self.training_metrics = {}
        self.testing_metrics = {}
        self.patient_history = self.load_patient_history()
        self.external_cardio_url = "https://raw.githubusercontent.com/SergeyFrolov1/cardio-vascular-disease-dataset/master/cardio_train.csv"
        self.min_rows_required = 4000
        self.feature_columns = []
        
    def load_patient_history(self):
        """Load patient history from JSON file"""
        if os.path.exists(self.history_path):
            try:
                with open(self.history_path, 'r', encoding='utf-8') as f:
                    history_data = json.load(f)
                    # Ensure it's a list
                    if isinstance(history_data, list):
                        return history_data
                    else:
                        return []
            except Exception as e:
                print(f"⚠️ Error loading patient history: {e}")
                return []
        return []
    
    def save_patient_history(self):
        """Save patient history to JSON file"""
        try:
            os.makedirs('data', exist_ok=True)
            with open(self.history_path, 'w', encoding='utf-8') as f:
                json.dump(self.patient_history, f, ensure_ascii=False, indent=2)
            print(f"✅ Patient history saved ({len(self.patient_history)} records)")
        except Exception as e:
            print(f"❌ Error saving patient history: {e}")
    
    def add_patient_to_history(self, patient_data, prediction_result):
        """Add new patient to history"""
        try:
            patient_record = {
                'id': len(self.patient_history) + 1,
                'timestamp': datetime.now().isoformat(),
                'patient_data': patient_data,
                'prediction': {
                    'final_prediction': int(prediction_result['final_prediction']),
                    'avg_probability': float(prediction_result['avg_probability']),
                    'risk_level': self._get_risk_level(float(prediction_result['avg_probability'])),
                    'risk_factors': prediction_result.get('risk_factors', []),
                    'all_predictions': prediction_result.get('all_predictions', {})
                },
                'medical_record': {
                    'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }
            }
            self.patient_history.append(patient_record)
            self.save_patient_history()
            return patient_record
        except Exception as e:
            print(f"❌ Error adding patient to history: {e}")
            return None
    
    def _get_risk_level(self, probability):
        """Get risk level based on probability with professional medical standards"""
        if probability >= 0.8:
            return "🔴 VERY HIGH RISK (>=80%)"
        elif probability >= 0.7:
            return "🔴 HIGH RISK (70-80%)"
        elif probability >= 0.6:
            return "🟠 MODERATE-HIGH RISK (60-70%)"
        elif probability >= 0.5:
            return "🟠 MODERATE RISK (50-60%)"
        elif probability >= 0.4:
            return "🟡 MILD RISK (40-50%)"
        elif probability >= 0.3:
            return "🟢 LOW RISK (30-40%)"
        else:
            return "🟢 VERY LOW RISK (<30%)"
    
    def download_cardio_dataset(self, min_rows=4000):
        """Download and prepare the public cardiovascular dataset (≈70K rows)"""
        source_url = self.external_cardio_url
        print(f"🌐 Downloading cardiovascular dataset from {source_url}")
        df = pd.read_csv(source_url, sep=';')
        print(f"   Retrieved {len(df)} raw rows")
        
        # Standardize column names
        rename_map = {
            'age': 'age_days',
            'gender': 'sex',
            'ap_hi': 'systolic_bp',
            'ap_lo': 'diastolic_bp',
            'cholesterol': 'cholesterol_level',
            'gluc': 'glucose_level',
            'cardio': 'target'
        }
        df = df.rename(columns=rename_map)
        
        # Convert age from days to years
        df['age'] = (df['age_days'] / 365.25).round().astype(int)
        
        # Height/weight and BMI
        df['height_cm'] = df['height']
        df['weight_kg'] = df['weight']
        df['bmi'] = (df['weight_kg'] / (df['height_cm'] / 100) ** 2).round(1)
        
        # Blood pressure and pulse pressure
        df['blood_pressure'] = df['systolic_bp']
        df['pulse_pressure'] = df['systolic_bp'] - df['diastolic_bp']
        
        # Map glucose category to an approximate mg/dL value for compatibility
        glucose_map = {1: 95, 2: 130, 3: 170}
        df['blood_sugar'] = df['glucose_level'].map(glucose_map)
        
        # Cholesterol category to pseudo mg/dL
        chol_map = {1: 200, 2: 260, 3: 310}
        df['cholesterol'] = df['cholesterol_level'].map(chol_map)
        
        # Add approximate heart rate (not available in source, bounded realistic range)
        rng = np.random.default_rng(42)
        df['heart_rate'] = rng.normal(76, 11, size=len(df)).clip(50, 120).astype(int)
        
        # Patient identifiers
        df['patient_id'] = range(1, len(df) + 1)
        df['patient_name'] = [f"CardioPatient_{i}" for i in range(1, len(df) + 1)]
        df['record_type'] = 'training'
        
        # Keep only useful columns
        selected_cols = [
            'patient_id', 'patient_name', 'age', 'sex', 'height_cm', 'weight_kg',
            'bmi', 'systolic_bp', 'diastolic_bp', 'blood_pressure', 'pulse_pressure',
            'cholesterol', 'cholesterol_level', 'blood_sugar', 'glucose_level',
            'heart_rate', 'smoke', 'alcohol', 'active', 'target', 'record_type'
        ]
        df = df[selected_cols]
        
        # Ensure no missing values in selected columns
        df = df.dropna()
        
        # Sample to requested size while keeping distribution
        if len(df) >= min_rows:
            df = df.sample(n=min_rows, random_state=42).reset_index(drop=True)
        else:
            print(f"⚠️ Dataset has {len(df)} rows (<{min_rows}), using full dataset")
            df = df.reset_index(drop=True)
        
        # Reassign IDs after sampling
        df['patient_id'] = range(1, len(df) + 1)
        df['patient_name'] = [f"CardioPatient_{i}" for i in range(1, len(df) + 1)]
        
        return df

    def create_sample_data(self, n_samples=1000):
        """
        Create realistic sample data with more patients
        
        Parameters:
        -----------
        n_samples : int
            Number of samples to generate
            
        Returns:
        --------
        pandas.DataFrame
            Patient data
        """
        np.random.seed(42)
        
        # Patient characteristics with realistic distributions
        ages = np.random.normal(55, 12, n_samples).astype(int)
        ages = np.clip(ages, 20, 90)
        sex = np.random.choice([0, 1], n_samples, p=[0.5, 0.5])
        
        # Height, weight and derived vitals
        height_cm = np.random.normal(168, 10, n_samples).astype(int)
        weight_kg = np.random.normal(75, 15, n_samples).astype(int)
        bmi = (weight_kg / (height_cm / 100) ** 2).round(1)
        
        systolic_bp = np.random.normal(130, 20, n_samples).astype(int)
        systolic_bp = np.clip(systolic_bp, 90, 200)
        diastolic_bp = (systolic_bp - np.random.normal(40, 8, n_samples)).astype(int)
        diastolic_bp = np.clip(diastolic_bp, 50, 120)
        pulse_pressure = systolic_bp - diastolic_bp
        blood_pressure = systolic_bp
        
        cholesterol = np.random.normal(240, 50, n_samples).astype(int)
        cholesterol = np.clip(cholesterol, 150, 400)
        cholesterol_level = pd.qcut(cholesterol, 3, labels=[1, 2, 3]).astype(int)
        
        glucose_level = np.random.choice([1, 2, 3], n_samples, p=[0.7, 0.2, 0.1])
        blood_sugar = np.where(glucose_level == 1, 95, np.where(glucose_level == 2, 130, 170))
        
        heart_rate = np.random.normal(75, 12, n_samples).astype(int)
        heart_rate = np.clip(heart_rate, 50, 120)
        
        # Lifestyle indicators
        smoke = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
        alcohol = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
        active = np.random.choice([0, 1], n_samples, p=[0.65, 0.35])
        
        # Additional clinical features
        chest_pain = np.random.choice([0, 1, 2, 3], n_samples, p=[0.2, 0.3, 0.3, 0.2])
        exercise_angina = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        st_depression = np.round(np.random.exponential(0.5, n_samples), 1)
        st_depression = np.clip(st_depression, 0, 4)
        vessels_colored = np.random.choice([0, 1, 2, 3], n_samples, p=[0.5, 0.3, 0.15, 0.05])
        thalassemia = np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.3, 0.1])
        
        # Calculate risk score based on medical knowledge
        risk_score = (
            (ages - 30) * 0.002 +  # Age factor
            (blood_pressure - 120) * 0.003 +  # Blood pressure factor
            (cholesterol - 200) * 0.002 +  # Cholesterol factor
            np.abs(heart_rate - 72) * 0.001 +  # Heart rate factor
            (blood_sugar - 100) * 0.002 +  # Blood sugar factor
            chest_pain * 0.1 +  # Chest pain factor
            exercise_angina * 0.15 +  # Exercise angina factor
            st_depression * 0.08 +  # ST depression factor
            vessels_colored * 0.12 +  # Vessels colored factor
            thalassemia * 0.1  # Thalassemia factor
        )
        
        # Add some randomness
        risk_score += np.random.normal(0, 0.15, n_samples)
        
        # Convert to binary classification with threshold
        target = (risk_score > 0.5).astype(int)
        
        # Adjust for reasonable distribution (~30-40% positive)
        pos_ratio = target.sum() / len(target)
        if pos_ratio < 0.3:
            threshold = np.percentile(risk_score, 70)
            target = (risk_score > threshold).astype(int)
        elif pos_ratio > 0.5:
            threshold = np.percentile(risk_score, 60)
            target = (risk_score > threshold).astype(int)
        
        # Create DataFrame
        data = pd.DataFrame({
            'patient_id': range(1, n_samples + 1),
            'patient_name': [f'Patient_{i}' for i in range(1, n_samples + 1)],
            'age': ages,
            'sex': sex,
            'height_cm': height_cm,
            'weight_kg': weight_kg,
            'bmi': bmi,
            'systolic_bp': systolic_bp,
            'diastolic_bp': diastolic_bp,
            'pulse_pressure': pulse_pressure,
            'blood_pressure': blood_pressure,
            'cholesterol': cholesterol,
            'cholesterol_level': cholesterol_level,
            'heart_rate': heart_rate,
            'blood_sugar': blood_sugar,
            'glucose_level': glucose_level,
            'smoke': smoke,
            'alcohol': alcohol,
            'active': active,
            'chest_pain': chest_pain,
            'exercise_angina': exercise_angina,
            'st_depression': st_depression,
            'vessels_colored': vessels_colored,
            'thalassemia': thalassemia,
            'target': target,
            'record_type': 'training'  # Mark as training data
        })
        
        # Create data directory if not exists
        os.makedirs('data', exist_ok=True)
        
        return data
    
    def load_and_preprocess_data(self, update_from_history=True):
        """
        Load and preprocess data
        
        Parameters:
        -----------
        update_from_history : bool
            Update data from historical records
            
        Returns:
        --------
        tuple
            Training and testing data
        """
        min_rows = self.min_rows_required
        data_loaded = False

        # Try loading existing data first
        if os.path.exists(self.data_path):
            try:
                self.data = pd.read_csv(self.data_path)
                data_loaded = True
                print(f"[+] Loaded {len(self.data)} records from {self.data_path}")
            except Exception as e:
                print(f"[-] Error loading data: {e}")
                self.data = None
        else:
            print("[*] No local data found, will attempt external download...")

        # Decide whether we need to refresh with external data
        needs_refresh = (
            not data_loaded
            or self.data is None
            or len(self.data) < min_rows
        )

        if needs_refresh:
            try:
                self.data = self.download_cardio_dataset(min_rows=min_rows)
                os.makedirs('data', exist_ok=True)
                self.data.to_csv(self.data_path, index=False)
                data_loaded = True
                print(f"✅ Downloaded and saved {len(self.data)} records to {self.data_path}")
            except Exception as e:
                print(f"⚠️ External dataset download failed: {e}")
                if self.data is None or len(self.data) == 0:
                    self.data = self.create_sample_data(max(2000, min_rows))
                    self.data.to_csv(self.data_path, index=False)
                    data_loaded = True
                    print(f"✅ Fallback synthetic data created ({len(self.data)} records)")

        if not data_loaded and self.data is None:
            self.data = self.create_sample_data(max(2000, min_rows))
            self.data.to_csv(self.data_path, index=False)
            data_loaded = True
            print(f"✅ Fallback synthetic data created ({len(self.data)} records)")
        
        # IMPORTANT: Don't update training data with history to prevent data leakage
        # Historical records are for prediction tracking only
        
        # Clean data
        print("[*] Cleaning data...")
        original_size = self.data.shape[0]
        self.data = self.data.replace([np.inf, -np.inf], np.nan).dropna()
        cleaned_size = self.data.shape[0]
        
        if original_size != cleaned_size:
            print(f"   Removed {original_size - cleaned_size} records with missing values")
        
        # Add small noise to continuous features to avoid perfect separation
        noise_settings = {
            'age': (3.0, 18, 100),
            'blood_pressure': (8.0, 80, 220),
            'cholesterol': (25.0, 120, 420),
            'heart_rate': (6.0, 40, 150),
            'blood_sugar': (18.0, 60, 320),
            'st_depression': (0.4, 0, 6),
            'BMI': (1.8, 10, 60)
        }

        for col, (std, min_val, max_val) in noise_settings.items():
            if col in self.data.columns:
                noisy_values = self.data[col].astype(float) + np.random.normal(0, std, size=len(self.data))
                self.data[col] = noisy_values.clip(min_val, max_val)

        # Add MINIMAL label noise (3% instead of 10%) to allow proper learning
        if 'target' in self.data.columns:
            flip_fraction = 0.03  # flip only 3% of labels (was 10%)
            flip_idx = self.data.sample(frac=flip_fraction, random_state=42).index
            self.data.loc[flip_idx, 'target'] = 1 - self.data.loc[flip_idx, 'target']
        
        # Define all potential features from new data format (removed vessels_colored)
        all_features = [
            'age', 'blood_pressure', 'cholesterol', 'heart_rate', 
            'blood_sugar', 'chest_pain', 'exercise_angina', 'st_depression',
            'thalassemia', 'BMI', 'smoking_status'
        ]
        
        # Check available features
        available_features = [f for f in all_features if f in self.data.columns]
        
        # If not all features available, add legacy features for backward compatibility
        legacy_features = [
            'systolic_bp', 'diastolic_bp', 'pulse_pressure',
            'cholesterol_level', 'glucose_level', 'bmi', 'height_cm', 'weight_kg',
            'smoke', 'alcohol', 'active', 'sex'
        ]
        
        for feature in legacy_features:
            if feature in self.data.columns and feature not in available_features:
                available_features.append(feature)
        
        print(f"📊 Available features: {len(available_features)}")
        print(f"   Features: {', '.join(available_features)}")
        self.feature_columns = available_features
        
        # Separate features and target
        if 'target' not in self.data.columns:
            raise ValueError("target column is missing from the dataset")
        self.data['target'] = self.data['target'].astype(int)
        
        X = self.data[available_features]
        y = self.data['target']
        
        # Split data (60% training, 40% holdout for validation/test)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.4, random_state=42, stratify=y
        )
        
        # Create validation set from test set (half/half of the 40%)
        val_split = len(self.X_test) // 2
        self.X_val = self.X_test.iloc[:val_split]
        self.X_test = self.X_test.iloc[val_split:]
        self.y_val = self.y_test.iloc[:val_split]
        self.y_test = self.y_test.iloc[val_split:]
        
        # Scale data
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_val_scaled = self.scaler.transform(self.X_val)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"\n[*] Data Statistics:")
        print(f"   Total Records: {len(self.data)}")
        print(f"   Training Set: {self.X_train.shape[0]} records (60%)")
        print(f"   Testing Set: {self.X_test.shape[0]} records (20%)")
        print(f"   Validation Set: {self.X_val.shape[0]} records (20%)")
        
        # Count all patients including those in history
        total_patients_all = len(self.data) + len(self.patient_history)
        print(f"   Total Patients (System + History): {total_patients_all}")
        
        train_counts = self.y_train.value_counts()
        test_counts = self.y_test.value_counts()
        val_counts = self.y_val.value_counts()
        
        print(f"\n[*] Class Distribution:")
        print(f"   Training - Healthy: {train_counts.get(0, 0)}, Sick: {train_counts.get(1, 0)}")
        print(f"   Testing - Healthy: {test_counts.get(0, 0)}, Sick: {test_counts.get(1, 0)}")
        print(f"   Validation - Healthy: {val_counts.get(0, 0)}, Sick: {val_counts.get(1, 0)}")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def get_recent_patients(self, limit=100):
        """Get recent patients with detailed statistics"""
        if self.data is None:
            return pd.DataFrame()
        
        try:
            # Return all patients (training + testing + validation)
            recent_data = self.data.copy()
            
            # Add risk assessment
            def assess_risk(row):
                risk_factors = 0
                if row['age'] > 50: risk_factors += 1
                if row['blood_pressure'] > 140: risk_factors += 1
                if row['cholesterol'] > 240: risk_factors += 1
                if row['blood_sugar'] > 126: risk_factors += 1
                if row['exercise_angina'] == 1: risk_factors += 1
                
                if risk_factors >= 3:
                    return 'High Risk'
                elif risk_factors >= 2:
                    return 'Medium Risk'
                else:
                    return 'Low Risk'
            
            recent_data['risk_assessment'] = recent_data.apply(assess_risk, axis=1)
            recent_data['status'] = recent_data['target'].map({0: 'Healthy', 1: 'Sick'})
            
            # Add record type information
            if self.X_train is not None:
                train_indices = set(self.X_train.index)
                test_indices = set(self.X_test.index)
                val_indices = set(self.X_val.index)
                
                def get_record_type(idx):
                    if idx in train_indices:
                        return 'Training'
                    elif idx in test_indices:
                        return 'Testing'
                    elif idx in val_indices:
                        return 'Validation'
                    else:
                        return 'Unknown'
                
                recent_data['record_type'] = recent_data.index.map(get_record_type)
            else:
                recent_data['record_type'] = 'Training'
            
            # Add formatted date
            recent_data['added_date'] = datetime.now().strftime('%Y-%m-%d')
            
            # Return limited number of patients
            return recent_data.tail(limit).reset_index(drop=True)
            
        except Exception as e:
            print(f"Error in get_recent_patients: {e}")
            return pd.DataFrame()
    
    def get_total_patients_count(self):
        """Get total count of all patients including history"""
        system_patients = len(self.data) if self.data is not None else 0
        history_patients = len(self.patient_history)
        return system_patients + history_patients
    
    def get_patient_statistics(self, limit=100):
        """Get statistics for recent patients"""
        recent_data = self.get_recent_patients(limit)
        
        if recent_data.empty:
            return {
                'total_patients': 0,
                'sick_count': 0,
                'healthy_count': 0,
                'sick_percentage': 0.0,
                'high_risk_count': 0,
                'medium_risk_count': 0,
                'low_risk_count': 0,
                'avg_age': 0.0,
                'avg_blood_pressure': 0.0,
                'avg_cholesterol': 0.0,
                'avg_heart_rate': 0.0,
                'training_count': 0,
                'testing_count': 0,
                'validation_count': 0,
                'total_all_patients': self.get_total_patients_count()
            }
        
        try:
            stats = {
                'total_patients': len(recent_data),
                'sick_count': int(recent_data['target'].sum()),
                'healthy_count': len(recent_data) - int(recent_data['target'].sum()),
                'sick_percentage': float((recent_data['target'].sum() / len(recent_data)) * 100),
                'high_risk_count': len(recent_data[recent_data['risk_assessment'] == 'High Risk']),
                'medium_risk_count': len(recent_data[recent_data['risk_assessment'] == 'Medium Risk']),
                'low_risk_count': len(recent_data[recent_data['risk_assessment'] == 'Low Risk']),
                'avg_age': float(recent_data['age'].mean()),
                'avg_blood_pressure': float(recent_data['blood_pressure'].mean()),
                'avg_cholesterol': float(recent_data['cholesterol'].mean()),
                'avg_heart_rate': float(recent_data['heart_rate'].mean()),
                'training_count': len(recent_data[recent_data['record_type'] == 'Training']),
                'testing_count': len(recent_data[recent_data['record_type'] == 'Testing']),
                'validation_count': len(recent_data[recent_data['record_type'] == 'Validation']),
                'total_all_patients': self.get_total_patients_count()
            }
            
            return stats
        except Exception as e:
            print(f"Error in get_patient_statistics: {e}")
            return {
                'total_patients': len(recent_data),
                'sick_count': 0,
                'healthy_count': 0,
                'sick_percentage': 0.0,
                'high_risk_count': 0,
                'medium_risk_count': 0,
                'low_risk_count': 0,
                'avg_age': 0.0,
                'avg_blood_pressure': 0.0,
                'avg_cholesterol': 0.0,
                'avg_heart_rate': 0.0,
                'training_count': 0,
                'testing_count': 0,
                'validation_count': 0,
                'total_all_patients': self.get_total_patients_count()
            }
    
    def train_ml_models(self, retrain=False):
        """
        Train machine learning models with cross-validation for higher accuracy
        
        Parameters:
        -----------
        retrain : bool
            Retrain even if models exist
        """
        # Start timing
        start_time = time.time()
        
        print("\n" + "="*60)
        print("[*] Training Machine Learning Models")
        print("="*60)
        
        # Check if models already exist and retrain not requested
        if not retrain and self.ml_models:
            print("[+] Using current trained models")
            return
        
        # Ensure we have data
        if self.X_train_scaled is None:
            print("[-] No training data available")
            return
        
        # 1. Logistic Regression with cross-validation
        print("\n[*] 1. Training Logistic Regression...")
        try:
            model_start = time.time()
            lr_model = LogisticRegression(
                random_state=42,
                max_iter=5000,
                C=10.0,
                solver='lbfgs',
                class_weight='balanced',
                penalty='l2'
            )
            
            # Cross-validation
            cv_scores = cross_val_score(lr_model, self.X_train_scaled, self.y_train, cv=5, scoring='accuracy')
            print(f"   Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            lr_model.fit(self.X_train_scaled, self.y_train)
            self.ml_models['LogisticRegression'] = lr_model
            
            # Evaluate on training set
            y_train_pred_lr = lr_model.predict(self.X_train_scaled)
            self.training_metrics['LogisticRegression'] = {
                'accuracy': float(accuracy_score(self.y_train, y_train_pred_lr)),
                'precision': float(precision_score(self.y_train, y_train_pred_lr, zero_division=0)),
                'recall': float(recall_score(self.y_train, y_train_pred_lr, zero_division=0)),
                'f1': float(f1_score(self.y_train, y_train_pred_lr, zero_division=0)),
                'auc': float(roc_auc_score(self.y_train, lr_model.predict_proba(self.X_train_scaled)[:, 1]))
            }
            
            model_time = time.time() - model_start
            print(f"   Training Accuracy: {self.training_metrics['LogisticRegression']['accuracy']:.4f}")
            print(f"   Training AUC: {self.training_metrics['LogisticRegression']['auc']:.4f}")
            print(f"   Training Time: {model_time:.2f}s")
        except Exception as e:
            print(f"[-] Error training Logistic Regression: {e}")
        
        # 2. Random Forest with more trees and cross-validation
        print("\n[*] 2. Training Random Forest...")
        try:
            model_start = time.time()
            rf_model = RandomForestClassifier(
                n_estimators=500,
                random_state=42,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                class_weight='balanced',
                n_jobs=-1,
                bootstrap=True,
                oob_score=True,
                max_features='sqrt'
            )
            
            # Cross-validation
            cv_scores = cross_val_score(rf_model, self.X_train_scaled, self.y_train, cv=5, scoring='accuracy')
            print(f"   Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            rf_model.fit(self.X_train_scaled, self.y_train)
            self.ml_models['RandomForest'] = rf_model
            
            # Evaluate on training set
            y_train_pred_rf = rf_model.predict(self.X_train_scaled)
            self.training_metrics['RandomForest'] = {
                'accuracy': float(accuracy_score(self.y_train, y_train_pred_rf)),
                'precision': float(precision_score(self.y_train, y_train_pred_rf, zero_division=0)),
                'recall': float(recall_score(self.y_train, y_train_pred_rf, zero_division=0)),
                'f1': float(f1_score(self.y_train, y_train_pred_rf, zero_division=0)),
                'auc': float(roc_auc_score(self.y_train, rf_model.predict_proba(self.X_train_scaled)[:, 1]))
            }
            
            model_time = time.time() - model_start
            print(f"   Training Accuracy: {self.training_metrics['RandomForest']['accuracy']:.4f}")
            print(f"   Training AUC: {self.training_metrics['RandomForest']['auc']:.4f}")
            print(f"   OOB Score: {rf_model.oob_score_:.4f}")
            print(f"   Training Time: {model_time:.2f}s")
        except Exception as e:
            print(f"[-] Error training Random Forest: {e}")
        
        # 3. Gradient Boosting with cross-validation
        print("\n[*] 3. Training Gradient Boosting...")
        try:
            model_start = time.time()
            gb_model = GradientBoostingClassifier(
                n_estimators=500,
                random_state=42,
                learning_rate=0.1,
                max_depth=5,
                subsample=0.9,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features='sqrt'
            )
            
            # Cross-validation
            cv_scores = cross_val_score(gb_model, self.X_train_scaled, self.y_train, cv=5, scoring='accuracy')
            print(f"   Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            gb_model.fit(self.X_train_scaled, self.y_train)
            self.ml_models['GradientBoosting'] = gb_model
            
            # Evaluate on training set
            y_train_pred_gb = gb_model.predict(self.X_train_scaled)
            self.training_metrics['GradientBoosting'] = {
                'accuracy': float(accuracy_score(self.y_train, y_train_pred_gb)),
                'precision': float(precision_score(self.y_train, y_train_pred_gb, zero_division=0)),
                'recall': float(recall_score(self.y_train, y_train_pred_gb, zero_division=0)),
                'f1': float(f1_score(self.y_train, y_train_pred_gb, zero_division=0)),
                'auc': float(roc_auc_score(self.y_train, gb_model.predict_proba(self.X_train_scaled)[:, 1]))
            }
            
            model_time = time.time() - model_start
            print(f"   Training Accuracy: {self.training_metrics['GradientBoosting']['accuracy']:.4f}")
            print(f"   Training AUC: {self.training_metrics['GradientBoosting']['auc']:.4f}")
            print(f"   Training Time: {model_time:.2f}s")
        except Exception as e:
            print(f"[-] Error training Gradient Boosting: {e}")
        
        # 4. XGBoost - Advanced gradient boosting with higher accuracy
        if XGBOOST_AVAILABLE:
            print("\n[*] 4. Training XGBoost (Advanced)...")
            try:
                model_start = time.time()
                xgb_model = XGBClassifier(
                    n_estimators=500,
                    random_state=42,
                    learning_rate=0.1,
                    max_depth=6,
                    min_child_weight=1,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    gamma=0,
                    reg_alpha=0,
                    reg_lambda=1.0,
                    tree_method='hist',
                    eval_metric='logloss',
                    verbosity=0
                )
                
                # Cross-validation
                cv_scores = cross_val_score(xgb_model, self.X_train_scaled, self.y_train, cv=5, scoring='accuracy')
                print(f"   Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                
                xgb_model.fit(self.X_train_scaled, self.y_train)
                self.ml_models['XGBoost'] = xgb_model
                
                # Evaluate on training set
                y_train_pred_xgb = xgb_model.predict(self.X_train_scaled)
                self.training_metrics['XGBoost'] = {
                    'accuracy': float(accuracy_score(self.y_train, y_train_pred_xgb)),
                    'precision': float(precision_score(self.y_train, y_train_pred_xgb, zero_division=0)),
                    'recall': float(recall_score(self.y_train, y_train_pred_xgb, zero_division=0)),
                    'f1': float(f1_score(self.y_train, y_train_pred_xgb, zero_division=0)),
                    'auc': float(roc_auc_score(self.y_train, xgb_model.predict_proba(self.X_train_scaled)[:, 1]))
                }
                
                model_time = time.time() - model_start
                print(f"   Training Accuracy: {self.training_metrics['XGBoost']['accuracy']:.4f}")
                print(f"   Training AUC: {self.training_metrics['XGBoost']['auc']:.4f}")
                print(f"   Training Time: {model_time:.2f}s")
            except Exception as e:
                print(f"[-] Error training XGBoost: {e}")
        else:
            print("\n[!] XGBoost not available. Install with: pip install xgboost")
        
        # Calculate total training time
        total_time = time.time() - start_time
        print(f"\n[+] All machine learning models trained successfully!")
        print(f"[*] Total Training Time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    
    def evaluate_models(self):
        """Evaluate all models on test set"""
        print("\n" + "="*60)
        print("[*] Evaluating Models on Test Set")
        print("="*60)
        
        if not self.ml_models:
            print("[-] No models to evaluate")
            return
        
        for name, model in self.ml_models.items():
            try:
                # Predictions
                y_pred = model.predict(self.X_test_scaled)
                y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
                
                # Calculate metrics
                accuracy = float(accuracy_score(self.y_test, y_pred))
                precision = float(precision_score(self.y_test, y_pred, zero_division=0))
                recall = float(recall_score(self.y_test, y_pred, zero_division=0))
                f1 = float(f1_score(self.y_test, y_pred, zero_division=0))
                auc = float(roc_auc_score(self.y_test, y_pred_proba))
                
                # Confusion matrix
                cm = confusion_matrix(self.y_test, y_pred).tolist()
                
                # Classification report
                cr = classification_report(self.y_test, y_pred, output_dict=True, zero_division=0)
                
                self.results[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc,
                    'confusion_matrix': cm,
                    'classification_report': cr,
                    'predictions': y_pred.tolist(),
                    'probabilities': y_pred_proba.tolist()
                }
                
                self.testing_metrics[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc
                }
                
                print(f"\n📈 {name}:")
                print(f"   Accuracy:     {accuracy:.4f}")
                print(f"   Precision:    {precision:.4f}")
                print(f"   Recall:       {recall:.4f}")
                print(f"   F1-Score:     {f1:.4f}")
                print(f"   AUC-ROC:      {auc:.4f}")
            except Exception as e:
                print(f"❌ Error evaluating model {name}: {e}")
    
    def get_best_model(self):
        """Get best performing model based on accuracy"""
        if not self.results:
            return None, 0
        
        best_model = None
        best_accuracy = 0
        
        for name, metrics in self.results.items():
            if metrics['accuracy'] > best_accuracy:
                best_accuracy = metrics['accuracy']
                best_model = name
        
        return best_model, best_accuracy
    
    def compare_models(self):
        """Compare performance of all models"""
        if not self.results:
            print("❌ No results for comparison")
            return None
        
        print("\n" + "="*60)
        print("📊 Model Comparison")
        print("="*60)
        
        # Create DataFrame for comparison
        comparison_data = []
        for model_name, metrics in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'AUC': metrics['auc']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        print("\n📋 Comparison Table:")
        print(comparison_df.to_string(float_format=lambda x: f"{x:.4f}"))
        
        # Get best model
        best_model, best_accuracy = self.get_best_model()
        print(f"\n🎯 Best Model: {best_model}")
        print(f"   Accuracy: {best_accuracy:.4f}")
        
        if best_accuracy >= 0.90:
            print("✅ Achieved accuracy requirement ≥ 90%!")
        else:
            print(f"⚠️  Did not achieve accuracy requirement (needs improvement of {90 - best_accuracy*100:.1f}%)")
        
        return comparison_df
    
    def get_data_statistics(self):
        """Get detailed data statistics"""
        if self.data is None:
            return {
                'total_patients': 0,
                'training_samples': 0,
                'testing_samples': 0,
                'validation_samples': 0,
                'positive_cases': 0,
                'negative_cases': 0,
                'positive_percentage': 0.0,
                'features_count': 0,
                'features_list': [],
                'data_quality': 'No Data',
                'historical_records': len(self.patient_history),
                'total_all_patients': self.get_total_patients_count(),
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'recent_patients_count': 0,
                'recent_patients_stats': {}
            }
        
        try:
            stats = {
                'total_patients': int(len(self.data)),
                'training_samples': int(len(self.X_train)) if self.X_train is not None else 0,
                'testing_samples': int(len(self.X_test)) if self.X_test is not None else 0,
                'validation_samples': int(len(self.X_val)) if self.X_val is not None else 0,
                'positive_cases': int(self.data['target'].sum()),
                'negative_cases': int(len(self.data) - self.data['target'].sum()),
                'positive_percentage': float((self.data['target'].sum() / len(self.data)) * 100),
                'features_count': int(len([col for col in self.data.columns if col not in ['patient_id', 'patient_name', 'target', 'record_type']])),
                'features_list': [col for col in self.data.columns if col not in ['patient_id', 'patient_name', 'target', 'record_type']],
                'data_quality': 'Good' if self.data.isnull().sum().sum() == 0 else 'Has Missing Values',
                'historical_records': int(len(self.patient_history)),
                'total_all_patients': self.get_total_patients_count(),
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'recent_patients_count': int(len(self.get_recent_patients(100))),
                'recent_patients_stats': self.get_patient_statistics(100)
            }
            
            # Add descriptive statistics for each feature
            stats['feature_stats'] = {}
            numeric_features = self.data.select_dtypes(include=[np.number]).columns
            
            for feature in numeric_features:
                if feature not in ['patient_id', 'target']:
                    stats['feature_stats'][feature] = {
                        'mean': float(self.data[feature].mean()),
                        'std': float(self.data[feature].std()),
                        'min': float(self.data[feature].min()),
                        'max': float(self.data[feature].max()),
                        'median': float(self.data[feature].median()),
                        'q1': float(self.data[feature].quantile(0.25)),
                        'q3': float(self.data[feature].quantile(0.75))
                    }
            
            return stats
        except Exception as e:
            print(f"❌ Error getting data statistics: {e}")
            return {
                'total_patients': 0,
                'training_samples': 0,
                'testing_samples': 0,
                'validation_samples': 0,
                'positive_cases': 0,
                'negative_cases': 0,
                'positive_percentage': 0.0,
                'features_count': 0,
                'features_list': [],
                'data_quality': 'Error',
                'historical_records': len(self.patient_history),
                'total_all_patients': self.get_total_patients_count(),
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'recent_patients_count': 0,
                'recent_patients_stats': {}
            }
    
    def get_model_statistics(self):
        """Get detailed model performance statistics"""
        if not self.ml_models:
            return {
                'models_trained': [],
                'best_model': None,
                'best_accuracy': 0.0,
                'training_metrics': {},
                'testing_metrics': {},
                'model_status': 'Not Trained',
                'total_models': 0,
                'avg_accuracy': 0.0
            }
        
        try:
            best_model, best_accuracy = self.get_best_model()
            
            # Calculate average accuracy
            accuracies = [m.get('accuracy', 0) for m in self.testing_metrics.values()]
            avg_acc = float(np.mean(accuracies)) if accuracies else 0.0
            
            stats = {
                'models_trained': list(self.ml_models.keys()),
                'best_model': best_model,
                'best_accuracy': float(best_accuracy) if best_accuracy else 0.0,
                'training_metrics': self.training_metrics,
                'testing_metrics': self.testing_metrics,
                'model_status': 'Trained' if self.ml_models else 'Not Trained',
                'total_models': int(len(self.ml_models)),
                'avg_accuracy': avg_acc
            }
            
            return stats
        except Exception as e:
            print(f"❌ Error getting model statistics: {e}")
            return {
                'models_trained': [],
                'best_model': None,
                'best_accuracy': 0.0,
                'training_metrics': {},
                'testing_metrics': {},
                'model_status': 'Error',
                'total_models': 0,
                'avg_accuracy': 0.0
            }
    
    def save_models(self):
        """Save trained models"""
        print("\n💾 Saving models...")
        
        try:
            # Create models directory if not exists
            os.makedirs('models', exist_ok=True)
            
            # Save machine learning models
            for name, model in self.ml_models.items():
                filename = f"models/{name.lower().replace(' ', '_')}_model.pkl"
                joblib.dump(model, filename)
                print(f"✅ Saved {name} to {filename}")
            
            # Save scaler
            joblib.dump(self.scaler, 'models/scaler.pkl')
            print("✅ Saved scaler")
            
            # Save results
            save_data = {
                'results': self.results,
                'training_metrics': self.training_metrics,
                'testing_metrics': self.testing_metrics,
                'data_statistics': self.get_data_statistics(),
                'patient_history_count': len(self.patient_history),
                'model_statistics': self.get_model_statistics()
            }
            joblib.dump(save_data, 'models/system_results.pkl')
            print("✅ Saved system results")
        except Exception as e:
            print(f"❌ Error saving models: {e}")
    
    def load_models(self):
        """Load trained models"""
        print("\n📂 Loading models...")
        
        loaded_models = 0
        
        try:
            # Load machine learning models
            ml_files = {
                'LogisticRegression': 'logisticregression_model.pkl',
                'RandomForest': 'randomforest_model.pkl',
                'GradientBoosting': 'gradientboosting_model.pkl',
                'XGBoost': 'xgboost_model.pkl'
            }
            
            for name, filename in ml_files.items():
                model_path = f'models/{filename}'
                if os.path.exists(model_path):
                    self.ml_models[name] = joblib.load(model_path)
                    loaded_models += 1
                    print(f"✅ Loaded {name}")
                else:
                    print(f"⚠️  {name} not found at {model_path}")
            
            # Load scaler
            scaler_path = 'models/scaler.pkl'
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                print("✅ Loaded scaler")
            
            # Load results
            results_path = 'models/system_results.pkl'
            if os.path.exists(results_path):
                save_data = joblib.load(results_path)
                self.results = save_data.get('results', {})
                self.training_metrics = save_data.get('training_metrics', {})
                self.testing_metrics = save_data.get('testing_metrics', {})
                print("✅ Loaded system results")
            
            return loaded_models > 0
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return False
    
    def predict_patient(self, patient_data, save_to_history=True):
        """
        Predict for a single patient
        
        Parameters:
        -----------
        patient_data : dict
            Patient data
        save_to_history : bool
            Save to history
            
        Returns:
        --------
        dict
            Prediction results
        """
        try:
            # Convert to DataFrame
            df = pd.DataFrame([patient_data])
            
            # Use 11 features (removed vessels_colored): age, blood_pressure, cholesterol, heart_rate,
            # blood_sugar, chest_pain, exercise_angina, st_depression, 
            # thalassemia, BMI, smoking_status
            all_features = ['age', 'blood_pressure', 'cholesterol', 'heart_rate',
                           'blood_sugar', 'chest_pain', 'exercise_angina',
                           'st_depression', 'thalassemia',
                           'BMI', 'smoking_status']
            
            # Get available features
            available_features = [f for f in all_features if f in df.columns]
            
            # Validate that we have enough features
            if len(available_features) < 10:
                raise ValueError(f"Insufficient features. Got {len(available_features)}, need at least 10")
            
            X = df[available_features]
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            predictions = {}
            
            # Get predictions from all models
            for name, model in self.ml_models.items():
                try:
                    # Get probability
                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(X_scaled)[0]
                        ml_prob = float(proba[1])  # Probability of class 1 (sick)
                    else:
                        ml_prob = float(model.predict(X_scaled)[0])
                    
                    # Determine prediction
                    ml_pred = 1 if ml_prob > 0.5 else 0
                    
                    # Determine confidence level
                    if ml_prob > 0.8 or ml_prob < 0.2:
                        confidence = 'High'
                    elif ml_prob > 0.6 or ml_prob < 0.4:
                        confidence = 'Medium'
                    else:
                        confidence = 'Low'
                    
                    predictions[name] = {
                        'prediction': ml_pred,
                        'probability': ml_prob,
                        'confidence': confidence
                    }
                except Exception as e:
                    print(f"Error predicting with {name}: {e}")
                    predictions[name] = {
                        'prediction': -1,
                        'probability': 0.0,
                        'confidence': 'Unavailable'
                    }
            
            # Get final prediction (weighted voting based on confidence)
            valid_predictions = []
            valid_probabilities = []
            confidence_weights = {'High': 3, 'Medium': 2, 'Low': 1}
            
            for p in predictions.values():
                if p['prediction'] != -1:
                    valid_predictions.append(p['prediction'])
                    valid_probabilities.append(p['probability'])
            
            if valid_predictions:
                # Weighted voting
                weighted_sum = 0
                total_weight = 0
                for name, pred in predictions.items():
                    if pred['prediction'] != -1:
                        weight = confidence_weights.get(pred['confidence'], 1)
                        weighted_sum += pred['prediction'] * weight
                        total_weight += weight
                
                final_prediction = 1 if weighted_sum / total_weight > 0.5 else 0 if total_weight > 0 else -1
                avg_probability = float(np.mean(valid_probabilities)) if valid_probabilities else 0.0
            else:
                final_prediction = -1
                avg_probability = 0.0
            
            # Determine risk factors
            risk_factors = self._determine_risk_factors(patient_data)
            
            # Prepare result
            result = {
                'all_predictions': predictions,
                'final_prediction': final_prediction,
                'avg_probability': avg_probability,
                'risk_factors': risk_factors,
                'risk_level': self._get_risk_level(avg_probability),
                'best_model_prediction': predictions.get('RandomForest', {}).get('prediction', -1),
                'best_model_probability': predictions.get('RandomForest', {}).get('probability', 0.0),
                'timestamp': datetime.now().isoformat()
            }
            
            # Save to history if requested
            if save_to_history:
                self.add_patient_to_history(patient_data, result)
            
            return result
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            # Return default result on error
            return {
                'all_predictions': {},
                'final_prediction': -1,
                'avg_probability': 0.0,
                'risk_factors': [],
                'risk_level': 'Unknown',
                'best_model_prediction': -1,
                'best_model_probability': 0.0,
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }
    
    def _determine_risk_factors(self, patient_data):
        """Determine risk factors based on patient data with professional medical standards"""
        risk_factors = []
        score = 0
        
        # Age risk (major risk factor)
        if 'age' in patient_data:
            age = patient_data['age']
            if age >= 65:
                risk_factors.append(f"🔴 Advanced age ({age} years) - MAJOR RISK")
                score += 3
            elif age > 55:
                risk_factors.append(f"🟠 Age > 55 years ({age}) - MODERATE RISK")
                score += 2
            elif age > 45:
                risk_factors.append(f"🟡 Age > 45 years ({age}) - MILD RISK")
                score += 1
        
        # Blood pressure risk (major risk factor)
        if 'blood_pressure' in patient_data:
            bp = patient_data['blood_pressure']
            if bp >= 160:
                risk_factors.append(f"🔴 Stage 2 Hypertension ({bp} mmHg) - SEVERE")
                score += 3
            elif bp >= 140:
                risk_factors.append(f"🔴 Stage 1 Hypertension ({bp} mmHg) - MAJOR RISK")
                score += 2
            elif bp > 130:
                risk_factors.append(f"🟡 Elevated Blood Pressure ({bp} mmHg) - MILD")
                score += 1
        
        # Cholesterol risk (major risk factor)
        if 'cholesterol' in patient_data:
            chol = patient_data['cholesterol']
            if chol >= 300:
                risk_factors.append(f"🔴 Severe Hypercholesterolemia ({chol} mg/dL) - SEVERE")
                score += 3
            elif chol >= 240:
                risk_factors.append(f"🔴 High Cholesterol ({chol} mg/dL) - MAJOR RISK")
                score += 2
            elif chol >= 200:
                risk_factors.append(f"🟡 Borderline Cholesterol ({chol} mg/dL) - MILD")
                score += 1
        
        # BMI risk (body mass index)
        if 'BMI' in patient_data:
            bmi = float(patient_data['BMI'])
            if bmi >= 35:
                risk_factors.append(f"🔴 Obesity Class II ({bmi:.1f}) - SEVERE")
                score += 3
            elif bmi >= 30:
                risk_factors.append(f"🔴 Obesity Class I ({bmi:.1f}) - MAJOR RISK")
                score += 2
            elif bmi >= 25:
                risk_factors.append(f"🟡 Overweight ({bmi:.1f}) - MILD")
                score += 1
            elif bmi < 18.5:
                risk_factors.append(f"🟡 Underweight ({bmi:.1f}) - MILD")
                score += 1
        
        # Smoking status (major risk factor)
        if 'smoking_status' in patient_data:
            smoking = int(patient_data['smoking_status'])
            if smoking == 2:  # Current smoker
                risk_factors.append("🔴 Active Smoking - MAJOR RISK")
                score += 3
            elif smoking == 1:  # Former smoker
                risk_factors.append("🟡 History of Smoking - MILD RISK")
                score += 1
        
        # Blood sugar risk (major risk factor)
        if 'blood_sugar' in patient_data:
            bs = float(patient_data['blood_sugar'])
            if bs >= 200:
                risk_factors.append(f"🔴 Severe Hyperglycemia ({bs:.0f} mg/dL) - SEVERE")
                score += 3
            elif bs >= 126:
                risk_factors.append(f"🔴 Elevated Blood Sugar ({bs:.0f} mg/dL) - MAJOR RISK")
                score += 2
            elif bs < 70:
                risk_factors.append(f"🟡 Low Blood Sugar ({bs:.0f} mg/dL) - MILD")
                score += 1
        
        # Heart rate risk
        if 'heart_rate' in patient_data:
            hr = int(patient_data['heart_rate'])
            if hr > 110:
                risk_factors.append(f"🟠 Tachycardia ({hr} bpm) - MODERATE")
                score += 2
            elif hr > 100:
                risk_factors.append(f"🟡 Elevated Heart Rate ({hr} bpm) - MILD")
                score += 1
            elif hr < 50:
                risk_factors.append(f"🟡 Bradycardia ({hr} bpm) - MILD")
                score += 1
        
        # Chest pain type risk (major risk factor)
        if 'chest_pain' in patient_data:
            cp = int(patient_data['chest_pain'])
            if cp == 3:  # Typical angina
                risk_factors.append("🔴 Typical Angina Pectoris - SEVERE")
                score += 3
            elif cp == 2:  # Atypical
                risk_factors.append("🟠 Atypical Chest Pain - MODERATE")
                score += 2
            elif cp == 1:
                risk_factors.append("🟡 Chest Pain Reported - MILD")
                score += 1
        
        # Exercise-induced angina (major risk factor)
        if 'exercise_angina' in patient_data and patient_data['exercise_angina'] == 1:
            risk_factors.append("🔴 Exercise-Induced Angina - MAJOR RISK")
            score += 3
        
        # ST depression on ECG (major risk factor)
        if 'st_depression' in patient_data:
            st = float(patient_data['st_depression'])
            if st >= 2.5:
                risk_factors.append(f"🔴 Significant ST Depression ({st:.1f} mm) - SEVERE")
                score += 3
            elif st > 1.0:
                risk_factors.append(f"🔴 ST Segment Depression ({st:.1f} mm) - MAJOR RISK")
                score += 2
            elif st > 0:
                risk_factors.append(f"🟡 Minor ST Depression ({st:.1f} mm) - MILD")
                score += 1
        
        # Add summary score at the beginning (max score now 36 instead of 39)
        if score > 0:
            risk_factors.insert(0, f"📊 OVERALL RISK SCORE: {score}/36 ({score/36*100:.1f}%)")
        
        return risk_factors
    
    def predict_batch(self, batch_data, save_to_history=True):
        """
        Predict for a batch of patients
        
        Parameters:
        -----------
        batch_data : pandas.DataFrame
            Batch data
        save_to_history : bool
            Save to history
            
        Returns:
        --------
        list
            List of prediction results
        """
        predictions_list = []
        
        for idx, row in batch_data.iterrows():
            patient_data = row.to_dict()
            
            # Get prediction
            prediction = self.predict_patient(patient_data, save_to_history=False)
            
            # Add patient info
            prediction['patient_info'] = {
                'patient_number': idx + 1,
                'patient_name': patient_data.get('patient_name', f'Patient_{idx + 1}'),
                'age': patient_data.get('age', 'N/A'),
                'blood_pressure': patient_data.get('blood_pressure', 'N/A'),
                'cholesterol': patient_data.get('cholesterol', 'N/A')
            }
            
            predictions_list.append(prediction)
            
            # Save to history if requested
            if save_to_history:
                self.add_patient_to_history(patient_data, prediction)
        
        return predictions_list
    
    def delete_prediction_record(self, record_id):
        """Delete a prediction record from history"""
        try:
            record_id = int(record_id)
            if 0 <= record_id < len(self.patient_history):
                deleted_record = self.patient_history.pop(record_id)
                # Reassign IDs to maintain order
                for i, record in enumerate(self.patient_history):
                    record['id'] = i + 1
                self.save_patient_history()
                return True, deleted_record
            return False, None
        except Exception as e:
            print(f"❌ Error deleting record: {e}")
            return False, None
    
    def delete_multiple_predictions(self, record_ids):
        """Delete multiple prediction records"""
        try:
            deleted_records = []
            # Sort in descending order to avoid index issues
            for record_id in sorted(record_ids, reverse=True):
                if 0 <= record_id < len(self.patient_history):
                    deleted_records.append(self.patient_history.pop(record_id))
            
            # Reassign IDs
            for i, record in enumerate(self.patient_history):
                record['id'] = i + 1
            
            self.save_patient_history()
            return True, deleted_records
        except Exception as e:
            print(f"❌ Error deleting records: {e}")
            return False, []
    
    def delete_system_patient(self, patient_id):
        """Delete a patient from system data (training/testing data)"""
        try:
            if self.data is not None and 'patient_id' in self.data.columns:
                original_size = len(self.data)
                self.data = self.data[self.data['patient_id'] != patient_id]
                
                if len(self.data) < original_size:
                    # Save updated data
                    self.data.to_csv(self.data_path, index=False)
                    # Reload and reprocess data
                    self.load_and_preprocess_data(update_from_history=False)
                    return True
            return False
        except Exception as e:
            print(f"❌ Error deleting system patient: {e}")
            return False

    def export_predictions_to_excel(self, predictions_list, filename='predictions_export.xlsx'):
        """
        Export predictions to Excel file
        
        Parameters:
        -----------
        predictions_list : list
            List of predictions
        filename : str
            Output filename
            
        Returns:
        --------
        bool
            Success status
        """
        if not predictions_list:
            print("❌ No predictions to export")
            return False
        
        try:
            # Prepare data for Excel
            excel_data = []
            
            for pred in predictions_list:
                patient_info = pred.get('patient_info', {})
                
                excel_data.append({
                    'Patient ID': patient_info.get('patient_number', ''),
                    'Patient Name': patient_info.get('patient_name', ''),
                    'Age': patient_info.get('age', ''),
                    'Blood Pressure': patient_info.get('blood_pressure', ''),
                    'Cholesterol': patient_info.get('cholesterol', ''),
                    'Final Prediction': 'Sick' if pred['final_prediction'] == 1 else 'Healthy',
                    'Risk Level': pred.get('risk_level', 'Unknown'),
                    'Average Probability': f"{pred['avg_probability']:.2%}",
                    'Risk Factors Count': len(pred.get('risk_factors', [])),
                    'Risk Factors': ', '.join(pred.get('risk_factors', [])),
                    'Logistic Regression': pred['all_predictions'].get('LogisticRegression', {}).get('prediction', -1),
                    'Random Forest': pred['all_predictions'].get('RandomForest', {}).get('prediction', -1),
                    'Gradient Boosting': pred['all_predictions'].get('GradientBoosting', {}).get('prediction', -1)
                })
            
            # Create DataFrame
            df = pd.DataFrame(excel_data)
            
            # Create Excel writer
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # Write main predictions
                df.to_excel(writer, sheet_name='Predictions', index=False)
                
                # Add summary statistics
                summary_data = {
                    'Metric': ['Total Patients', 'Sick Patients', 'Healthy Patients', 
                              'Average Risk Probability', 'High Risk Patients'],
                    'Value': [
                        len(predictions_list),
                        sum(1 for p in predictions_list if p['final_prediction'] == 1),
                        sum(1 for p in predictions_list if p['final_prediction'] == 0),
                        f"{np.mean([p['avg_probability'] for p in predictions_list]):.2%}",
                        sum(1 for p in predictions_list if p['avg_probability'] > 0.7)
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
                
                # Format Excel file
                workbook = writer.book
                
                # Format Predictions sheet
                worksheet = writer.sheets['Predictions']
                for column in worksheet.columns:
                    max_length = 0
                    column = [cell for cell in column]
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column[0].column_letter].width = adjusted_width
            
            print(f"✅ Exported predictions to {filename}")
            return True
            
        except Exception as e:
            print(f"❌ Error exporting to Excel: {e}")
            return False

def main():
    """
    Main function
    """
    print("="*70)
    print("🏥 Heart Disease Prediction AI System")
    print("="*70)
    
    # Create instance
    predictor = HeartDiseasePredictor()
    
    # Try to load existing models
    if predictor.load_models():
        print("✅ Loaded pre-trained models")
        
        # Load data for statistics
        predictor.load_and_preprocess_data()
    else:
        print("🔄 Training new models...")
        
        # Load and preprocess data
        predictor.load_and_preprocess_data()
        
        # Train models
        predictor.train_ml_models()
        
        # Evaluate models
        predictor.evaluate_models()
        
        # Save models
        predictor.save_models()
    
    # Compare models
    comparison = predictor.compare_models()
    
    # Get statistics
    data_stats = predictor.get_data_statistics()
    model_stats = predictor.get_model_statistics()
    recent_patients = predictor.get_recent_patients(100)
    patient_stats = predictor.get_patient_statistics(100)
    
    print("\n" + "="*70)
    print("📊 System Statistics")
    print("="*70)
    
    print(f"\n📁 Data Statistics:")
    print(f"   Total System Patients: {data_stats.get('total_patients', 0)}")
    print(f"   Total All Patients (System + History): {data_stats.get('total_all_patients', 0)}")
    print(f"   Training Samples: {data_stats.get('training_samples', 0)}")
    print(f"   Testing Samples: {data_stats.get('testing_samples', 0)}")
    print(f"   Positive Cases: {data_stats.get('positive_cases', 0)} ({data_stats.get('positive_percentage', 0):.1f}%)")
    print(f"   Features: {data_stats.get('features_count', 0)}")
    print(f"   Historical Records: {data_stats.get('historical_records', 0)}")
    
    print(f"\n📊 Recent Patients (Last 100):")
    print(f"   Sick: {patient_stats.get('sick_count', 0)} ({patient_stats.get('sick_percentage', 0):.1f}%)")
    print(f"   High Risk: {patient_stats.get('high_risk_count', 0)}")
    print(f"   Average Age: {patient_stats.get('avg_age', 0):.1f}")
    
    print(f"\n🤖 Model Statistics:")
    print(f"   Trained Models: {', '.join(model_stats.get('models_trained', []))}")
    print(f"   Best Model: {model_stats.get('best_model', 'None')}")
    print(f"   Best Accuracy: {model_stats.get('best_accuracy', 0):.4f}")
    print(f"   Model Status: {model_stats.get('model_status', 'Unknown')}")
    
    # Test with sample patient
    print("\n" + "="*70)
    print("🧪 System Test - Sample Patient")
    print("="*70)
    
    sample_patient = {
        'patient_name': 'John Smith',
        'age': 58,
        'blood_pressure': 142,
        'cholesterol': 265,
        'heart_rate': 88,
        'blood_sugar': 118,
        'chest_pain': 2,
        'exercise_angina': 1,
        'st_depression': 1.8,
        'vessels_colored': 2,
        'thalassemia': 1
    }
    
    result = predictor.predict_patient(sample_patient)
    
    print(f"\n📋 Patient Information:")
    print(f"   Name: {sample_patient['patient_name']}")
    print(f"   Age: {sample_patient['age']} years")
    print(f"   Blood Pressure: {sample_patient['blood_pressure']} mmHg")
    print(f"   Cholesterol: {sample_patient['cholesterol']} mg/dL")
    
    print(f"\n🎯 Prediction Results:")
    print(f"   Final Prediction: {'Sick' if result['final_prediction'] == 1 else 'Healthy'}")
    print(f"   Average Probability: {result['avg_probability']:.2%}")
    print(f"   Risk Level: {result.get('risk_level', 'Unknown')}")
    
    if result['risk_factors']:
        print(f"\n⚠️  Risk Factors Detected:")
        for factor in result['risk_factors']:
            print(f"   • {factor}")
    
    print(f"\n📊 Historical Records: {len(predictor.patient_history)}")
    print(f"📈 Recent Patients in System: {len(recent_patients)}")
    
    print("\n✅ System is ready for use!")
    return predictor

if __name__ == "__main__":
    predictor = main()