#!/usr/bin/env python
"""
Debug: Check what features are actually being used in predictions
"""

from core.ai_pipeline import HeartDiseasePredictor
import pandas as pd

predictor = HeartDiseasePredictor()
predictor.load_and_preprocess_data()
predictor.train_ml_models()

print("=" * 80)
print("FEATURE DEBUG")
print("=" * 80)

print(f"\n✅ Features used for training: {predictor.feature_columns}")
print(f"Total features: {len(predictor.feature_columns)}")

# Check a test patient
test_patient = {
    'patient_name': 'Test',
    'age': 65,
    'blood_pressure': 165,
    'cholesterol': 290,
    'heart_rate': 105,
    'blood_sugar': 180,
    'chest_pain': 3,
    'exercise_angina': 1,
    'st_depression': 2.5,
    'vessels_colored': 3,
    'thalassemia': 2,
    'BMI': 32.5,
    'smoking_status': 2
}

df = pd.DataFrame([test_patient])
print(f"\n✅ Test patient DataFrame columns: {df.columns.tolist()}")
print(f"Test patient data:")
print(df)

# Check what data is available
available = [f for f in predictor.feature_columns if f in df.columns]
print(f"\n✅ Available features in test data: {available}")
print(f"Count: {len(available)}")

# Check test data values
print(f"\n✅ Test data values for prediction:")
for col in available:
    val = df[col].values[0]
    print(f"  {col:25s}: {val}")

# Check if scaling is the issue
X = df[available]
X_scaled = predictor.scaler.transform(X)
print(f"\n✅ Scaled values:")
for i, col in enumerate(available):
    val = X_scaled[0][i]
    print(f"  {col:25s}: {val:.4f}")
