#!/usr/bin/env python
"""
Test the prediction system with new data and features
"""

from core.ai_pipeline import HeartDiseasePredictor
import json

print("\n" + "="*70)
print("Testing Heart Disease Prediction System - 4000 Patient Model")
print("="*70)

# Load trained models
predictor = HeartDiseasePredictor()
predictor.load_and_preprocess_data(update_from_history=False)
predictor.load_models()

# Test cases with different risk profiles
test_patients = [
    {
        "name": "Low Risk Patient",
        "data": {
            "age": 45,
            "blood_pressure": 120,
            "cholesterol": 200,
            "heart_rate": 75,
            "blood_sugar": 100,
            "chest_pain": 0,
            "exercise_angina": 0,
            "st_depression": 0.5,
            "vessels_colored": 0,
            "thalassemia": 0
        }
    },
    {
        "name": "Medium Risk Patient",
        "data": {
            "age": 55,
            "blood_pressure": 140,
            "cholesterol": 260,
            "heart_rate": 85,
            "blood_sugar": 120,
            "chest_pain": 1,
            "exercise_angina": 0,
            "st_depression": 1.2,
            "vessels_colored": 1,
            "thalassemia": 1
        }
    },
    {
        "name": "High Risk Patient",
        "data": {
            "age": 70,
            "blood_pressure": 160,
            "cholesterol": 300,
            "heart_rate": 100,
            "blood_sugar": 180,
            "chest_pain": 3,
            "exercise_angina": 1,
            "st_depression": 2.5,
            "vessels_colored": 3,
            "thalassemia": 2
        }
    }
]

for patient_test in test_patients:
    print(f"\n{'='*70}")
    print(f"Patient: {patient_test['name']}")
    print(f"{'='*70}")
    
    # Get prediction
    result = predictor.predict_patient(patient_test['data'], save_to_history=False)
    
    print(f"\nInput Data:")
    for key, val in patient_test['data'].items():
        print(f"  {key}: {val}")
    
    print(f"\nPrediction Results:")
    print(f"  Final Prediction: {'SICK (Disease)' if result['final_prediction'] == 1 else 'HEALTHY (No Disease)'}")
    print(f"  Risk Probability: {result['avg_probability']:.2%}")
    print(f"  Risk Level: {result['risk_level']}")
    
    print(f"\nModel Predictions:")
    for model_name, pred in result['all_predictions'].items():
        pred_text = 'SICK' if pred['prediction'] == 1 else 'HEALTHY'
        print(f"  {model_name}: {pred_text} ({pred['probability']:.2%}) - Confidence: {pred['confidence']}")
    
    if result['risk_factors']:
        print(f"\nRisk Factors Detected:")
        for factor in result['risk_factors']:
            print(f"  - {factor}")

print("\n" + "="*70)
print("Test completed successfully!")
print("="*70)
