#!/usr/bin/env python
"""
Clinical Risk Score Calculator - Direct Medical Approach
Tests the new comprehensive risk assessment system
"""

from core.ai_pipeline import HeartDiseasePredictor

predictor = HeartDiseasePredictor()
predictor.load_and_preprocess_data()
predictor.load_models()  # Load trained models

print("=" * 80)
print("DIRECT CLINICAL RISK ASSESSMENT (WITHOUT ML MODELS)")
print("=" * 80)

def calculate_clinical_risk_score(patient_data):
    """Calculate risk score directly from medical guidelines"""
    score = 0
    details = []
    
    # 1. Age (10 points max)
    age = patient_data.get('age', 0)
    if age >= 60:
        score += 10
        details.append(f"Age {age}: 10 points (High risk)")
    elif age >= 50:
        score += 7
        details.append(f"Age {age}: 7 points (Moderate risk)")
    elif age >= 40:
        score += 4
        details.append(f"Age {age}: 4 points (Mild risk)")
    
    # 2. Blood Pressure (10 points max)
    bp = patient_data.get('blood_pressure', 0)
    if bp >= 160:
        score += 10
        details.append(f"BP {bp}: 10 points (Stage 2 HTN)")
    elif bp >= 140:
        score += 7
        details.append(f"BP {bp}: 7 points (Stage 1 HTN)")
    elif bp > 130:
        score += 4
        details.append(f"BP {bp}: 4 points (Elevated)")
    
    # 3. Cholesterol (10 points max)
    chol = patient_data.get('cholesterol', 0)
    if chol >= 300:
        score += 10
        details.append(f"Cholesterol {chol}: 10 points (Severe)")
    elif chol >= 240:
        score += 7
        details.append(f"Cholesterol {chol}: 7 points (High)")
    elif chol >= 200:
        score += 4
        details.append(f"Cholesterol {chol}: 4 points (Borderline)")
    
    # 4. BMI (10 points max)
    bmi = patient_data.get('BMI', 0)
    if bmi >= 35:
        score += 10
        details.append(f"BMI {bmi}: 10 points (Obese Class II)")
    elif bmi >= 30:
        score += 7
        details.append(f"BMI {bmi}: 7 points (Obese Class I)")
    elif bmi >= 25:
        score += 4
        details.append(f"BMI {bmi}: 4 points (Overweight)")
    
    # 5. Blood Sugar (10 points max)
    bs = patient_data.get('blood_sugar', 0)
    if bs >= 200:
        score += 10
        details.append(f"Blood Sugar {bs}: 10 points (Severe)")
    elif bs >= 126:
        score += 7
        details.append(f"Blood Sugar {bs}: 7 points (Elevated)")
    elif bs < 70:
        score += 4
        details.append(f"Blood Sugar {bs}: 4 points (Low)")
    
    # 6. Smoking (10 points max)
    smoking = patient_data.get('smoking_status', 0)
    if smoking == 2:
        score += 10
        details.append(f"Smoking Status: 10 points (Current smoker)")
    elif smoking == 1:
        score += 4
        details.append(f"Smoking Status: 4 points (Former smoker)")
    
    # 7. Chest Pain (10 points max)
    cp = patient_data.get('chest_pain', 0)
    if cp == 3:
        score += 10
        details.append(f"Chest Pain {cp}: 10 points (Typical angina)")
    elif cp == 2:
        score += 6
        details.append(f"Chest Pain {cp}: 6 points (Atypical)")
    elif cp == 1:
        score += 3
        details.append(f"Chest Pain {cp}: 3 points (Non-anginal)")
    
    # 8. Exercise Angina (10 points max)
    exang = patient_data.get('exercise_angina', 0)
    if exang == 1:
        score += 10
        details.append(f"Exercise Angina: 10 points (Present)")
    
    # 9. ST Depression (10 points max)
    st = patient_data.get('st_depression', 0)
    if st >= 2.5:
        score += 10
        details.append(f"ST Depression {st}: 10 points (Significant)")
    elif st > 1:
        score += 7
        details.append(f"ST Depression {st}: 7 points (Moderate)")
    elif st > 0:
        score += 4
        details.append(f"ST Depression {st}: 4 points (Minor)")
    
    # 10. Vessels Affected (10 points max)
    vessels = patient_data.get('vessels_colored', 0)
    if vessels >= 3:
        score += 10
        details.append(f"Vessels: 10 points (3+ affected)")
    elif vessels >= 2:
        score += 7
        details.append(f"Vessels: 7 points (2 affected)")
    elif vessels == 1:
        score += 4
        details.append(f"Vessels: 4 points (1 affected)")
    
    return score, details

# Test high-risk patient
high_risk = {
    'patient_name': 'Omar Hassan',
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

score, details = calculate_clinical_risk_score(high_risk)
print(f"\nPatient: {high_risk['patient_name']}")
print(f"\nClinical Features:")
print(f"  Age: {high_risk['age']} | BP: {high_risk['blood_pressure']} | Chol: {high_risk['cholesterol']}")
print(f"  HR: {high_risk['heart_rate']} | BS: {high_risk['blood_sugar']} | BMI: {high_risk['BMI']}")
print(f"\nScoring Breakdown:")
for detail in details:
    print(f"  ✓ {detail}")

print(f"\n{'='*60}")
print(f"TOTAL RISK SCORE: {score}/100")
print(f"{'='*60}")

if score >= 80:
    print("🔴 CRITICAL RISK - Immediate medical intervention needed")
    print("Probability of disease: 95%+ (Very likely to have heart disease)")
elif score >= 70:
    print("🔴 VERY HIGH RISK")
    print("Probability of disease: 80-95%")
elif score >= 60:
    print("🟠 HIGH RISK")
    print("Probability of disease: 60-80%")
elif score >= 50:
    print("🟠 MODERATE-HIGH RISK")
    print("Probability of disease: 40-60%")
elif score >= 40:
    print("🟡 MODERATE RISK")
    print("Probability of disease: 20-40%")
else:
    print("🟢 LOW RISK")
    print("Probability of disease: <20%")

# Now compare with ML predictions
print(f"\n{'='*80}")
print("COMPARISON: ML MODELS vs CLINICAL SCORE")
print(f"{'='*80}")

result = predictor.predict_patient(high_risk, save_to_history=False)
print(f"\n🤖 Machine Learning Predictions:")
print(f"  Average Probability: {result['avg_probability']:.2%}")
print(f"  Risk Level: {result['risk_level']}")
print(f"  Final Prediction: {'🔴 SICK' if result['final_prediction'] == 1 else '🟢 HEALTHY'}")

print(f"\n📊 Individual Model Predictions:")
for model_name, pred in result['all_predictions'].items():
    print(f"  {model_name:20s}: {pred['probability']:.2%} -> {'SICK' if pred['prediction']==1 else 'HEALTHY'}")
