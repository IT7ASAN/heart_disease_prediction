#!/usr/bin/env python
"""
Train heart disease prediction models - Optimized Version
- 80% Training, 20% Testing
- 4 Advanced Models (LogisticRegression, RandomForest, GradientBoosting, XGBoost)
- Timing Information
- All Features Support
"""

from core.ai_pipeline import HeartDiseasePredictor
import time
from datetime import datetime

print("\n" + "="*80)
print(" "*15 + "Heart Disease Prediction System - Model Training")
print(" "*20 + "4000 Patient Dataset | 80/20 Split")
print("="*80)

# Record start time
overall_start = time.time()
print(f"\n[*] Training started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

try:
    # Initialize predictor
    print("\n[*] Initializing system...")
    predictor = HeartDiseasePredictor()
    
    # Load and preprocess data
    print("\n[*] Loading and preprocessing data...")
    load_start = time.time()
    predictor.load_and_preprocess_data()
    load_time = time.time() - load_start
    print(f"[+] Data loading completed in {load_time:.2f}s")
    
    # Train models
    print("\n[*] Training machine learning models...")
    predictor.train_ml_models(retrain=True)
    
    # Evaluate models
    print("\n[*] Evaluating models on test set...")
    eval_start = time.time()
    predictor.evaluate_models()
    eval_time = time.time() - eval_start
    
    # Save models
    print("\n[*] Saving trained models...")
    save_start = time.time()
    predictor.save_models()
    save_time = time.time() - save_start
    print(f"[+] Models saved in {save_time:.2f}s")
    
    # Get statistics
    stats = predictor.get_model_statistics()
    
    # Print summary
    print("\n" + "="*80)
    print(" "*25 + "TRAINING SUMMARY")
    print("="*80)
    
    print(f"\n[*] Data Statistics:")
    print(f"    Total Patients: 4000")
    print(f"    Training Set: {len(predictor.X_train)} (80%)")
    print(f"    Testing Set: {len(predictor.X_test)} (10%)")
    print(f"    Validation Set: {len(predictor.X_val)} (10%)")
    
    print(f"\n[*] Features Used: {len(predictor.feature_columns)}")
    for i, feature in enumerate(predictor.feature_columns, 1):
        print(f"    {i}. {feature}")
    
    print(f"\n[*] Models Trained: {len(predictor.ml_models)}")
    for model_name in predictor.ml_models.keys():
        print(f"    - {model_name}")
    
    print(f"\n[*] Model Performance (Test Set):")
    print(f"    {'Model':<25} {'Accuracy':<15} {'AUC':<15}")
    print(f"    {'-'*55}")
    
    best_model = stats.get('best_model', 'N/A')
    best_accuracy = stats.get('best_accuracy', 0)
    
    for model_name, results in predictor.results.items():
        accuracy = results.get('accuracy', 0)
        auc = results.get('auc', 0)
        marker = " <-- BEST" if model_name == best_model else ""
        print(f"    {model_name:<25} {accuracy:<15.2%} {auc:<15.4f}{marker}")
    
    print(f"\n[*] Timing Information:")
    print(f"    Data Loading:    {load_time:.2f}s")
    print(f"    Model Training:  {stats.get('training_time', 0):.2f}s")
    print(f"    Model Evaluation: {eval_time:.2f}s")
    print(f"    Model Saving:    {save_time:.2f}s")
    
    overall_time = time.time() - overall_start
    print(f"    ─────────────────────")
    print(f"    TOTAL TIME:      {overall_time:.2f}s ({overall_time/60:.2f} minutes)")
    
    print(f"\n[*] Best Model: {best_model}")
    print(f"[*] Best Accuracy: {best_accuracy:.2%}")
    
    print("\n" + "="*80)
    print("[+] Training completed successfully!")
    print("="*80)
    print(f"\n[*] Models are ready for prediction.")
    print(f"[*] To start the UI, run: streamlit run ui/app.py\n")
    
except Exception as e:
    print(f"\n[-] Error during training: {e}")
    import traceback
    traceback.print_exc()

print(f"\n[*] Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
