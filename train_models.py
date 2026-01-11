#!/usr/bin/env python
"""
Train heart disease prediction models with 4000 patient dataset
"""

from core.ai_pipeline import HeartDiseasePredictor

print('Starting model training with 4000 patient records...')
predictor = HeartDiseasePredictor()
predictor.load_and_preprocess_data()
print('\nTraining ML models...')
predictor.train_ml_models()
print('\nEvaluating models...')
predictor.evaluate_models()
print('\nSaving models...')
predictor.save_models()

print('\n' + '='*70)
print('SUCCESS: System trained on 4000 patients!')
print('='*70)

stats = predictor.get_model_statistics()
print(f"Best Model: {stats.get('best_model')}")
print(f"Accuracy: {stats.get('best_accuracy'):.2%}")
print(f"Features Used: {len(predictor.feature_columns)}")
print(f"  {', '.join(predictor.feature_columns)}")
