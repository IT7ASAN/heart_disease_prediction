"""
Heart Disease Prediction System Launcher
"""

import subprocess
import sys
import os
import time
import pandas as pd
from datetime import datetime
import shutil
import json

def run_system():
    """Run complete heart disease prediction system"""
    print("="*70)
    print("🏥 Heart Disease Prediction AI System - Launcher")
    print("="*70)
    print("\nOptions:")
    print("1. Train machine learning models and start system")
    print("2. Start system with existing models")
    print("3. Test system with sample data")
    print("4. Backup system data")
    print("5. Restore system data")
    print("6. View system statistics")
    print("7. Exit")
    
    try:
        choice = input("\nEnter your choice (1-7): ")
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
    
    if choice == '1':
        print("\n🔄 Training machine learning models...")
        try:
            # Import and run AI pipeline
            from core.ai_pipeline import HeartDiseasePredictor
            
            # Create necessary folders
            os.makedirs('data', exist_ok=True)
            os.makedirs('models', exist_ok=True)
            os.makedirs('backups', exist_ok=True)
            
            predictor = HeartDiseasePredictor()
            predictor.load_and_preprocess_data()
            predictor.train_ml_models()
            predictor.evaluate_models()
            predictor.save_models()
            
            print("\n✅ Models trained successfully!")
            
            # Get statistics
            data_stats = predictor.get_data_statistics()
            model_stats = predictor.get_model_statistics()
            
            print(f"\n📊 System Statistics:")
            print(f"   Total System Patients: {data_stats.get('total_patients', 0)}")
            print(f"   Total All Patients (System + History): {data_stats.get('total_all_patients', 0)}")
            print(f"   Prediction Records: {len(predictor.patient_history)}")
            
            # Get recent patients
            recent_patients = predictor.get_recent_patients(100)
            print(f"👥 System Patients (Last 100): {len(recent_patients)}")
            
            # Show training/testing split
            stats = predictor.get_patient_statistics(100)
            print(f"   Training: {stats.get('training_count', 0)}")
            print(f"   Testing: {stats.get('testing_count', 0)}")
            print(f"   Validation: {stats.get('validation_count', 0)}")
            
            # Model accuracy
            best_model = model_stats.get('best_model', 'N/A')
            best_accuracy = model_stats.get('best_accuracy', 0)
            print(f"\n🤖 Model Performance:")
            print(f"   Best Model: {best_model}")
            print(f"   Accuracy: {best_accuracy:.1%}")
            
            if best_accuracy >= 0.9:
                print("✅ Achieved target accuracy of ≥90%!")
            else:
                print(f"⚠️  Needs improvement (target: ≥90%)")
            
            time.sleep(2)
            print("\n🚀 Starting Streamlit application...")
            time.sleep(1)
            
            # Start Streamlit
            subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/app.py"])
            
        except Exception as e:
            print(f"❌ Error: {e}")
            print("\nPlease ensure all dependencies are installed:")
            print("pip install streamlit pandas numpy scikit-learn plotly joblib matplotlib seaborn streamlit-option-menu openpyxl")
    
    elif choice == '2':
        print("\n🚀 Starting Streamlit application with existing models...")
        try:
            # Check if models exist
            if not os.path.exists('models'):
                print("❌ No trained models found. Please train models first (Option 1).")
                run_system()
                return
            
            subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/app.py"])
        except Exception as e:
            print(f"❌ Error starting application: {e}")
            input("\nPress Enter to continue...")
            run_system()
    
    elif choice == '3':
        print("\n🧪 Testing system with sample data...")
        try:
            from core.ai_pipeline import HeartDiseasePredictor
            
            predictor = HeartDiseasePredictor()
            
            # Create test data
            test_data = pd.DataFrame({
                'patient_name': ['Test Patient 1', 'Test Patient 2', 'Test Patient 3', 'Test Patient 4', 'Test Patient 5'],
                'age': [45, 65, 55, 38, 72],
                'blood_pressure': [120, 150, 130, 110, 160],
                'cholesterol': [200, 280, 240, 180, 300],
                'heart_rate': [70, 90, 80, 65, 95],
                'blood_sugar': [100, 140, 120, 90, 150],
                'chest_pain': [1, 3, 2, 0, 3],
                'exercise_angina': [0, 1, 0, 0, 1],
                'st_depression': [0.0, 2.5, 1.0, 0.5, 3.0],
                'vessels_colored': [0, 2, 1, 0, 3],
                'thalassemia': [0, 1, 0, 0, 2]
            })
            
            # Test predictions
            print("\n📊 Test Results:")
            print("="*60)
            
            results = []
            for idx, row in test_data.iterrows():
                result = predictor.predict_patient(row.to_dict(), save_to_history=False)
                results.append({
                    'Patient': row['patient_name'],
                    'Age': row['age'],
                    'BP': row['blood_pressure'],
                    'Chol': row['cholesterol'],
                    'Prediction': 'Sick' if result['final_prediction'] == 1 else 'Healthy',
                    'Probability': f"{result['avg_probability']:.2%}",
                    'Risk Level': result.get('risk_level', 'Unknown')
                })
            
            # Display results
            results_df = pd.DataFrame(results)
            print("\n" + results_df.to_string(index=False))
            
            print("\n" + "="*60)
            
            # Get statistics
            data_stats = predictor.get_data_statistics()
            model_stats = predictor.get_model_statistics()
            
            print(f"📈 System Statistics:")
            print(f"   Total System Patients: {data_stats.get('total_patients', 0)}")
            print(f"   Total All Patients: {data_stats.get('total_all_patients', 0)}")
            print(f"   Prediction Records: {len(predictor.patient_history)}")
            print(f"   Trained Models: {len(predictor.ml_models)}")
            
            # Get recent patients
            recent_patients = predictor.get_recent_patients(100)
            print(f"   System Patients (Last 100): {len(recent_patients)}")
            
            # Model accuracy
            best_model = model_stats.get('best_model', 'N/A')
            best_accuracy = model_stats.get('best_accuracy', 0)
            print(f"\n🤖 Model Performance:")
            print(f"   Best Model: {best_model}")
            print(f"   Accuracy: {best_accuracy:.1%}")
            
            print("\n✅ System test completed successfully!")
            
            input("\nPress Enter to continue...")
            run_system()
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            input("\nPress Enter to continue...")
            run_system()
    
    elif choice == '4':
        print("\n💾 Creating system backup...")
        try:
            from core.ai_pipeline import HeartDiseasePredictor
            import shutil
            import json
            
            predictor = HeartDiseasePredictor()
            
            # Create backup directory with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_dir = f"backups/backup_{timestamp}"
            os.makedirs(backup_dir, exist_ok=True)
            
            # Backup data files
            if os.path.exists('data'):
                shutil.copytree('data', f'{backup_dir}/data', dirs_exist_ok=True)
            
            # Backup models
            if os.path.exists('models'):
                shutil.copytree('models', f'{backup_dir}/models', dirs_exist_ok=True)
            
            # Create backup information
            data_stats = predictor.get_data_statistics()
            model_stats = predictor.get_model_statistics()
            
            backup_info = {
                'timestamp': timestamp,
                'total_system_patients': data_stats.get('total_patients', 0),
                'total_all_patients': data_stats.get('total_all_patients', 0),
                'prediction_records': len(predictor.patient_history),
                'models_trained': list(predictor.ml_models.keys()),
                'best_model': model_stats.get('best_model', 'N/A'),
                'best_accuracy': model_stats.get('best_accuracy', 0),
                'system_version': '2.3.1'
            }
            
            with open(f'{backup_dir}/backup_info.json', 'w', encoding='utf-8') as f:
                json.dump(backup_info, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Backup created successfully at: {backup_dir}")
            print(f"📊 Backup Information:")
            print(f"   Date: {backup_info['timestamp']}")
            print(f"   Total Patients: {backup_info['total_all_patients']}")
            print(f"   Prediction Records: {backup_info['prediction_records']}")
            print(f"   Best Model: {backup_info['best_model']} ({backup_info['best_accuracy']:.1%})")
            
            input("\nPress Enter to continue...")
            run_system()
            
        except Exception as e:
            print(f"❌ Backup failed: {e}")
            input("\nPress Enter to continue...")
            run_system()
    
    elif choice == '5':
        print("\n🔄 Restoring system from backup...")
        try:
            import shutil
            import json
            
            # List available backups
            if not os.path.exists('backups'):
                print("❌ No backups found!")
                input("\nPress Enter to continue...")
                run_system()
                return
            
            backups = [d for d in os.listdir('backups') if d.startswith('backup_')]
            
            if not backups:
                print("❌ No backups found!")
                input("\nPress Enter to continue...")
                run_system()
                return
            
            print("\nAvailable backups:")
            for i, backup in enumerate(sorted(backups, reverse=True)[:10], 1):  # Show last 10 backups
                print(f"{i}. {backup}")
            
            try:
                backup_choice = int(input("\nSelect backup to restore (number): ")) - 1
            except ValueError:
                print("❌ Invalid input!")
                input("\nPress Enter to continue...")
                run_system()
                return
            
            if 0 <= backup_choice < len(backups):
                backup_path = f"backups/{backups[backup_choice]}"
                
                # Read backup information
                try:
                    with open(f'{backup_path}/backup_info.json', 'r', encoding='utf-8') as f:
                        backup_info = json.load(f)
                except:
                    backup_info = {'timestamp': 'Unknown'}
                
                print(f"\n📋 Backup Information:")
                print(f"   Date: {backup_info.get('timestamp', 'Unknown')}")
                print(f"   Total Patients: {backup_info.get('total_all_patients', 'Unknown')}")
                print(f"   Prediction Records: {backup_info.get('prediction_records', 'Unknown')}")
                print(f"   Best Model: {backup_info.get('best_model', 'Unknown')}")
                print(f"   Accuracy: {backup_info.get('best_accuracy', 0):.1%}")
                
                confirm = input("\nAre you sure you want to restore this backup? (yes/no): ")
                
                if confirm.lower() == 'yes' or confirm.lower() == 'y':
                    # Restore data
                    if os.path.exists(f'{backup_path}/data'):
                        if os.path.exists('data'):
                            shutil.rmtree('data')
                        shutil.copytree(f'{backup_path}/data', 'data')
                    
                    # Restore models
                    if os.path.exists(f'{backup_path}/models'):
                        if os.path.exists('models'):
                            shutil.rmtree('models')
                        shutil.copytree(f'{backup_path}/models', 'models')
                    
                    print("✅ Restore completed successfully!")
                else:
                    print("❌ Restore cancelled.")
            
            input("\nPress Enter to continue...")
            run_system()
            
        except Exception as e:
            print(f"❌ Restore failed: {e}")
            input("\nPress Enter to continue...")
            run_system()
    
    elif choice == '6':
        print("\n📊 System Statistics")
        print("="*60)
        
        try:
            from core.ai_pipeline import HeartDiseasePredictor
            
            predictor = HeartDiseasePredictor()
            data_stats = predictor.get_data_statistics()
            model_stats = predictor.get_model_statistics()
            recent_stats = predictor.get_patient_statistics(100)
            
            print(f"\n📁 Data Statistics:")
            print(f"   Total System Patients: {data_stats.get('total_patients', 0)}")
            print(f"   Total All Patients (System + History): {data_stats.get('total_all_patients', 0)}")
            print(f"   Training Data: {data_stats.get('training_samples', 0)} (70%)")
            print(f"   Testing Data: {data_stats.get('testing_samples', 0)} (20%)")
            print(f"   Validation Data: {data_stats.get('validation_samples', 0)} (10%)")
            print(f"   Positive Cases: {data_stats.get('positive_cases', 0)} ({data_stats.get('positive_percentage', 0):.1f}%)")
            print(f"   Features: {data_stats.get('features_count', 0)}")
            print(f"   Prediction Records: {data_stats.get('historical_records', 0)}")
            print(f"   Data Quality: {data_stats.get('data_quality', 'Unknown')}")
            
            print(f"\n👥 Recent System Patients (Last 100):")
            print(f"   Healthy: {recent_stats.get('healthy_count', 0)}")
            print(f"   Sick: {recent_stats.get('sick_count', 0)} ({recent_stats.get('sick_percentage', 0):.1f}%)")
            print(f"   High Risk: {recent_stats.get('high_risk_count', 0)}")
            print(f"   Training: {recent_stats.get('training_count', 0)}")
            print(f"   Testing: {recent_stats.get('testing_count', 0)}")
            print(f"   Validation: {recent_stats.get('validation_count', 0)}")
            print(f"   Average Age: {recent_stats.get('avg_age', 0):.1f}")
            
            print(f"\n🤖 Model Statistics:")
            print(f"   Trained Models: {', '.join(model_stats.get('models_trained', []))}")
            print(f"   Best Model: {model_stats.get('best_model', 'None')}")
            print(f"   Best Accuracy: {model_stats.get('best_accuracy', 0):.4f}")
            print(f"   Average Accuracy: {model_stats.get('avg_accuracy', 0):.4f}")
            print(f"   Model Status: {model_stats.get('model_status', 'Unknown')}")
            
            # Show accuracy status
            best_acc = model_stats.get('best_accuracy', 0)
            if best_acc >= 0.9:
                print(f"\n✅ System achieved target accuracy of ≥90%!")
            elif best_acc >= 0.85:
                print(f"\n⚠️  System close to target accuracy ({best_acc:.1%})")
            else:
                print(f"\n❌ System needs improvement. Current accuracy: {best_acc:.1%}")
            
            print(f"\n🔄 Last Updated: {data_stats.get('last_updated', 'Unknown')}")
            
            print("\n" + "="*60)
            
            input("\nPress Enter to continue...")
            run_system()
            
        except Exception as e:
            print(f"❌ Error getting statistics: {e}")
            input("\nPress Enter to continue...")
            run_system()
    
    elif choice == '7':
        print("\n👋 Goodbye!")
        sys.exit(0)
    
    else:
        print("\n❌ Invalid choice. Please try again.")
        run_system()

if __name__ == "__main__":
    # Check required packages
    try:
        import streamlit
        import pandas
        import numpy
        import sklearn
        import plotly
        import joblib
        import matplotlib
        import seaborn
        from streamlit_option_menu import option_menu
        import openpyxl
        print("✅ All required packages are installed!")
    except ImportError as e:
        print(f"⚠️ Missing package: {e}")
        print("\nPlease install required packages:")
        print("pip install streamlit pandas numpy scikit-learn plotly joblib matplotlib seaborn streamlit-option-menu openpyxl")
        install = input("\nDo you want to install missing packages? (yes/no): ")
        
        if install.lower() == 'yes' or install.lower() == 'y':
            import subprocess
            subprocess.run([sys.executable, "-m", "pip", "install", 
                          "streamlit", "pandas", "numpy", "scikit-learn", 
                          "plotly", "joblib", "matplotlib", "seaborn", 
                          "streamlit-option-menu", "openpyxl"])
    
    # Create necessary folders
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('backups', exist_ok=True)
    
    run_system()