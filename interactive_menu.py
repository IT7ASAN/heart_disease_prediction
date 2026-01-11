#!/usr/bin/env python3
"""
════════════════════════════════════════════════════════════════════════════════
  Heart Disease Prediction System - Interactive Menu / نظام التنبؤ بأمراض القلب
════════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import subprocess
from pathlib import Path
from typing import Optional

# Color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_header():
    """Print system header"""
    header = f"""
{Colors.BOLD}{Colors.BLUE}╔════════════════════════════════════════════════════════════════════════════════╗{Colors.ENDC}
{Colors.BOLD}{Colors.BLUE}║                  Heart Disease Prediction AI System                            ║{Colors.ENDC}
{Colors.BOLD}{Colors.BLUE}║                   نظام التنبؤ بأمراض القلب                                    ║{Colors.ENDC}
{Colors.BOLD}{Colors.BLUE}╚════════════════════════════════════════════════════════════════════════════════╝{Colors.ENDC}
    """
    print(header)

def print_menu():
    """Print interactive menu"""
    menu = f"""
{Colors.BOLD}{Colors.CYAN}Select an option / اختر خياراً:{Colors.ENDC}

  {Colors.GREEN}1.{Colors.ENDC} Train Models / تدريب النماذج
  {Colors.GREEN}2.{Colors.ENDC} Test System / اختبار النظام
  {Colors.GREEN}3.{Colors.ENDC} Run Web Application / تشغيل تطبيق الويب
  {Colors.GREEN}4.{Colors.ENDC} Test Predictions / اختبار التنبؤات
  {Colors.GREEN}5.{Colors.ENDC} Test Clinical Score / اختبار التقييم الطبي
  {Colors.GREEN}6.{Colors.ENDC} Debug Features / فحص الميزات
  {Colors.GREEN}7.{Colors.ENDC} Install/Update Requirements / تثبيت/تحديث المتطلبات
  {Colors.GREEN}8.{Colors.ENDC} Show System Info / عرض معلومات النظام
  {Colors.GREEN}9.{Colors.ENDC} Exit / خروج

    """
    print(menu)

def print_info(message: str):
    """Print info message"""
    print(f"{Colors.BLUE}[INFO]{Colors.ENDC} {message}")

def print_success(message: str):
    """Print success message"""
    print(f"{Colors.GREEN}[OK]{Colors.ENDC}   {message}")

def print_error(message: str):
    """Print error message"""
    print(f"{Colors.RED}[ERR]{Colors.ENDC}  {message}")

def print_warning(message: str):
    """Print warning message"""
    print(f"{Colors.YELLOW}[WARN]{Colors.ENDC} {message}")

def check_python() -> bool:
    """Check if Python is available"""
    try:
        result = subprocess.run(['python', '--version'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            version = result.stdout.strip()
            print_success(f"Python found: {version}")
            return True
    except Exception as e:
        print_error(f"Python check failed: {e}")
    return False

def setup_venv():
    """Setup virtual environment"""
    venv_path = Path('.venv')
    if not venv_path.exists():
        print_warning("Virtual environment not found. Creating...")
        try:
            subprocess.run([sys.executable, '-m', 'venv', '.venv'], 
                         check=True, timeout=60)
            print_success("Virtual environment created")
        except Exception as e:
            print_error(f"Failed to create venv: {e}")
            return False
    else:
        print_success("Virtual environment found")
    return True

def run_command(command: list, description: str, show_output: bool = True):
    """Run a command and show output"""
    print_info(f"{description}...")
    print(f"{Colors.YELLOW}{'=' * 80}{Colors.ENDC}")
    print()
    
    try:
        if show_output:
            result = subprocess.run(command, check=False)
        else:
            result = subprocess.run(command, capture_output=True, 
                                  text=True, check=False)
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr)
        
        print()
        print(f"{Colors.YELLOW}{'=' * 80}{Colors.ENDC}")
        
        if result.returncode == 0:
            print_success(f"{description} completed successfully!")
        else:
            print_error(f"{description} exited with code {result.returncode}")
            
        return result.returncode == 0
    except Exception as e:
        print_error(f"Failed to run command: {e}")
        return False

def show_system_info():
    """Show system information"""
    import platform
    
    print_info("System Information / معلومات النظام:")
    print()
    print(f"  OS / نظام التشغيل: {platform.system()} {platform.release()}")
    print(f"  Python / بايثون: {platform.python_version()}")
    print(f"  Architecture / البنية: {platform.machine()}")
    print()
    
    # Check if models exist
    models_dir = Path('models')
    if models_dir.exists():
        model_files = list(models_dir.glob('*.pkl'))
        print(f"  📁 Models / النماذج: {len(model_files)} files found")
        for f in model_files:
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"     - {f.name} ({size_mb:.2f} MB)")
    else:
        print_warning("  📁 Models directory not found - run training first!")
    
    # Check data
    data_file = Path('data/patients.csv')
    if data_file.exists():
        size_mb = data_file.stat().st_size / (1024 * 1024)
        print(f"  📊 Data / البيانات: {data_file.name} ({size_mb:.2f} MB)")
    
    print()

def main():
    """Main menu loop"""
    # Change to script directory
    os.chdir(Path(__file__).parent)
    
    # Check Python
    if not check_python():
        print_error("Python is required to run this system!")
        sys.exit(1)
    
    print_header()
    
    # Setup venv
    if not setup_venv():
        print_error("Failed to setup virtual environment")
        sys.exit(1)
    
    print()
    
    # Main loop
    while True:
        try:
            print_menu()
            choice = input(f"{Colors.BOLD}Enter your choice (1-9): {Colors.ENDC}").strip()
            print()
            
            if choice == '1':
                # Train models
                run_command(
                    [sys.executable, 'train_models.py'],
                    "Training Models / تدريب النماذج"
                )
            
            elif choice == '2':
                # Test system
                run_command(
                    [sys.executable, 'test_system.py'],
                    "Testing System / اختبار النظام"
                )
            
            elif choice == '3':
                # Web app
                print_info("Starting Web Application / تشغيل تطبيق الويب")
                print_info("Browser will open at: http://localhost:8501")
                print()
                run_command(
                    [sys.executable, '-m', 'streamlit', 'run', 'ui/app.py'],
                    "Web Application",
                    show_output=True
                )
            
            elif choice == '4':
                # Test predictions
                run_command(
                    [sys.executable, 'test_predictions.py'],
                    "Testing Predictions / اختبار التنبؤات"
                )
            
            elif choice == '5':
                # Test clinical
                run_command(
                    [sys.executable, 'test_clinical_score.py'],
                    "Testing Clinical Score / اختبار التقييم الطبي"
                )
            
            elif choice == '6':
                # Debug features
                run_command(
                    [sys.executable, 'debug_features.py'],
                    "Debugging Features / فحص الميزات"
                )
            
            elif choice == '7':
                # Install requirements
                print_info("Installing/Updating Requirements...")
                run_command(
                    [sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'],
                    "Upgrading pip"
                )
                run_command(
                    [sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'],
                    "Installing Requirements / تثبيت المتطلبات"
                )
            
            elif choice == '8':
                # System info
                show_system_info()
                input(f"{Colors.BOLD}Press Enter to continue...{Colors.ENDC}")
            
            elif choice == '9':
                # Exit
                print_info("Exiting... وداعاً")
                print_success("Goodbye! باي!")
                sys.exit(0)
            
            else:
                print_error("Invalid choice. Please try again.")
            
            print()
            input(f"{Colors.BOLD}Press Enter to continue...{Colors.ENDC}")
            
        except KeyboardInterrupt:
            print()
            print_info("Exiting...")
            sys.exit(0)
        except Exception as e:
            print_error(f"An error occurred: {e}")
            print()

if __name__ == '__main__':
    main()
