@echo off
REM ============================================================================
REM Heart Disease Prediction AI System - Execution Script
REM تنفيذ نظام التنبؤ بأمراض القلب
REM ============================================================================

setlocal enabledelayedexpansion

REM Set working directory
cd /d "%~dp0"

REM Color codes
set GREEN=[92m
set YELLOW=[93m
set RED=[91m
set BLUE=[94m
set RESET=[0m

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Check if virtual environment exists
if not exist ".venv" (
    echo [WARNING] Virtual environment not found. Creating...
    python -m venv .venv
    echo [OK] Virtual environment created
)

REM Activate virtual environment
call .venv\Scripts\activate.bat

:MENU
cls
echo.
echo ============================================================================
echo    Heart Disease Prediction AI System
echo    نظام التنبؤ بأمراض القلب
echo ============================================================================
echo.
echo Select an option / اختر خياراً:
echo.
echo 1. Train Models / تدريب النماذج
echo 2. Test System / اختبار النظام
echo 3. Run Web Application / تشغيل تطبيق الويب
echo 4. Test Predictions / اختبار التنبؤات
echo 5. Test Clinical Score / اختبار التقييم الطبي
echo 6. Debug Features / فحص الميزات
echo 7. Install Requirements / تثبيت المتطلبات
echo 8. Exit / خروج
echo.

set /p CHOICE="Enter your choice (1-8): "

if "%CHOICE%"=="1" goto TRAIN
if "%CHOICE%"=="2" goto TEST
if "%CHOICE%"=="3" goto WEBAPP
if "%CHOICE%"=="4" goto TEST_PRED
if "%CHOICE%"=="5" goto TEST_CLINICAL
if "%CHOICE%"=="6" goto DEBUG
if "%CHOICE%"=="7" goto INSTALL
if "%CHOICE%"=="8" goto EXIT
echo Invalid choice. Try again.
pause
goto MENU

REM ============================================================================
REM Option 1: Train Models
REM ============================================================================
:TRAIN
cls
echo.
echo [INFO] تدريب النماذج - Training Models...
echo.
echo Starting training with 5000 patient records
echo جاري التدريب على 5000 سجل مريض
echo.
python train_models.py
echo.
echo [OK] Training completed! تم التدريب بنجاح
pause
goto MENU

REM ============================================================================
REM Option 2: Test System
REM ============================================================================
:TEST
cls
echo.
echo [INFO] اختبار النظام - Testing System...
echo.
python test_system.py
echo.
pause
goto MENU

REM ============================================================================
REM Option 3: Run Web Application
REM ============================================================================
:WEBAPP
cls
echo.
echo [INFO] تشغيل التطبيق - Starting Web Application...
echo.
echo Opening browser at: http://localhost:8501
echo الرابط: http://localhost:8501
echo.
timeout /t 2 /nobreak
start http://localhost:8501
python -m streamlit run ui\app.py
goto MENU

REM ============================================================================
REM Option 4: Test Predictions
REM ============================================================================
:TEST_PRED
cls
echo.
echo [INFO] اختبار التنبؤات - Testing Predictions...
echo.
echo Testing with 4 patient cases:
echo - Healthy Patient
echo - Mild Risk Patient
echo - High Risk Patient
echo - Borderline Case
echo.
python test_predictions.py
echo.
pause
goto MENU

REM ============================================================================
REM Option 5: Test Clinical Score
REM ============================================================================
:TEST_CLINICAL
cls
echo.
echo [INFO] اختبار التقييم الطبي - Clinical Score Test...
echo.
echo Direct Medical Assessment vs ML Predictions
echo المقارنة بين التقييم الطبي والتنبؤات
echo.
python test_clinical_score.py
echo.
pause
goto MENU

REM ============================================================================
REM Option 6: Debug Features
REM ============================================================================
:DEBUG
cls
echo.
echo [INFO] فحص الميزات - Debug Features...
echo.
echo Checking:
echo - Features used for training
echo - Data preprocessing
echo - Scaling verification
echo.
python debug_features.py
echo.
pause
goto MENU

REM ============================================================================
REM Option 7: Install Requirements
REM ============================================================================
:INSTALL
cls
echo.
echo [INFO] تثبيت المتطلبات - Installing Requirements...
echo.
pip install --upgrade pip
pip install -r requirements.txt
echo.
echo [OK] Requirements installed! تم تثبيت المتطلبات
pause
goto MENU

REM ============================================================================
REM Exit
REM ============================================================================
:EXIT
echo.
echo [INFO] Exiting... وداعاً
echo Goodbye! باي!
pause
exit /b 0
