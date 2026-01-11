# ============================================================================
# Heart Disease Prediction AI System - PowerShell Script
# نظام التنبؤ بأمراض القلب - سكريبت PowerShell
# ============================================================================

param(
    [ValidateSet('train', 'test', 'app', 'test-pred', 'test-clinical', 'debug', 'install', 'all')]
    [string]$Command = 'menu'
)

$ErrorActionPreference = 'Stop'
$ScriptPath = Split-Path -Parent -Path $MyInvocation.MyCommand.Definition
Set-Location $ScriptPath

# Colors for output
$Colors = @{
    'Green'  = [ConsoleColor]::Green
    'Yellow' = [ConsoleColor]::Yellow
    'Red'    = [ConsoleColor]::Red
    'Blue'   = [ConsoleColor]::Cyan
    'Reset'  = [ConsoleColor]::White
}

function Write-Title {
    param([string]$Text)
    Write-Host "`n" -NoNewline
    Write-Host ("=" * 76) -ForegroundColor $Colors['Blue']
    Write-Host "  $Text" -ForegroundColor $Colors['Blue']
    Write-Host ("=" * 76) -ForegroundColor $Colors['Blue']
    Write-Host "`n" -NoNewline
}

function Write-Info {
    param([string]$Text)
    Write-Host "[INFO] $Text" -ForegroundColor $Colors['Blue']
}

function Write-Success {
    param([string]$Text)
    Write-Host "[OK]   $Text" -ForegroundColor $Colors['Green']
}

function Write-Warning {
    param([string]$Text)
    Write-Host "[WARN] $Text" -ForegroundColor $Colors['Yellow']
}

function Write-Error-Custom {
    param([string]$Text)
    Write-Host "[ERR]  $Text" -ForegroundColor $Colors['Red']
}

# Check Python
function Check-Python {
    try {
        $null = python --version 2>&1
        Write-Success "Python found"
        return $true
    }
    catch {
        Write-Error-Custom "Python not found. Please install Python 3.8+"
        return $false
    }
}

# Setup virtual environment
function Setup-VEnv {
    if (-not (Test-Path '.venv')) {
        Write-Warning "Virtual environment not found. Creating..."
        python -m venv .venv
        Write-Success "Virtual environment created"
    }
    
    # Activate venv
    & .\.venv\Scripts\Activate.ps1
    Write-Success "Virtual environment activated"
}

# Train models
function Invoke-Training {
    Write-Title "Train Models / تدريب النماذج"
    Write-Info "Starting training with 5000 patient records..."
    Write-Info "جاري التدريب على 5000 سجل مريض..."
    Write-Host "`n"
    
    python train_models.py
    Write-Success "Training completed!"
}

# Test system
function Invoke-Test {
    Write-Title "Test System / اختبار النظام"
    Write-Host "`n"
    python test_system.py
}

# Run web app
function Invoke-WebApp {
    Write-Title "Web Application / تطبيق الويب"
    Write-Info "Starting Streamlit application..."
    Write-Info "الرابط: http://localhost:8501"
    Write-Host "`n"
    
    Start-Sleep -Milliseconds 500
    Start-Process "http://localhost:8501"
    
    python -m streamlit run ui\app.py
}

# Test predictions
function Invoke-TestPredictions {
    Write-Title "Test Predictions / اختبار التنبؤات"
    Write-Info "Testing with 4 patient cases..."
    Write-Host "`n"
    python test_predictions.py
}

# Test clinical score
function Invoke-TestClinical {
    Write-Title "Clinical Score Test / اختبار التقييم الطبي"
    Write-Info "Comparing medical assessment vs ML predictions..."
    Write-Host "`n"
    python test_clinical_score.py
}

# Debug features
function Invoke-Debug {
    Write-Title "Debug Features / فحص الميزات"
    Write-Info "Checking system configuration..."
    Write-Host "`n"
    python debug_features.py
}

# Install requirements
function Invoke-Install {
    Write-Title "Install Requirements / تثبيت المتطلبات"
    Write-Info "Upgrading pip..."
    python -m pip install --upgrade pip
    
    Write-Info "Installing requirements..."
    pip install -r requirements.txt
    Write-Success "Requirements installed!"
}

# Menu
function Show-Menu {
    Write-Title "Heart Disease Prediction AI System / نظام التنبؤ بأمراض القلب"
    
    Write-Host "Select an option / اختر خياراً:`n"
    Write-Host "  1. Train Models / تدريب النماذج"
    Write-Host "  2. Test System / اختبار النظام"
    Write-Host "  3. Run Web Application / تشغيل تطبيق الويب"
    Write-Host "  4. Test Predictions / اختبار التنبؤات"
    Write-Host "  5. Test Clinical Score / اختبار التقييم الطبي"
    Write-Host "  6. Debug Features / فحص الميزات"
    Write-Host "  7. Install Requirements / تثبيت المتطلبات"
    Write-Host "  8. Exit / خروج`n"
    
    $choice = Read-Host "Enter your choice (1-8)"
    return $choice
}

# Main execution
if ($Command -eq 'menu') {
    if (-not (Check-Python)) { exit 1 }
    Setup-VEnv
    
    while ($true) {
        $choice = Show-Menu
        
        switch ($choice) {
            '1' { Invoke-Training }
            '2' { Invoke-Test }
            '3' { Invoke-WebApp }
            '4' { Invoke-TestPredictions }
            '5' { Invoke-TestClinical }
            '6' { Invoke-Debug }
            '7' { Invoke-Install }
            '8' { 
                Write-Info "Exiting... باي"
                break 
            }
            default { Write-Warning "Invalid choice. Try again." }
        }
        
        if ($choice -eq '8') { break }
        Write-Host "`nPress Enter to continue..." -ForegroundColor $Colors['Yellow']
        Read-Host | Out-Null
        Clear-Host
    }
} else {
    if (-not (Check-Python)) { exit 1 }
    Setup-VEnv
    
    switch ($Command) {
        'train'        { Invoke-Training }
        'test'         { Invoke-Test }
        'app'          { Invoke-WebApp }
        'test-pred'    { Invoke-TestPredictions }
        'test-clinical'{ Invoke-TestClinical }
        'debug'        { Invoke-Debug }
        'install'      { Invoke-Install }
        'all'          { 
            Invoke-Install
            Invoke-Training
            Invoke-Test
        }
    }
}

Write-Host "`nDone! تم `n" -ForegroundColor $Colors['Green']
