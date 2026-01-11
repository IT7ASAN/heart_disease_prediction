# 📚 دليل تنفيذ نظام التنبؤ بأمراض القلب

## Heart Disease Prediction System - Complete Execution Guide

---

## 🎯 طرق التشغيل المختلفة

لديك 4 طرق سهلة لتشغيل النظام:

### ✅ الطريقة 1: نقر مزدوج على ملف Batch (الأسهل للمبتدئين)

```
انقر مزدوجاً على: RUN_SYSTEM.bat
```

**المميزات:**
- لا تحتاج لفتح Terminal
- قائمة تفاعلية بسيطة
- تلقائي تماماً

**الخطوات:**
1. حدد رقم الخيار (1-8)
2. اضغط Enter
3. اجلس واستمتع! 🎬

---

### ✅ الطريقة 2: استخدام PowerShell (قوية ومرنة)

```powershell
# افتح PowerShell كمسؤول وشغل:
powershell -ExecutionPolicy Bypass -File run.ps1

# أو لتشغيل أمر محدد:
powershell -ExecutionPolicy Bypass -File run.ps1 -Command train
powershell -ExecutionPolicy Bypass -File run.ps1 -Command app
powershell -ExecutionPolicy Bypass -File run.ps1 -Command test
```

**الأوامر المتاحة:**
- `train` - تدريب النماذج
- `test` - اختبار النظام
- `app` - تشغيل تطبيق الويب
- `test-pred` - اختبار التنبؤات
- `test-clinical` - اختبار التقييم الطبي
- `debug` - فحص النظام
- `install` - تثبيت المتطلبات
- `all` - تثبيت + تدريب + اختبار

---

### ✅ الطريقة 3: استخدام Python الإنترإكتيف

```bash
# شغل البرنامج التفاعلي:
python interactive_menu.py
```

**المميزات:**
- واجهة ملونة جميلة
- معلومات النظام في الوقت الفعلي
- رسائل خطأ واضحة

---

### ✅ الطريقة 4: أوامر يدوية (للمتقدمين)

```bash
# تفعيل البيئة الافتراضية
.venv\Scripts\activate.bat

# ثم شغل أي أمر:
python train_models.py          # تدريب
python test_system.py           # اختبار
streamlit run ui/app.py         # تطبيق الويب
python test_predictions.py      # تنبؤات
python test_clinical_score.py   # تقييم طبي
python debug_features.py        # فحص
```

---

## 📊 الأوامر الأساسية

### 1️⃣ تدريب النماذج

```bash
python train_models.py
```

**ماذا يحدث:**
- يحمل 5000 سجل مريض من `data/patients.csv`
- يدرب 4 نماذج ML:
  - Logistic Regression (97.10%)
  - Random Forest (97.40%) ⭐ الأفضل
  - Gradient Boosting (97.30%)
  - XGBoost (96.90%)
- يحفظ النماذج في `models/` directory
- يعرض النتائج والمقاييس

**الوقت المتوقع:** 70-80 ثانية

**الملفات المُنتجة:**
```
models/
├── logistic_regression_model.pkl
├── random_forest_model.pkl
├── gradient_boosting_model.pkl
├── xgboost_model.pkl
└── scaler.pkl
```

**النتيجة المتوقعة:**
```
✅ Training completed successfully
📊 Random Forest: 97.40% accuracy (BEST)
📁 All models saved to models/ directory
```

---

### 2️⃣ اختبار النظام

```bash
python test_system.py
```

**ماذا يحدث:**
- يختبر 3 حالات مريض مختلفة:
  1. **Low Risk** - مريض سليم
  2. **Medium Risk** - مريض معرض للخطر
  3. **High Risk** - مريض في خطر حقيقي
- يعرض التنبؤ من كل 4 نماذج
- يحسب درجة المخاطر الطبية
- يعرض التوصيات

**الوقت المتوقع:** 5-10 ثواني

**النتيجة المتوقعة:**
```
╔════════════════════════════════════════════╗
║ TEST CASE 1: LOW RISK PATIENT             ║
╚════════════════════════════════════════════╝

Patient Profile:
  Age: 30, BP: 120/80, Cholesterol: 180
  Heart Rate: 70, Blood Sugar: 100

Predictions:
  Logistic Regression: HEALTHY (8.5%)
  Random Forest:       HEALTHY (5.2%)
  Gradient Boosting:   HEALTHY (7.1%)
  XGBoost:            HEALTHY (6.8%)
  
Final Prediction: HEALTHY ✅
Confidence: 6.9%
Risk Level: 🟢 VERY LOW RISK
```

---

### 3️⃣ تشغيل تطبيق الويب

```bash
streamlit run ui/app.py
```

**ماذا يحدث:**
- يشغل خادم محلي على http://localhost:8501
- يفتح المتصفح تلقائياً
- يعرض واجهة جميلة لإدخال البيانات

**كيفية الاستخدام:**
1. امسح تطبيق Streamlit الذي يفتح
2. ادخل بيانات المريض (11 حقل)
3. اضغط "Predict" أو "تنبؤ"
4. اعرض النتائج والتوصيات
5. صدر النتائج كـ CSV إذا أردت

**المميزات:**
- 📋 نموذج إدخال بـ 11 حقل
- 📊 3 تبويبات للنتائج (Prediction, Risk Factors, Recommendations)
- 🤖 مقارنة من 4 نماذج
- 🎨 واجهة ملونة وسهلة الاستخدام
- 🇸🇦 عربي وإنجليزي
- 💾 تصدير النتائج

**للإيقاف:** اضغط `Ctrl+C` في Terminal

---

### 4️⃣ اختبار التنبؤات

```bash
python test_predictions.py
```

يختبر 4 حالات مريض مختلفة مع عرض مفصل للتنبؤات.

---

### 5️⃣ اختبار التقييم الطبي

```bash
python test_clinical_score.py
```

يقارن بين التقييم الطبي والتنبؤات من ML.

---

## 🚀 سير العمل الكامل (من البداية)

```bash
# 1. انتقل إلى مجلد المشروع
cd C:\Users\User\Desktop\heart_disease_prediction

# 2. تفعيل البيئة الافتراضية (مرة واحدة فقط)
.venv\Scripts\activate.bat

# 3. تثبيت المتطلبات (مرة واحدة فقط)
pip install -r requirements.txt

# 4. تدريب النماذج
python train_models.py
# ⏱️ انتظر 70-80 ثانية...

# 5. اختبر النظام
python test_system.py
# ✅ تحقق من النتائج

# 6. شغل تطبيق الويب
streamlit run ui/app.py

# 7. افتح المتصفح وادخل البيانات
# http://localhost:8501
```

**الوقت الإجمالي:** ~5 دقائق

---

## 📈 نتائج التدريب المتوقعة

### نموذج Random Forest (الأفضل)

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            Random Forest Results
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Test Accuracy: 97.40%
Precision: 97.31%
Recall: 96.88%
F1-Score: 0.9709
AUC-ROC: 0.9751

Cross-Validation (5-fold):
  Mean: 96.33% ± 1.12%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### جميع النماذج

| النموذج | CV | Test | Precision | Recall | AUC |
|---------|-----|------|-----------|--------|-----|
| LR | 96.33% | 97.10% | 97.29% | 96.21% | 0.9790 |
| **RF** | **96.33%** | **97.40%** | **97.31%** | **96.88%** | **0.9751** |
| GB | 96.13% | 97.30% | 97.52% | 96.43% | 0.9780 |
| XGB | 95.97% | 96.90% | 96.64% | 96.43% | 0.9778 |

---

## 🧪 عينة من النتائج

### حالة 1: مريض سليم

```
Patient: Ali Ahmed, Age 30

Data:
  BP: 120/80, Cholesterol: 180
  Heart Rate: 70, Blood Sugar: 100
  No chest pain, no angina

Result: ✅ HEALTHY
Probability: 6.9%
Risk Level: 🟢 VERY LOW RISK
```

### حالة 2: مريض في خطر

```
Patient: Fatima Hassan, Age 65

Data:
  BP: 165/95, Cholesterol: 290
  Heart Rate: 95, Blood Sugar: 140
  Chest pain (type 2), Exercise angina

Result: ⚠️ SICK (LIKELY)
Probability: 98.53%
Risk Level: 🔴 VERY HIGH RISK
Medical Score: 32/36 points
```

---

## 🔧 استكشاف الأخطاء

### الخطأ: "Python not found"

```bash
# الحل:
1. قم بتثبيت Python من https://python.org
2. تأكد من تحديد "Add Python to PATH"
3. أعد تشغيل الحاسوب
4. تحقق: python --version
```

### الخطأ: "Module not found"

```bash
# الحل:
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### الخطأ: "Port 8501 already in use"

```bash
# الحل:
streamlit run ui/app.py --server.port=8502
```

### الخطأ: "Models not found"

```bash
# الحل:
python train_models.py  # أعد التدريب
```

---

## 📁 ملفات التنفيذ

| الملف | الوصف | طريقة الاستخدام |
|------|-------|-----------------|
| `RUN_SYSTEM.bat` | قائمة تفاعلية (Windows) | نقر مزدوج |
| `run.ps1` | سكريبت PowerShell | `powershell run.ps1` |
| `interactive_menu.py` | قائمة Python الملونة | `python interactive_menu.py` |
| `train_models.py` | تدريب النماذج | `python train_models.py` |
| `test_system.py` | اختبار النظام | `python test_system.py` |
| `test_predictions.py` | اختبار التنبؤات | `python test_predictions.py` |
| `test_clinical_score.py` | اختبار التقييم | `python test_clinical_score.py` |
| `debug_features.py` | فحص النظام | `python debug_features.py` |

---

## 🎯 ملخص سريع

```
للبدء السريع:

1. نقر مزدوج على: RUN_SYSTEM.bat
   أو
   python interactive_menu.py

2. اختر: 1 (Train Models)
   انتظر 70 ثانية...

3. اختر: 3 (Run Web App)
   افتح http://localhost:8501
   ادخل بيانات المريض
   اضغط Predict
```

---

## ✅ التحقق من النجاح

بعد التدريب يجب أن ترى:
```
✅ Training completed successfully
✅ All 4 models trained and saved
✅ Random Forest: 97.40% accuracy
✅ Models available in models/ directory
```

بعد الاختبار يجب أن ترى:
```
✅ Test case 1 completed
✅ Test case 2 completed
✅ Test case 3 completed
✅ All predictions successful
```

عند تشغيل التطبيق يجب أن ترى:
```
✅ Streamlit app started
✅ Browser opened at http://localhost:8501
✅ Web interface is interactive
✅ Predictions working correctly
```

---

## 📞 هل تحتاج مساعدة؟

- اقرأ ملف `QUICK_START.md` للبدء السريع
- اقرأ ملف `EXECUTION_GUIDE.txt` للتفاصيل
- اقرأ ملف `README.md` للتوثيق الكامل

---

**آخر تحديث:** 8 يناير 2026

**الحالة:** ✅ النظام جاهز للاستخدام الفوري!
