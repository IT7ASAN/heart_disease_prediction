# 🏥 Heart Disease Prediction System

## نظام التنبؤ بأمراض القلب

---

## ⚡ Quick Start / البدء السريع

### الطريقة الأسهل (Windows):

```batch
# ببساطة نقر مزدوج على الملف:
RUN_SYSTEM.bat
```

ثم اختر من القائمة:
- `1` لتدريب النماذج
- `2` لاختبار النظام
- `3` لتشغيل تطبيق الويب

---

## 📋 All Commands / جميع الأوامر

### 1. تفعيل البيئة الافتراضية (مرة واحدة)
```bash
.venv\Scripts\activate.bat
```

### 2. تثبيت المتطلبات (مرة واحدة)
```bash
pip install -r requirements.txt
```

### 3. تدريب النماذج
```bash
python train_models.py
```
**النتيجة المتوقعة**: 97.40% دقة (Random Forest)
**الوقت**: 70-80 ثانية

### 4. اختبار النظام
```bash
python test_system.py
```
يختبر 3 حالات مريض مختلفة

### 5. تشغيل تطبيق الويب
```bash
streamlit run ui\app.py
```
سيفتح تلقائياً على: http://localhost:8501

---

## 🎯 سير العمل الكامل (من الصفر)

```bash
# 1. الذهاب إلى مجلد المشروع
cd C:\Users\User\Desktop\heart_disease_prediction

# 2. تفعيل البيئة الافتراضية
.venv\Scripts\activate.bat

# 3. تثبيت المتطلبات
pip install -r requirements.txt

# 4. تدريب النماذج
python train_models.py

# 5. اختبار النظام
python test_system.py

# 6. تشغيل التطبيق
streamlit run ui\app.py

# 7. فتح المتصفح على http://localhost:8501
# أدخل بيانات المريض واحصل على التنبؤ!
```

---

## 📊 نتائج النماذج

| النموذج | الدقة | AUC-ROC | الوقت |
|---------|-------|---------|-------|
| Logistic Regression | 97.10% | 0.9790 | 0.13s |
| **Random Forest** | **97.40%** ⭐ | **0.9751** | 13.79s |
| Gradient Boosting | 97.30% | 0.9780 | 1.06s |
| XGBoost | 96.90% | 0.9778 | 5.11s |

---

## 📈 بيانات النظام

- **عدد المرضى**: 5000 سجل
- **الميزات**: 11 معامل سريري
- **تقسيم البيانات**: 60% تدريب / 20% اختبار / 20% تحقق
- **معدل الأمراض**: ~45%

---

## 🧪 ملفات الاختبار

```bash
# اختبار التنبؤات
python test_predictions.py

# اختبار التقييم الطبي
python test_clinical_score.py

# فحص الميزات
python debug_features.py
```

---

## 🌐 واجهة الويب

### المميزات:
✅ إدخال بيانات المريض (11 حقل)
✅ تنبؤات فورية من 4 نماذج
✅ تقييم المخاطر الطبي (36 نقطة)
✅ توصيات طبية
✅ تصدير النتائج (CSV)
✅ واجهة ثنائية اللغة (عربي/إنجليزي)

---

## 🆘 حل المشاكل

**المشكلة**: Python غير مثبت
```bash
# الحل: قم بالتثبيت من python.org
python --version
```

**المشكلة**: الوحدات المفقودة
```bash
# الحل: أعد تثبيت المتطلبات
pip install -r requirements.txt
```

**المشكلة**: الميناء 8501 قيد الاستخدام
```bash
# الحل: استخدم منفذ آخر
streamlit run ui\app.py --server.port=8502
```

---

## 📁 هيكل المشروع

```
heart_disease_prediction/
├── core/
│   ├── ai_pipeline.py          # محرك الذكاء الاصطناعي
│   └── __init__.py
├── ui/
│   └── app.py                  # واجهة الويب (Streamlit)
├── data/
│   ├── patients.csv            # بيانات المريض
│   └── patient_history.json    # السجل
├── models/                      # نماذج مدربة
│   ├── *.pkl                   # ملفات النماذج
│   └── scaler.pkl              # معايير البيانات
├── train_models.py             # سكريبت التدريب
├── test_system.py              # سكريبت الاختبار
├── test_predictions.py         # اختبار التنبؤات
├── test_clinical_score.py      # اختبار التقييم الطبي
├── debug_features.py           # فحص النظام
├── RUN_SYSTEM.bat              # تطبيق Windows
├── run.ps1                      # PowerShell script
├── EXECUTION_GUIDE.txt         # هذا الدليل التفصيلي
├── requirements.txt            # المتطلبات
├── README.md                   # (هذا الملف)
└── .venv/                      # البيئة الافتراضية
```

---

## 🔧 المتطلبات

- **Python** 3.8 أو أحدث
- **scikit-learn** - خوارزميات ML
- **XGBoost** - نماذج متقدمة
- **pandas** - معالجة البيانات
- **Streamlit** - واجهة الويب
- **numpy** - العمليات الحسابية

---

## 📞 معلومات إضافية

### الملفات التفصيلية:
- `EXECUTION_GUIDE.txt` - دليل تفصيلي (نسخة طويلة)
- `UPDATE_COMPLETE.md` - ملخص التحديثات
- `README.md` (الملف الأصلي) - توثيق كامل

### الروابط المفيدة:
- Streamlit: https://streamlit.io/
- scikit-learn: https://scikit-learn.org/
- XGBoost: https://xgboost.readthedocs.io/

---

## ✅ الحالة

- ✅ نماذج مدربة (97.40% دقة)
- ✅ 5000 سجل مريض
- ✅ واجهة ويب كاملة
- ✅ اختبارات شاملة
- ✅ توثيق كامل

**النظام جاهز للاستخدام الفوري!** 🚀

---

## 📝 الترخيص

هذا المشروع تم إنشاؤه بواسطة GitHub Copilot.

---

**آخر تحديث**: 8 يناير 2026

