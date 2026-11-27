# 🚨 Mobile App Early Warning & Competitor Intelligence

تطبيق Streamlit يبحث عن تطبيقات Google Play مباشرة، يسحب المراجعات الحية، يدرّب LogisticRegression و RandomForest ويعتمد الأعلى Recall، ثم يعرض لوحة مقارنة وفرزًا لحظيًا وتقريرًا تنفيذيًا بواسطة Gemini 2.5 Flash.

## هيكلة المستودع
```
app.py
requirements.txt
README.md
PROPOSAL.md
.gitignore
.streamlit/secrets.toml.example
```

## التشغيل محليًا
```bash
pip install -r requirements.txt
# اختياري (للتقرير بـ Gemini):
#   Windows PowerShell:  $env:GEMINI_API_KEY="your_key"
#   أو أنشئ .streamlit/secrets.toml من الملف المثال
streamlit run app.py
```

## النشر على Streamlit Community Cloud
1. ارفع المجلد إلى GitHub (دون secrets.toml).
2. share.streamlit.io ← New app ← اختر المستودع و app.py.
3. Advanced settings ← Secrets ← أضف: `GEMINI_API_KEY = "..."`

## ملاحظات
- بدون مفتاح Gemini يعمل التطبيق ويولّد تقريرًا محليًا بديلًا.
- المتغير المستهدف: critical_is = 1 إذا كان التقييم ≤ 2 نجمة.
- النموذج الفائز يُختار بالأعلى Recall (ثم Accuracy عند التعادل).
