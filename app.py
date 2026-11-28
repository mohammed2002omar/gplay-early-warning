"""
Final Project - Mobile App Early Warning System & Dynamic Competitor Analysis
File: app.py

Flow (matches the 6 deliverables of the assignment):
1. Live Google Play search + competitor selection          (google-play-scraper: search)
2. Live reviews scraping + feature engineering + target    (google-play-scraper: reviews)
3. Dynamic training: LogisticRegression vs RandomForest    (winner = highest Recall)
4. Competitor dashboard + live triage form (predict_proba)
5. Executive AI report (Gemini 2.5 Flash, offline fallback) + TXT / CSV download
6. Cloud-ready: GEMINI_API_KEY is read from Streamlit Secrets / env (never hard-coded)

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import re

import pandas as pd
import streamlit as st
from google_play_scraper import Sort, reviews, search
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="App Early Warning & Competitor Intelligence", page_icon="🚨", layout="wide")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
CRITICAL_KEYWORDS = [
    # English
    "crash", "bug", "freeze", "frozen", "stuck", "error", "not working", "doesn't work",
    "does not work", "won't open", "login", "log in", "fail", "slow", "lag", "loading",
    "glitch", "broken", "useless", "scam", "refund", "charged", "payment", "uninstall",
    # Arabic
    "كراش", "تعليق", "يعلق", "لا يعمل", "ما يشتغل", "مشكلة", "خطأ", "بطيء", "يفصل",
    "تهنيج", "سيء", "احتيال", "استرجاع", "بعد التحديث",
]
NUM_FEATURES = ["comment_length", "exclamation_count", "thumbs_up", "critical_keywords", "hour"]
RANDOM_STATE = 42


# ----------------------------------------------------------------------------
# Helpers: secrets, scraping, cleaning, feature engineering
# ----------------------------------------------------------------------------
def get_api_key() -> str:
    """Read the Gemini key from Streamlit Secrets, then env var. Never hard-code it."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


@st.cache_data(show_spinner=False, ttl=3600)
def search_apps(query, lang, country, n_hits):
    hits = search(query, lang=lang, country=country, n_hits=n_hits)
    return [
        {
            "appId": h.get("appId"),
            "title": h.get("title"),
            "developer": h.get("developer"),
            "score": h.get("score"),
        }
        for h in hits
    ]


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_reviews(app_id, lang, country, count):
    result, _ = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST, count=count)
    return pd.DataFrame(result)


def clean_text(text) -> str:
    text = "" if pd.isna(text) else str(text)
    text = re.sub(r"http\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def count_critical(text: str) -> int:
    t = text.lower()
    return sum(1 for k in CRITICAL_KEYWORDS if k in t)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Expects columns: app_name, content, thumbs_up, hour. Adds numeric features."""
    out = df.copy()
    out["content"] = out["content"].map(clean_text)
    out["comment_length"] = out["content"].str.len()
    out["exclamation_count"] = out["content"].str.count("!")
    out["critical_keywords"] = out["content"].map(count_critical)
    out["thumbs_up"] = out["thumbs_up"].fillna(0).astype(int)
    return out


def build_dataset(frames):
    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(subset="reviewId").rename(columns={"thumbsUpCount": "thumbs_up"})
    data["hour"] = pd.to_datetime(data["at"]).dt.hour
    data = engineer(data)
    data["critical_is"] = (data["score"] <= 2).astype(int)
    return data


# ----------------------------------------------------------------------------
# Modeling
# ----------------------------------------------------------------------------
def train_and_compare(data: pd.DataFrame):
    X = pd.get_dummies(data[NUM_FEATURES + ["app_name"]], columns=["app_name"], drop_first=True, dtype=int)
    y = data["critical_is"]

    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 5:
        return None, "عدد التقييمات الحرجة (≤ 2 نجمة) أو غير الحرجة قليل جدًا للتدريب. زد عدد المراجعات أو اختر تطبيقات أخرى."

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )

    candidates = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "RandomForest": RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE),
    }

    rows, matrices, fitted = [], {}, {}
    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
        })
        matrices[name] = confusion_matrix(y_test, preds, labels=[0, 1])
        fitted[name] = clf

    table = pd.DataFrame(rows)
    best_name = table.sort_values(["Recall", "Accuracy"], ascending=False).iloc[0]["Model"]
    best_model = fitted[best_name]

    if best_name == "RandomForest":
        imp = pd.Series(best_model.feature_importances_, index=X_train.columns)
    else:
        imp = pd.Series(abs(best_model[-1].coef_[0]), index=X_train.columns)

    return {
        "table": table,
        "matrices": matrices,
        "best_name": best_name,
        "model": best_model,
        "columns": X_train.columns.tolist(),
        "importance": imp.sort_values(ascending=False),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }, None


# ----------------------------------------------------------------------------
# Executive report (Gemini 2.5 Flash + offline fallback)
# ----------------------------------------------------------------------------
def app_summary(data: pd.DataFrame) -> pd.DataFrame:
    s = data.groupby("app_name").agg(
        reviews=("critical_is", "size"),
        avg_rating=("score", "mean"),
        critical_pct=("critical_is", "mean"),
        avg_length=("comment_length", "mean"),
    ).reset_index()
    s["critical_pct"] = s["critical_pct"] * 100
    return s


def top_keywords(data: pd.DataFrame, app: str, n=4):
    crit = data[(data["app_name"] == app) & (data["critical_is"] == 1)]["content"].str.lower()
    counts = {k: int(crit.str.contains(re.escape(k)).sum()) for k in CRITICAL_KEYWORDS}
    return [(k, v) for k, v in sorted(counts.items(), key=lambda x: -x[1]) if v > 0][:n]


def offline_report(data, summary, main_name, results) -> str:
    lines = ["التقرير التنفيذي المقارن (نسخة محلية بدون Gemini)", "=" * 50, ""]
    lines.append(f"التطبيق الأساسي: {main_name}")
    lines.append(f"النموذج المعتمد (الأعلى Recall): {results['best_name']}")
    lines.append("")
    for _, r in summary.iterrows():
        kws = ", ".join(f"{k} ({v})" for k, v in top_keywords(data, r["app_name"])) or "لا توجد كلمات أعطال بارزة"
        lines.append(f"- {r['app_name']}: متوسط التقييم {r['avg_rating']:.2f} | الشكاوى الحرجة {r['critical_pct']:.1f}% | أبرز الكلمات: {kws}")
    lines.append("")
    main_row = summary[summary["app_name"] == main_name]
    if not main_row.empty:
        comp = summary[summary["app_name"] != main_name]
        m = main_row.iloc[0]
        if not comp.empty and m["critical_pct"] > comp["critical_pct"].mean():
            lines.append("⚠️ نسبة الشكاوى الحرجة في تطبيقنا أعلى من متوسط المنافسين — الأولوية لمعالجة الأعطال الأكثر تكرارًا أعلاه.")
        else:
            lines.append("✅ تطبيقنا أفضل أو مساوٍ للمنافسين في الشكاوى الحرجة — حافظ على الاستقرار وركّز على الميزات.")
    lines.append("")
    lines.append("أهم عوامل التنبؤ بالتقييم السلبي: " + ", ".join(results["importance"].head(3).index.tolist()))
    return "\n".join(lines)


def gemini_report(data, summary, main_name, results, api_key) -> str:
    from google import genai

    stats = summary.round(2).to_string(index=False)
    blocks = []
    for app in summary["app_name"]:
        kws = ", ".join(f"{k}({v})" for k, v in top_keywords(data, app))
        samples = data[(data["app_name"] == app) & (data["critical_is"] == 1)].sort_values(
            "thumbs_up", ascending=False
        )["content"].head(6).str.slice(0, 220).tolist()
        blocks.append(f"### {app}\nأبرز كلمات الأعطال: {kws}\nعينات شكاوى حرجة: {samples}")

    prompt = (
        "أنت محلل ذكاء تنافسي لتطبيقات الموبايل. اكتب تقريرًا تنفيذيًا مقارنًا باللغة العربية.\n"
        f"تطبيق شركتنا: {main_name}. باقي التطبيقات منافسون.\n\n"
        f"إحصاءات المقارنة:\n{stats}\n\n"
        f"أهم متغيرات النموذج: {', '.join(results['importance'].head(5).index.tolist())}\n\n"
        + "\n\n".join(blocks)
        + "\n\nالمطلوب بالترتيب: 1) ملخص تنفيذي من 3 أسطر. 2) نقاط الضعف التقنية لكل منافس. "
        "3) نقاط ضعف تطبيقنا. 4) أولويات التطوير لتطبيقنا (5 نقاط مرتبة حسب الأثر). "
        "5) توصية نهائية. اعتمد فقط على البيانات المعطاة."
    )
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return resp.text


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
for key, default in {"pool": {}, "last_hits": [], "data": None, "results": None, "report": None, "main_name": None}.items():
    st.session_state.setdefault(key, default)

# ----------------------------------------------------------------------------
# Header + sidebar
# ----------------------------------------------------------------------------
st.title("🚨 نظام الإنذار المبكر لتطبيقات الموبايل وتحليل المنافسين")
st.markdown("ابحث عن أي تطبيق على Google Play ← اختر المنافسين ← اسحب المراجعات الحية ← درّب النماذج ← احصل على تقرير تنفيذي ذكي.")

st.sidebar.header("⚙️ إعدادات البحث")
lang = st.sidebar.selectbox("لغة المراجعات", ["en", "ar"], index=0)
country = st.sidebar.selectbox("الدولة", ["us", "sa", "ae", "eg", "jo", "ps", "gb"], index=0)
n_hits = st.sidebar.slider("عدد نتائج البحث", 5, 30, 10)
if st.sidebar.button("🗑️ مسح كل شيء وبدء من جديد"):
    st.cache_data.clear()
    for k in ["pool", "last_hits", "data", "results", "report", "main_name"]:
        st.session_state.pop(k, None)
    st.rerun()
st.sidebar.caption("🔑 مفتاح Gemini: " + ("موجود ✅" if get_api_key() else "غير موجود (سيُستخدم التقرير المحلي)"))

# ----------------------------------------------------------------------------
# 1) Dynamic search & competitor selection
# ----------------------------------------------------------------------------
st.header("1️⃣ البحث واختيار المنافسين")
c1, c2 = st.columns([4, 1])
query = c1.text_input("اسم التطبيق", placeholder="Talabat / Careem / Jawwal Pay ...")
c2.write("")
c2.write("")
do_search = c2.button("🔎 بحث", use_container_width=True)

if do_search:
    if not query.strip():
        st.warning("اكتب اسم تطبيق أولًا.")
    else:
        with st.spinner("جارٍ البحث في Google Play..."):
            try:
                hits = search_apps(query.strip(), lang, country, n_hits)
            except Exception as exc:
                st.error(f"فشل البحث: {exc}")
                hits = []
        if not hits:
            st.warning("لا توجد نتائج مطابقة.")
        for h in hits:
            if h["appId"]:
                st.session_state.pool[h["appId"]] = h
        st.session_state.last_hits = hits

if st.session_state.last_hits:
    st.dataframe(pd.DataFrame(st.session_state.last_hits), use_container_width=True, hide_index=True)

pool = st.session_state.pool
if not pool:
    st.info("ابدأ بالبحث عن تطبيق. يمكنك البحث أكثر من مرة وستتجمع كل النتائج في قائمة الاختيار.")
    st.stop()


def fmt(app_id):
    p = pool[app_id]
    return f"{p['title']} — {p['developer']} ({app_id})"


ids = list(pool)
main_id = st.selectbox("التطبيق الأساسي (تطبيق شركتنا)", ids, format_func=fmt)
comp_ids = st.multiselect(
    "التطبيقات المنافسة (من 2 إلى 4)",
    [i for i in ids if i != main_id],
    format_func=fmt,
    max_selections=4,
)
n_reviews = st.slider("عدد المراجعات المطلوب سحبها لكل تطبيق", 100, 1500, 300, 50)

# ----------------------------------------------------------------------------
# 2) + 3) Scrape, engineer features, train
# ----------------------------------------------------------------------------
if st.button("🚀 سحب البيانات وتدريب النماذج", type="primary"):
    if not (2 <= len(comp_ids) <= 4):
        st.error("اختر من 2 إلى 4 تطبيقات منافسة.")
    else:
        selected = [main_id] + comp_ids
        frames, progress = [], st.progress(0.0, text="جارٍ سحب المراجعات...")
        for i, app_id in enumerate(selected):
            title = pool[app_id]["title"]
            try:
                raw = fetch_reviews(app_id, lang, country, n_reviews)
            except Exception as exc:
                st.warning(f"تعذّر سحب مراجعات {title}: {exc}")
                raw = pd.DataFrame()
            if raw.empty or "content" not in raw.columns:
                st.warning(f"لا توجد مراجعات متاحة لتطبيق {title} (تم تجاهله).")
            else:
                part = raw[["reviewId", "score", "content", "thumbsUpCount", "at"]].copy()
                part["app_name"] = title
                frames.append(part)
            progress.progress((i + 1) / len(selected), text=f"تم: {title}")
        progress.empty()

        if len(frames) < 2:
            st.error("لم تتوفر بيانات كافية (نحتاج تطبيقين على الأقل بمراجعات).")
        else:
            data = build_dataset(frames)
            with st.spinner("جارٍ تدريب ومقارنة النماذج..."):
                results, err = train_and_compare(data)
            if err:
                st.error(err)
            else:
                st.session_state.data = data
                st.session_state.results = results
                st.session_state.main_name = pool[main_id]["title"]
                st.session_state.report = None
                st.success(f"تم سحب {len(data)} مراجعة وتدريب النماذج بنجاح ✅")

data, results, main_name = st.session_state.data, st.session_state.results, st.session_state.main_name
if data is None or results is None:
    st.stop()

with st.expander("👀 معاينة البيانات المنظفة والميزات"):
    st.dataframe(
        data[["app_name", "score", "content", "comment_length", "exclamation_count", "thumbs_up", "critical_keywords", "hour", "critical_is"]].head(50),
        use_container_width=True,
        hide_index=True,
    )

st.header("2️⃣ المقارنة العلمية بين النماذج")
t = results["table"].copy()
st.dataframe(
    t.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}"}),
    use_container_width=True,
    hide_index=True,
)
st.success(f"🏆 النموذج المعتمد تلقائيًا (الأعلى Recall): **{results['best_name']}**")
st.caption(
    "لماذا Recall؟ لأن تفويت شكوى حرجة (False Negative) أخطر على المنتج من إنذار زائد (False Positive). "
    f"حجم التدريب: {results['n_train']} | الاختبار: {results['n_test']}"
)
cm_cols = st.columns(2)
for col, (name, cm) in zip(cm_cols, results["matrices"].items()):
    col.markdown(f"**Confusion Matrix — {name}**")
    col.dataframe(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))
st.subheader("أهم المتغيرات المؤثرة في التنبؤ بالشكوى الحرجة")
st.bar_chart(results["importance"].head(8))

# ----------------------------------------------------------------------------
# 4) Competitor dashboard + live triage
# ----------------------------------------------------------------------------
st.header("3️⃣ لوحة المقارنة التنافسية")
summary = app_summary(data)
cols = st.columns(len(summary))
for col, (_, r) in zip(cols, summary.iterrows()):
    name = ("⭐ " if r["app_name"] == main_name else "") + r["app_name"]
    col.caption(name)
    col.metric("متوسط التقييم", f"{r['avg_rating']:.2f}")
    col.metric("الشكاوى الحرجة", f"{r['critical_pct']:.1f}%")
    col.metric("عدد المراجعات", int(r["reviews"]))

g1, g2 = st.columns(2)
with g1:
    st.subheader("متوسط التقييم")
    st.bar_chart(summary.set_index("app_name")["avg_rating"])
with g2:
    st.subheader("نسبة الشكاوى الحرجة (%)")
    st.bar_chart(summary.set_index("app_name")["critical_pct"])

st.header("4️⃣ فرز لحظي لتعليق جديد (Triage)")
with st.form("triage_form"):
    f1, f2 = st.columns([2, 1])
    with f1:
        comment = st.text_area("نص التعليق", "App keeps crashing after the latest update!! Cannot login at all.")
    with f2:
        app_choice = st.selectbox("التطبيق", summary["app_name"].tolist())
        likes = st.number_input("عدد الإعجابات", min_value=0, value=0)
        hour = st.slider("ساعة النشر", 0, 23, 12)
    submitted = st.form_submit_button("احسب احتمالية الخطورة")

if submitted:
    row = engineer(pd.DataFrame([{"app_name": app_choice, "content": comment, "thumbs_up": likes, "hour": hour}]))
    x = pd.get_dummies(row[NUM_FEATURES + ["app_name"]], columns=["app_name"], dtype=int).reindex(
        columns=results["columns"], fill_value=0
    )
    prob = results["model"].predict_proba(x)[0][1]
    pred = results["model"].predict(x)[0]
    if pred == 1:
        st.error(f"⚠️ شكوى حرجة محتملة — الاحتمالية: {prob:.1%}. حوّلها لفريق الدعم الفني فورًا.")
    else:
        st.success(f"✅ غير حرجة — احتمالية الخطورة: {prob:.1%}.")

# ----------------------------------------------------------------------------
# 5) Executive report + downloads
# ----------------------------------------------------------------------------
st.header("5️⃣ التقرير التنفيذي الذكي")
if st.button("🧠 توليد التقرير"):
    key = get_api_key()
    with st.spinner("جارٍ توليد التقرير..."):
        report = None
        if key:
            try:
                report = gemini_report(data, summary, main_name, results, key)
            except Exception as exc:
                st.warning(f"تعذّر استخدام Gemini ({type(exc).__name__}). تم استخدام التقرير المحلي.")
        if not report:
            report = offline_report(data, summary, main_name, results)
        st.session_state.report = report

if st.session_state.report:
    st.markdown(st.session_state.report)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ تحميل التقرير (TXT)", st.session_state.report, file_name="executive_report.txt")
    d2.download_button(
        "⬇️ تحميل البيانات المنظفة (CSV)",
        data.to_csv(index=False).encode("utf-8-sig"),
        file_name="clean_reviews.csv",
        mime="text/csv",
    )
