import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Student Performance AI", page_icon="🎓", layout="centered")

@st.cache_resource
def train_model():
    # بيانات تعليمية اصطناعية للتجربة. يفضّل استبدالها ببيانات حقيقية عند توفرها.
    rng = np.random.default_rng(42)
    n = 1000

    study_hours = rng.uniform(0, 8, n)
    attendance = rng.uniform(40, 100, n)
    previous_grade = rng.uniform(20, 100, n)
    sleep_hours = rng.uniform(3, 10, n)

    # إنشاء تصنيفات تدريبية تقريبية اعتماداً على مجموعة عوامل دراسية.
    score = (
        0.30 * (study_hours / 8 * 100)
        + 0.25 * attendance
        + 0.35 * previous_grade
        + 0.10 * (sleep_hours / 10 * 100)
    )
    noise = rng.normal(0, 7, n)
    result = np.where(score + noise >= 55, 1, 0)

    X = pd.DataFrame({
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_grade": previous_grade,
        "sleep_hours": sleep_hours
    })
    y = result

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy

model, accuracy = train_model()

st.title("🎓 نظام التنبؤ بالأداء الدراسي")
st.write("أدخل بيانات الطالب ليقوم نموذج تعلم آلي بتقدير مستوى الأداء الدراسي.")

st.info(
    "تنبيه: هذا إصدار تعليمي يستخدم بيانات اصطناعية للتوضيح، "
    "ولا يصلح لاتخاذ قرارات أكاديمية حقيقية قبل تدريبه على بيانات واقعية."
)

with st.form("student_form"):
    st.subheader("بيانات الطالب")
    study_hours = st.slider("ساعات الدراسة يومياً", 0.0, 8.0, 3.0, 0.5)
    attendance = st.slider("نسبة الحضور (%)", 40, 100, 80)
    previous_grade = st.slider("الدرجة السابقة (%)", 0, 100, 65)
    sleep_hours = st.slider("ساعات النوم يومياً", 3.0, 10.0, 7.0, 0.5)
    submitted = st.form_submit_button("تحليل الأداء")

if submitted:
    student = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_grade": previous_grade,
        "sleep_hours": sleep_hours
    }])

    prediction = int(model.predict(student)[0])
    probabilities = model.predict_proba(student)[0]
    confidence = float(probabilities[prediction] * 100)

    st.subheader("نتيجة التنبؤ")
    if prediction == 1:
        st.success("التوقع: أداء دراسي جيد / احتمال النجاح أعلى")
    else:
        st.warning("التوقع: يحتاج الطالب إلى تحسين مستواه الدراسي")

    st.metric("ثقة النموذج في التصنيف", f"{confidence:.1f}%")
    st.caption("هذه النسبة تعبّر عن تقدير النموذج، وليست ضماناً للنجاح أو الرسوب.")

    tips = []
    if study_hours < 2:
        tips.append("زيادة وقت الدراسة تدريجياً.")
    if attendance < 75:
        tips.append("تحسين نسبة الحضور.")
    if previous_grade < 50:
        tips.append("مراجعة المواد الأساسية وطلب المساعدة عند الحاجة.")
    if sleep_hours < 6:
        tips.append("تنظيم النوم والحصول على قسط كافٍ من الراحة.")
    if not tips:
        tips.append("استمر على هذا المستوى وراجع المواد بانتظام.")

    st.subheader("توصيات")
    for tip in tips:
        st.write(f"• {tip}")

with st.expander("معلومات عن النموذج"):
    st.write("الخوارزمية المستخدمة: Decision Tree Classifier")
    st.write(f"دقة النموذج على مجموعة الاختبار: {accuracy * 100:.1f}%")
    st.write("المدخلات: ساعات الدراسة، الحضور، الدرجة السابقة، وساعات النوم.")
    st.write("المخرج: تصنيف تقديري للأداء إلى فئتين.")
