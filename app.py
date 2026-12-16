import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="نظام التنبؤ بالأداء الدراسي", page_icon="🎓", layout="centered")
st.markdown("""
<style>
html, body, [class*="css"] {direction:rtl; text-align:right;}
.stApp {direction:rtl;}
h1,h2,h3,p,label,div {text-align:right;}
.stButton button,.stFormSubmitButton button {width:100%;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train_model():
    rng=np.random.default_rng(42)
    n=1000
    study=rng.uniform(0,8,n)
    attendance=rng.uniform(40,100,n)
    grade=rng.uniform(0,100,n)
    sleep=rng.uniform(3,10,n)
    score=0.30*(study/8*100)+0.25*attendance+0.35*grade+0.10*(sleep/10*100)
    y=np.where(score+rng.normal(0,7,n)>=55,1,0)
    X=pd.DataFrame({"ساعات الدراسة":study,"نسبة الحضور":attendance,
                    "الدرجة السابقة":grade,"ساعات النوم":sleep})
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    model=DecisionTreeClassifier(max_depth=4,random_state=42)
    model.fit(X_train,y_train)
    return model,accuracy_score(y_test,model.predict(X_test)),X.columns.tolist()

model,accuracy,feature_names=train_model()
st.title("🎓 نظام التنبؤ بالأداء الدراسي")
st.subheader("مشروع الذكاء الاصطناعي")
st.write("تم إنشاء المشروع بواسطة: **مزهر مشعان وسجاد خالد**")
st.write("أدخل بيانات الطالب ليحللها نموذج تعلم الآلة ويقدّم تقديراً للأداء الدراسي.")
st.info("تنبيه: يستخدم هذا الإصدار بيانات اصطناعية لأغراض العرض والتعلم فقط. النتيجة تقديرية وليست قراراً أكاديمياً حقيقياً.")

tab1,tab2=st.tabs(["تحليل الطالب","كيف يعمل الذكاء الاصطناعي؟"])
with tab1:
    st.subheader("بيانات الطالب")
    with st.form("student_form"):
        name=st.text_input("اسم الطالب (اختياري)")
        study=st.slider("ساعات الدراسة يومياً",0.0,8.0,3.0,0.5)
        attendance=st.slider("نسبة الحضور (%)",40,100,80)
        grade=st.slider("الدرجة السابقة (%)",0,100,65)
        sleep=st.slider("ساعات النوم يومياً",3.0,10.0,7.0,0.5)
        submitted=st.form_submit_button("تحليل الأداء")
    if submitted:
        student=pd.DataFrame([{"ساعات الدراسة":study,"نسبة الحضور":attendance,
                               "الدرجة السابقة":grade,"ساعات النوم":sleep}])
        prediction=int(model.predict(student)[0])
        probabilities=model.predict_proba(student)[0]
        confidence=float(probabilities[prediction]*100)
        st.markdown("---")
        st.subheader("نتيجة التحليل")
        if name.strip(): st.write(f"اسم الطالب: **{name.strip()}**")
        if prediction==1:
            st.success("التوقع: أداء دراسي جيد — احتمال النجاح أعلى وفق النموذج.")
        else:
            st.warning("التوقع: يحتاج الطالب إلى تحسين مستواه الدراسي وفق النموذج.")
        st.metric("ثقة النموذج في التصنيف",f"{confidence:.1f}%")
        st.caption("ثقة النموذج ليست ضماناً للنجاح أو الرسوب.")
        st.subheader("ملخص بيانات الطالب")
        chart=pd.DataFrame({"القيمة":[study/8*100,attendance,grade,sleep/10*100]},
                           index=["الدراسة (من 8)","الحضور","الدرجة السابقة","النوم (من 10)"])
        st.bar_chart(chart)
        tips=[]
        if study<2: tips.append("زيادة وقت الدراسة تدريجياً.")
        if attendance<75: tips.append("تحسين نسبة الحضور.")
        if grade<50: tips.append("مراجعة المواد الأساسية وطلب المساعدة.")
        if sleep<6: tips.append("تنظيم النوم والحصول على راحة كافية.")
        if not tips: tips.append("استمر على هذا المستوى وراجع المواد بانتظام.")
        st.subheader("توصيات للطالب")
        for tip in tips: st.write("• "+tip)

with tab2:
    st.subheader("ما الخوارزمية المستخدمة؟")
    st.write("**شجرة القرار (Decision Tree)** خوارزمية تعلم آلة تتعلم من أمثلة سابقة، ثم تستخدم أسئلة وقرارات لتصنيف بيانات جديدة.")
    st.write("**المدخلات:** ساعات الدراسة، نسبة الحضور، الدرجة السابقة، ساعات النوم.")
    st.write("**المخرج:** تصنيف تقديري إلى أداء جيد أو يحتاج إلى تحسين.")
    st.metric("دقة النموذج على بيانات الاختبار",f"{accuracy*100:.1f}%")
    st.caption("الدقة محسوبة على بيانات اصطناعية لهذا المشروع، ولا تمثل دقة متوقعة على طلاب حقيقيين.")
    st.subheader("مخطط شجرة القرار")
    fig,ax=plt.subplots(figsize=(12,6))
    plot_tree(model,feature_names=feature_names,class_names=["يحتاج إلى تحسين","أداء جيد"],
              filled=True,rounded=True,fontsize=8,ax=ax)
    st.pyplot(fig)
    plt.close(fig)

st.markdown("---")
st.caption("مشروع تعليمي في مادة الذكاء الاصطناعي | تم إنشاء المشروع بواسطة: مزهر مشعان وسجاد خالد")
