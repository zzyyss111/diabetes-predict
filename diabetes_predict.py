import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取清洗好的数据
df = pd.read_csv(r"C:\Users\18015\Desktop\机器学习大作业\diabetes_clean.csv")

X = df.drop("outcome", axis=1)
y = df["outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

st.title("糖尿病患病预测系统")

st.subheader("输入特征进行预测")
preg = st.number_input("怀孕次数", min_value=0, max_value=20, value=0)
plas = st.number_input("血糖浓度", min_value=0, max_value=200, value=100)
pres = st.number_input("血压", min_value=0, max_value=130, value=70)
skin = st.number_input("皮褶厚度", min_value=0, max_value=100, value=20)
insu = st.number_input("胰岛素", min_value=0, max_value=850, value=80)
mass = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
pedi = st.number_input("糖尿病谱系函数", min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input("年龄", min_value=0, max_value=120, value=30)

input_data = [[preg, plas, pres, skin, insu, mass, pedi, age]]
if st.button("预测"):
    prob = model.predict_proba(input_data)[0][1]
    if prob >= 0.5:
        st.error(f"模型提示存在患病风险，预测患病概率：{prob:.2%}")
    else:
        st.success(f"模型暂未提示患病风险，预测患病概率：{prob:.2%}")
