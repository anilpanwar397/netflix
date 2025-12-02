
import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np

st.set_page_config(page_title="Netflix Churn Predictor", page_icon="🎬", layout="wide")

st.title("🎬 Netflix Customer Churn Prediction")
st.write("Predict whether a customer will churn based on behavior and usage.")

model = joblib.load("rf_model.pkl")
feature_columns = json.load(open("feature_column.json"))

st.header("Customer Inputs")

age = st.slider("Age", 18, 70, 30)
watch_hours = st.number_input("Watch Hours Last Month", 0.0, 40.0, 10.0)
last_login = st.slider("Days Since Last Login", 1, 60, 15)
monthly_fee = st.number_input("Monthly Fee ($)", 5.0, 20.0, 12.0)
profiles = st.slider("Number of Profiles", 1, 5, 2)
avg_watch = st.number_input("Avg Watch Time/Day (hrs)", 0.0, 9.0, 1.0)

gender = st.selectbox("Gender", ["Male","Female","Other"])
subscription = st.selectbox("Subscription", ["Basic","Standard","Premium"])
region = st.selectbox("Region", ["Africa","Asia","Europe","North America","Oceania","South America"])
device = st.selectbox("Device", ["Desktop","Laptop","Mobile","TV","Tablet"])
payment = st.selectbox("Payment Method", ["Credit Card","Crypto","Debit Card","Gift Card","PayPal"])
genre = st.selectbox("Favorite Genre", ["Action","Comedy","Documentary","Drama","Horror","Romance","Sci-Fi"])

def engineer(df):
    df["activity_score"] = df["watch_hours"] + df["avg_watch"] * 10 - df["last_login"]
    df["revenue_contribution"] = df["monthly_fee"] * df["profiles"]

    df["engagement_level"] = (
        "Low" if df["avg_watch"].iloc[0] < 0.5 else
        "Medium" if df["avg_watch"].iloc[0] < 2 else "High"
    )

    df["inactivity_level"] = (
        "Active" if df["last_login"].iloc[0] <= 5 else
        "Semi-active" if df["last_login"].iloc[0] <= 15 else "Inactive"
    )
    return df

user = {
    "age": age,
    "watch_hours": watch_hours,
    "last_login": last_login,
    "monthly_fee": monthly_fee,
    "profiles": profiles,
    "avg_watch": avg_watch,
    "gender": gender,
    "subscription": subscription,
    "region": region,
    "device": device,
    "payment": payment,
    "genre": genre
}

df = pd.DataFrame([user])
df = engineer(df)

cats = {
    "gender": ["Female","Male","Other"],
    "subscription": ["Basic","Premium","Standard"],
    "region": ["Africa","Asia","Europe","North America","Oceania","South America"],
    "device": ["Desktop","Laptop","Mobile","TV","Tablet"],
    "payment": ["Credit Card","Crypto","Debit Card","Gift Card","PayPal"],
    "genre": ["Action","Comedy","Documentary","Drama","Horror","Romance","Sci-Fi"],
    "engagement_level": ["Low","Medium","High"],
    "inactivity_level": ["Active","Semi-active","Inactive"]
}

for col, values in cats.items():
    df[col] = pd.Categorical(df[col], categories=values)

df_enc = pd.get_dummies(df, columns=cats.keys(), drop_first=True)

final = pd.DataFrame(columns=feature_columns)
final = pd.concat([final, df_enc], ignore_index=True).fillna(0)
final = final[feature_columns]

if st.button("Predict Churn"):
    pred = model.predict(final)[0]
    prob = model.predict_proba(final)[0][1]
    st.subheader("Prediction")
    if pred == 1:
        st.error(f"⚠️ Customer likely to CHURN ({prob:.2%})")
    else:
        st.success(f"🟢 Customer remains ACTIVE ({prob:.2%})")
