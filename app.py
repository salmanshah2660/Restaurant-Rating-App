import streamlit as st
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib 

st.set_page_config(layout="wide")

scaler = joblib.load("Scaler.pkl")

st.title("Restaurant Rating Prediction App")

st.caption("This  apps helps you to predict a restaurants review class")

st.divider()

averagecost = st.number_input("Please enter the estimated cost for two ",min_value=50,max_value=999999,value=1000,step=200)

tabelbooking = st.selectbox("Restaurant has table booking?",["Yes","No"])

onlinedelivery = st.selectbox("Restaurant has online booking?",["Yes","No"])

pricerange = st.selectbox("What is the price range (1 Cheapest, 4  Most Expansive)",[1,2,3,4])

predictbutton = st.button("Predict the review!")

st.divider()

model = joblib.load("mlmodel.pkl")

bookingstatus = 1 if tabelbooking == "Yes" else 0

deliverystatus = 1 if onlinedelivery == "Yes" else 0

value = [[averagecost,bookingstatus,deliverystatus,pricerange]]
my_X_values = np.array(value)

X = scaler.transform(my_X_values)


if predictbutton:
    st.snow()

    prediction = model.predict(X)

    st.write(prediction)

    if prediction < 2.5:
        st.write("poor")
    elif prediction < 3.5:
        st.write("Average")    
    elif prediction < 4.0:
        st.write("Good")
    elif prediction < 4.5:
        st.write("Very Good")
    else:
        st.write("Excellent")         


