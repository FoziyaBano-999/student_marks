import streamlit as st
import joblib

model = joblib.load("student_model")
scaler = joblib.load("scaler.pkl")


st.title('Student marks prediction')

Hours = st.number_input('Enter study hourse :' , min_value=1 , max_value=24)
previous_score = st.number_input('Enter your previous score' ,min_value=0 , max_value= 100)
sleep_hours = st.number_input('Enter yor sleep hours'  ,min_value=1 , max_value= 15 )
sample_paper = st.number_input('Number of sample paper you solved'  ,min_value=1 , max_value= 30)
extra_activity = st.radio('Extra curricular activity' ,['Yes','No'])

activity = 1 if extra_activity == 'Yes' else 0

if st.button('Predict performance value'):
    user_data = [[Hours , previous_score, sleep_hours ,sample_paper , activity]]
    scaled_user_data = scaler.transform(user_data)
    prediction = model.predict(scaled_user_data)
    round_pred = round(prediction[0] , 2)
    st.success(f'your prediction is {round_pred}%')
