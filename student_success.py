import streamlit as st
import numpy as np
import joblib
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
}

h1 {
    color: #00FFAA;
    text-align: center;
}

div.stButton > button {
    border-radius: 15px;
    background-color: #00AA66;
    color: white;
}
</style>
""", unsafe_allow_html=True)
# Load model and scaler
model = joblib.load("classification_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Student Pass/Fail Predictor",
    page_icon="🎓"
)

st.title("🎓 AI based student success predictor")
st.write(
    "Enter student details to predict whether the student will pass or fail."
)

#A container is like a box/section
with st.container():
    st.subheader("📊 Student Academic Information")


# Create two columns for better layout
col1,col2=st.columns(2)


with col1:
    attendance = st.slider(
    "Attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

    homework = st.slider(
    "Homework Completion (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)


with col2:
    midterm = st.slider(
    "Midterm Score",
    min_value=0.0,
    max_value=100.0,
    value=70.0
)
    study_hours = st.slider(
    "Study Hours Per Week",
    min_value=0.0,
 max_value=30.0,
    value=8.0
)

col1, col2, col3,col4= st.columns(4)

#displays a value in a nice dashboard-style box.

col1.metric("Attendance", f"{attendance}%")
col2.metric("Homework", f"{homework}%")
col3.metric("Midterm", midterm)
col4.metric("study hours",study_hours)

import matplotlib.pyplot as plt

# Convert study hours to percentage (assuming max = 30)
study_hours_pct = (study_hours / 30) * 100

fig, ax = plt.subplots(figsize=(5,3))  #Creates an empty graph.

features = ["Attendance", "Homework", "Midterm", "Study Hours"] #names on X axis
values = [attendance, homework, midterm, study_hours_pct] 

ax.bar(features, values)

ax.set_ylim(0, 100)   #Y axis range
ax.set_ylabel("Score (%)")
ax.set_title("Student Performance Indicators")

st.pyplot(fig)


if st.button("Predict"):

    user_data = np.array([
        [attendance,
         homework,
         midterm,
         study_hours]
    ])
    
    # IMPORTANT
# Apply same scaling used during training
    user_data = scaler.transform(user_data)

    # Generate prediction
    prediction = model.predict(user_data)[0]

    probability = model.predict_proba(user_data)[0]  #give confident levels
    pass_prob = probability[1]
    st.progress(int(pass_prob * 100))  #progess bar
    st.write(f"Pass Probability: {pass_prob*100:.2f}%")
    st.write(f"Fail Probability: {probability[0]*100:.2f}%")
 
    if prediction == 1:
        st.success("✅ Prediction: PASS")
        
        st.info("Congratulations!!!!")
    else:
        st.error("❌ Prediction: FAIL")
        
        st.info("You are much more than your results. This prediction is only based on historical data and does not define your potential.")
        st.warning("""
    Common Suggestions:

    • Increase study hours

    • Improve attendance

    • Complete homework regularly
    """)



