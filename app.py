
import streamlit as st
import pandas as pd
import joblib
import json
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/student_model.pkl")


if not os.path.exists("models/student_model.pkl"):
    st.error("Model not found! Please run train_model.py first.")
    st.stop()

model = load_model()

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main Application Background */
.stApp {
    background-color: #f4f7fb;
    color: #1e293b;
}

/* Main Content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* All Text Visibility */
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp div {
    color: #1e293b;
}

/* Main Title */
.main-title {
    text-align: center;
    color: #173b70 !important;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 5px;
}

/* Subtitle */
.sub-title {
    text-align: center;
    color: #64748b !important;
    font-size: 18px;
    margin-bottom: 30px;
}

/* Section Headings */
.section-title {
    color: #173b70 !important;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 20px;
}

/* Markdown Headings */
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3 {
    color: #173b70 !important;
}

.stMarkdown p {
    color: #334155 !important;
}

/* Input Labels */
.stSelectbox label,
.stNumberInput label,
.stSlider label,
.stTextInput label {
    color: #173b70 !important;
    font-weight: 600 !important;
}

/* Selectbox */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    color: #1e293b !important;
}

/* Number Input */
.stNumberInput input {
    background-color: #ffffff !important;
    color: #1e293b !important;
    border-radius: 8px;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    width: 100%;
    height: 52px;
    background-color: #2563eb;
    color: white !important;
    border-radius: 10px;
    border: none;
    font-size: 17px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #173b70;
    color: white !important;
    border: none;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

/* Metric Text */
div[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

div[data-testid="stMetricValue"] {
    color: #173b70 !important;
}

/* Divider */
hr {
    border-color: #cbd5e1;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b !important;
    font-size: 14px;
    padding: 20px;
}

/* Info and Success Messages */
.stAlert p {
    color: inherit !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Student Performance Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Machine Learning Based Academic Prediction System</div>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("### Welcome to Student Performance Prediction!")

st.write(
    "Enter the student's personal, academic and lifestyle "
    "information to predict their expected final mathematics grade."
)


# ==========================================
# 5. STUDENT INPUT FORM
# ==========================================

with st.form("student_form"):

    st.markdown(
        '<div class="section-title">Personal Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        school = st.selectbox(
            "School",
            ["GP", "MS"]
        )

    with col2:
        sex = st.selectbox(
            "Gender",
            ["F", "M"]
        )

    with col3:
        age = st.number_input(
            "Age",
            min_value=15,
            max_value=22,
            value=17
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        address = st.selectbox(
            "Home Address",
            ["U", "R"],
            format_func=lambda x:
                "Urban" if x == "U" else "Rural"
        )

    with col2:
        medu = st.selectbox(
            "Mother's Education",
            [0, 1, 2, 3, 4],
            index=2
        )

    with col3:
        fedu = st.selectbox(
            "Father's Education",
            [0, 1, 2, 3, 4],
            index=2
        )

    st.divider()

    st.markdown(
        '<div class="section-title">Academic Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            index=1,
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }[x]
        )

    with col2:
        failures = st.selectbox(
            "Previous Class Failures",
            [0, 1, 2, 3, 4],
            index=0
        )

    with col3:
        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=100,
            value=2
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        schoolsup = st.selectbox(
            "Extra School Support",
            ["yes", "no"]
        )

    with col2:
        famsup = st.selectbox(
            "Family Educational Support",
            ["yes", "no"]
        )

    with col3:
        paid = st.selectbox(
            "Extra Paid Classes",
            ["yes", "no"]
        )

    st.divider()

    st.markdown(
        '<div class="section-title">Lifestyle Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        activities = st.selectbox(
            "Extra-Curricular Activities",
            ["yes", "no"]
        )

    with col2:
        higher = st.selectbox(
            "Interested in Higher Education",
            ["yes", "no"]
        )

    with col3:
        internet = st.selectbox(
            "Internet Access",
            ["yes", "no"]
        )

    col1, col2 = st.columns(2)

    with col1:
        health = st.slider(
            "Health Status",
            min_value=1,
            max_value=5,
            value=3
        )

    with col2:
        st.info(
            "Health scale: 1 = Very Poor, 5 = Very Good"
        )

    st.write("")

    submit = st.form_submit_button(
        "Predict Student Performance",
        use_container_width=True
    )


# ==========================================
# 6. MAKE PREDICTION
# ==========================================

if submit:

    input_data = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "Medu": medu,
        "Fedu": fedu,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "higher": higher,
        "internet": internet,
        "absences": absences,
        "health": health
    }])

    try:
        prediction = float(model.predict(input_data)[0])

        prediction = max(0, min(20, prediction))

        percentage = (prediction / 20) * 100

        st.session_state["prediction"] = prediction
        st.session_state["percentage"] = percentage

    except Exception as e:
        st.error(f"Prediction Error: {e}")


# ==========================================
# 7. DISPLAY PREDICTION RESULT
# ==========================================

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]
    percentage = st.session_state["percentage"]

    st.divider()

    st.header("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Final Grade",
            f"{prediction:.2f} / 20"
        )

    with col2:
        st.metric(
            "Grade Percentage",
            f"{percentage:.1f}%"
        )

    if prediction >= 16:
        st.success("Excellent Performance")

    elif prediction >= 12:
        st.info("Good Performance")

    elif prediction >= 10:
        st.warning("Average Performance")

    else:
        st.error("At-Risk Performance")

    st.progress(percentage / 100)

    st.caption(
        "This is an estimated grade generated by the "
        "machine learning model, not a guaranteed result."
    )


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

st.divider()

st.header("Model Evaluation")

if os.path.exists("models/metrics.json"):

    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", metrics["MAE"])

    col2.metric("MSE", metrics["MSE"])

    col3.metric("RMSE", metrics["RMSE"])

    col4.metric("R² Score", metrics["R2 Score"])

else:
    st.warning("Evaluation metrics not found.")


# ==========================================
# 9. DATA VISUALIZATION
# ==========================================

st.divider()

st.header("Data Visualization")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Actual vs Predicted Grades")

    if os.path.exists("models/actual_vs_predicted.png"):

        st.image(
            "models/actual_vs_predicted.png",
            use_container_width=True
        )

    else:
        st.warning("Prediction graph not found.")

with col2:

    st.subheader("Feature Importance")

    if os.path.exists("models/feature_importance.png"):

        st.image(
            "models/feature_importance.png",
            use_container_width=True
        )

    else:
        st.warning("Feature importance graph not found.")


# ==========================================
# 10. FEATURE IMPORTANCE TABLE
# ==========================================

st.divider()

st.subheader("Important Student Performance Factors")

if os.path.exists("models/feature_importance.csv"):

    importance_df = pd.read_csv(
        "models/feature_importance.csv"
    )

    st.dataframe(
        importance_df.head(10),
        use_container_width=True,
        hide_index=True
    )

else:
    st.warning("Feature importance data not found.")


# ==========================================
# 11. ABOUT PROJECT
# ==========================================

st.divider()

st.header("About This Project")

st.write("""
Student Performance Prediction is a Machine Learning
project designed to estimate students' final mathematics
grades based on personal, academic and lifestyle factors.
""")

st.markdown("**Machine Learning Algorithm:** Random Forest Regression")

st.markdown("""
**Technologies Used:**
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
""")

st.markdown("**Dataset:** UCI Student Performance Dataset")

st.info(
    "This project uses machine learning to support "
    "academic performance analysis."
)


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer">Student Performance Prediction | '
    'Machine Learning Project</div>',
    unsafe_allow_html=True
)
