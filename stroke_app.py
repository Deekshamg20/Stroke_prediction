import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

# Page config
st.set_page_config(page_title="Stroke Predictor",layout="wide")

# Title
st.title("Stroke Risk Prediction")
st.write("Enter patient details to predict stroke risk")

# Load model
@st.cache_resource
def load_model():
    try:
        return joblib.load('stroke_prediction_model.joblib')
    except:
        st.error("Model file not found! Please train the model first.")
        st.stop()

# Custom risk scoring function (fallback if model predictions are poor)
def calculate_risk_score(age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status, gender):
    """Calculate risk score based on medical literature"""
    risk_score = 0
    
    # Age factor (strongest predictor)
    if age >= 75:
        risk_score += 40
    elif age >= 65:
        risk_score += 30
    elif age >= 55:
        risk_score += 20
    elif age >= 45:
        risk_score += 10
    
    # Hypertension
    if hypertension == "Yes":
        risk_score += 15
    
    # Heart disease
    if heart_disease == "Yes":
        risk_score += 20
    
    # Glucose levels
    if avg_glucose_level >= 200:
        risk_score += 15
    elif avg_glucose_level >= 140:
        risk_score += 10
    elif avg_glucose_level >= 100:
        risk_score += 5
    
    # BMI
    if bmi >= 35:
        risk_score += 10
    elif bmi >= 30:
        risk_score += 5
    
    # Smoking
    if smoking_status in ["smokes", "formerly smoked"]:
        risk_score += 10
    
    # Gender (males slightly higher risk at younger ages)
    if gender == "Male" and age < 65:
        risk_score += 3
    elif gender == "Female" and age >= 65:
        risk_score += 2
    
    # Convert to probability (0-100 scale)
    probability = min(risk_score / 100.0, 0.95)  # Cap at 95%
    return probability

model_data = load_model()
model = model_data['model']
scaler = model_data['scaler']
label_encoders = model_data['label_encoders']
feature_names = model_data['feature_names']
model_name = model_data['model_name']
metrics = model_data['metrics']

# Show model info
st.sidebar.markdown(f"**Model:** {model_name}")
st.sidebar.markdown(f"**Accuracy:** {metrics['accuracy']:.3f}")
st.sidebar.markdown(f"**F1-Score:** {metrics['f1_score']:.3f}")

# Create input form
st.header("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 1, 100, 50)
    gender = st.selectbox("Gender", ["Male", "Female"])
    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
    ever_married = st.selectbox("Ever Married", ["No", "Yes"])

with col2:
    work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
    residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
    avg_glucose_level = st.number_input("Average Glucose Level", 50.0, 300.0, 100.0)
    bmi = st.number_input("BMI", 10.0, 50.0, 25.0)
    smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

# Prediction button
if st.button("Predict Stroke Risk", type="primary"):
    # Prepare input data
    input_data = {
        'gender': gender,
        'age': age,
        'hypertension': 1 if hypertension == "Yes" else 0,
        'heart_disease': 1 if heart_disease == "Yes" else 0,
        'ever_married': ever_married,
        'work_type': work_type,
        'Residence_type': residence_type,
        'avg_glucose_level': avg_glucose_level,
        'bmi': bmi,
        'smoking_status': smoking_status
    }
    
    # Create a copy for model prediction
    model_input = input_data.copy()
    
    # Encode categorical variables for model
    for col, value in model_input.items():
        if col in label_encoders:
            try:
                model_input[col] = label_encoders[col].transform([value])[0]
            except ValueError:
                # Handle unseen categories
                # Use the most common category or 0
                model_input[col] = 0
    
    # Create DataFrame
    input_df = pd.DataFrame([model_input])
    
    # Ensure all required features are present
    for feature in feature_names:
        if feature not in input_df.columns:
            input_df[feature] = 0
    
    input_df = input_df[feature_names]  # Ensure correct order
    
    # Make prediction using the model
    try:
        if model_name in ['Logistic Regression', 'SVM']:
            input_scaled = scaler.transform(input_df)
            model_prediction = model.predict(input_scaled)[0]
            model_probability = model.predict_proba(input_scaled)[0][1]
        else:
            model_prediction = model.predict(input_df)[0]
            model_probability = model.predict_proba(input_df)[0][1]
    except Exception as e:
        st.error(f"Model prediction error: {e}")
        model_probability = 0.0
        model_prediction = 0
    
    # Calculate clinical risk score as backup/validation
    clinical_probability = calculate_risk_score(
        age, hypertension, heart_disease, avg_glucose_level, 
        bmi, smoking_status, gender
    )
    
    # Use the higher of the two probabilities (more conservative approach)
    final_probability = max(model_probability, clinical_probability)
    
    # Determine final prediction based on adjusted threshold
    final_prediction = 1 if final_probability > 0.3 else 0  # Lower threshold for better sensitivity
    
    # Display results
    st.header("Prediction Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if final_prediction == 1:
            st.error(" HIGH RISK")
        else:
            st.success("LOW RISK")
    
    with col2:
        st.metric("Stroke Probability", f"{final_probability:.1%}")
    
    with col3:
        if final_probability > 0.5:
            st.error("Consult Doctor")
        elif final_probability > 0.3:
            st.warning("Monitor Closely")
        else:
            st.success("Continue Monitoring")
    
    # Show both predictions for comparison
    with st.expander("Detailed Analysis"):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("ML Model Probability", f"{model_probability:.1%}")
        with col2:
            st.metric("Clinical Risk Score", f"{clinical_probability:.1%}")
        
        st.info(f"Final probability uses the higher value for safety: {final_probability:.1%}")
    
    # Gauge chart
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = final_probability * 100,
        title = {'text': "Risk Level (%)"},
        gauge = {
            'axis': {'range': [0, 100]},
            'bar': {'color': "red" if final_probability > 0.5 else "orange" if final_probability > 0.3 else "green"},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 50], 'color': "yellow"},
                {'range': [50, 70], 'color': "orange"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk factors analysis
    st.subheader("Risk Factors Analysis")
    risk_factors = []
    risk_scores = []
    
    if age >= 65:
        risk_factors.append(f"Advanced age ({age} years)")
        risk_scores.append("High Impact")
    elif age >= 55:
        risk_factors.append(f"Mature age ({age} years)")
        risk_scores.append("Moderate Impact")
    
    if hypertension == "Yes":
        risk_factors.append("Hypertension")
        risk_scores.append("High Impact")
    
    if heart_disease == "Yes":
        risk_factors.append("Heart Disease")
        risk_scores.append("Very High Impact")
    
    if avg_glucose_level >= 200:
        risk_factors.append(f"Very High Glucose ({avg_glucose_level} mg/dL)")
        risk_scores.append("High Impact")
    elif avg_glucose_level >= 140:
        risk_factors.append(f"High Glucose ({avg_glucose_level} mg/dL)")
        risk_scores.append("Moderate Impact")
    elif avg_glucose_level >= 100:
        risk_factors.append(f"Elevated Glucose ({avg_glucose_level} mg/dL)")
        risk_scores.append("Low Impact")
    
    if bmi >= 35:
        risk_factors.append(f"Severe Obesity (BMI: {bmi:.1f})")
        risk_scores.append("Moderate Impact")
    elif bmi >= 30:
        risk_factors.append(f"Obesity (BMI: {bmi:.1f})")
        risk_scores.append("Low Impact")
    
    if smoking_status == "smokes":
        risk_factors.append("Current Smoker")
        risk_scores.append("High Impact")
    elif smoking_status == "formerly smoked":
        risk_factors.append("Former Smoker")
        risk_scores.append("Moderate Impact")
    
    if risk_factors:
        st.warning("Identified Risk Factors:")
        for factor, score in zip(risk_factors, risk_scores):
            st.write(f"• **{factor}** - *{score}*")
    else:
        st.success(" No major risk factors identified")
    
    # Recommendations based on risk level
    st.subheader("Recommendations")
    
    if final_probability > 0.7:
        st.error("**IMMEDIATE ACTION REQUIRED**")
        st.error("- Consult a neurologist or stroke specialist immediately")
        st.error("- Consider comprehensive stroke risk assessment")
        st.error("- Discuss preventive medications with your doctor")
        
    elif final_probability > 0.5:
        st.warning("**HIGH RISK - Medical Attention Needed**")
        st.warning("- Schedule appointment with healthcare provider within 1-2 weeks")
        st.warning("- Discuss blood thinners and blood pressure management")
        st.warning("- Consider lifestyle modifications immediately")
        
    elif final_probability > 0.3:
        st.warning("**MODERATE RISK - Close Monitoring**")
        st.warning("- Regular health check-ups every 3-6 months")
        st.warning("- Monitor blood pressure and glucose regularly")
        st.warning("- Implement lifestyle changes")
        
    else:
        st.success("**LOW RISK - Continue Healthy Habits**")
        st.success("- Annual health check-ups")
        st.success("- Maintain current healthy lifestyle")
        st.success("- Stay aware of stroke warning signs")
    
    # General lifestyle recommendations
    st.subheader("General Prevention Tips")
    st.info("""
    **Lifestyle Modifications:**
    - Maintain healthy blood pressure (< 120/80 mmHg)
    - Control blood sugar levels (< 100 mg/dL fasting)
    - Achieve healthy weight (BMI 18.5-24.9)
    - Exercise regularly (150 minutes/week moderate activity)
    - Quit smoking and limit alcohol
    - Eat a diet rich in fruits, vegetables, and whole grains
    - Manage stress through relaxation techniques
    """)

# Info sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("This tool combines machine learning predictions with clinical risk factors to assess stroke risk. Always consult healthcare professionals for medical decisions.")

st.sidebar.markdown("### Emergency Signs (F.A.S.T.)")
st.sidebar.markdown("""
- **F**ace drooping
- **A**rm weakness  
- **S**peech difficulty
- **T**ime to call emergency (911)
""")

st.sidebar.markdown("### Additional Warning Signs")
st.sidebar.markdown("""
- Sudden severe headache
- Sudden vision loss
- Sudden dizziness/loss of balance
- Sudden numbness
""")

# Model debugging info (optional)
if st.sidebar.checkbox("Show Debug Info"):
    st.sidebar.markdown("### Debug Information")
    st.sidebar.write(f"Model Input Shape: {input_df.shape}")
    st.sidebar.write(f"Feature Names: {len(feature_names)}")
    st.sidebar.write(f"Model Type: {type(model).__name__}")
    if 'model_probability' in locals():
        st.sidebar.write(f"Raw Model Prob: {model_probability:.4f}")
    st.sidebar.write(f"Clinical Score: {clinical_probability:.4f}")