import streamlit as st
import pickle
from PIL import Image   # ✅ FIXED (missing import)

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
encoder = pickle.load(open('encoder.pkl', 'rb'))

def main():

    st.title("❤️ HEART DISEASE PREDICTION")

    # Image (make sure file exists in same folder)
    image = Image.open("Screenshot 2026-05-23 140726.png")
    st.image(image, width=800)

    # Inputs
    age = st.text_input('Age', '0')
    gender=st.selectbox('gender',options=['Female','Male'])
    gender=1 if gender=="Male" else 0
     
    heart_rate = st.text_input('Heart rate', '0')
    sys_bp = st.text_input('Systolic blood pressure', '0')
    dia_bp = st.text_input('Diastolic blood pressure', '0')
    blood_sugar = st.text_input('Blood sugar', '0')
    ck_mb = st.text_input('CK-MB', '0')
    troponin = st.text_input('Troponin', '0')

    # Predict button
    if st.button("PREDICT"):

        try:
            # convert inputs safely

            features = [[
                float(age), gender, heart_rate,sys_bp,dia_bp,float(blood_sugar),float(ck_mb),float(troponin)
            ]]

            # scale
            scaled_features = scaler.transform(features)

            # predict
            prediction = model.predict(scaled_features)

            a=encoder.inverse_transform(prediction)
            if a=='positive':
                st.success("✅ Not suffering from heart disease")
            else:
                st.error("⚠️ Suffering from heart disease")


        except Exception as e:
            st.error(f"Error: {e}")

if __name__ == "__main__":
    main()