import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib
from openai import OpenAI
import os
from dotenv import load_dotenv

# Load environment variables from .env file (for local development)
load_dotenv()

# Get the key securely from the environment
# This works for both local .env files and Render/PythonAnywhere environment variables
api_key = os.getenv("OPENAI_API_KEY")

# Check if key exists to prevent errors
if not api_key:
    print("WARNING: OPENAI_API_KEY not found in environment variables.")

app = Flask(__name__)

# --- CONFIGURATION ---
# We use the variable 'api_key' we fetched above, NOT the hardcoded string
client = OpenAI(api_key=api_key) 

# --- LOAD MODEL ---
try:
    # Ensure this file exists in your folder
    model = joblib.load('ensemble_voting_model.joblib')
except Exception as e:
    print(f"Error loading model: {e}")
    # We don't exit here so the web server can still start and show the error on the page
    model = None

# Define expected columns
EXPECTED_COLS = [
    'Polyuria', 'Polydipsia', 'Gender', 'Age', 
    'sudden weight loss', 'partial paresis', 'Irritability', 'Polyphagia'
]

def generate_llm_explanation(data_dict, prediction_label, probability):
    """
    Sends patient data and prediction to LLM for a natural language explanation.
    """
    if not api_key:
        return "AI Explanation unavailable: API Key missing."

    # 1. format symptoms for the prompt
    symptoms_list = [f"{k}: {v}" for k, v in data_dict.items()]
    symptoms_str = "\n".join(symptoms_list)

    # 2. Construct the prompt
    prompt = f"""
    You are a helpful medical assistant for a diabetes screening tool.
    
    Context:
    A Machine Learning model has analyzed a patient's data.
    - Prediction: {prediction_label}
    - Risk Probability: {probability:.1f}%
    
    Patient Data:
    {symptoms_str}
    
    Task:
    Explain in simple, non-technical language why the model might have predicted this result based on the provided symptoms. 
    Focus on the specific risk factors present in the data (like Polyuria or Polydipsia) and why they are associated with diabetes.
    
    Constraint: 
    Keep the answer under 3 sentences. Do not give a medical diagnosis. Always advise seeing a doctor.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful medical AI assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=150
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"OpenAI API Error: {e}")
        return "Could not generate explanation due to service unavailability."

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', prediction_text="Error: Model file not loaded.")

    try:
        form_data = request.form
        
        # Prepare input for Scikit-Learn
        input_data = {
            'Polyuria': form_data.get('Polyuria'),
            'Polydipsia': form_data.get('Polydipsia'),
            'Gender': form_data.get('Gender'),
            'Age': float(form_data.get('Age')),
            'sudden weight loss': form_data.get('sudden_weight_loss'),
            'partial paresis': form_data.get('partial_paresis'),
            'Irritability': form_data.get('Irritability'),
            'Polyphagia': form_data.get('Polyphagia')
        }

        df_input = pd.DataFrame([input_data])
        
        # --- 1. GET MATHEMATICAL PREDICTION ---
        prediction = model.predict(df_input)[0] 
        probability = model.predict_proba(df_input)[0][1] * 100

        result_text = "Positive (Risk of Diabetes)" if prediction == 1 else "Negative (Low Risk)"

        # --- 2. GET LLM EXPLANATION ---
        explanation = generate_llm_explanation(input_data, result_text, probability)

        return render_template(
            'index.html', 
            prediction_text=result_text,  # Cleaned up label
            confidence_text=f'Confidence: {probability:.2f}%',
            explanation_text=explanation
        )

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error processing request: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)