from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import joblib
import re
import os
import sqlite3

app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)

@app.route('/')
def serve_index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/model_comparison.png')
def serve_comparison():
    return send_from_directory('.', 'model_comparison.png')

@app.route('/confusion_matrix.png')
def serve_matrix():
    return send_from_directory('.', 'confusion_matrix.png')

# Load the trained model
try:
    model = joblib.load('hiring_model.joblib')
except:
    model = None

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s,]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    data = request.json
    try:
        skills = data.get('skills', '')
        certs = data.get('certifications', '')
        input_data = pd.DataFrame([{
            'combined_text': clean_text(f"{skills} {certs}"),
            'Experience (Years)': data.get('experience', 0),
            'Education': data.get('education', "Bachelor's"),
            'Projects Count': data.get('projects', 0),
            'Salary Expectation ($)': data.get('salary', 50000)
        }])
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        # Check if candidate already exists
        df = pd.read_csv('hiring_data.csv')
        name_to_check = data.get('name', '').strip().lower()
        exists = df['Name'].str.lower().str.strip().eq(name_to_check).any()
        
        return jsonify({
            'prediction': 'Hire' if prediction == 1 else 'Reject',
            'probability': float(probability),
            'exists': bool(exists)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/add_candidate', methods=['POST'])
def add_candidate():
    data = request.json
    try:
        df = pd.read_csv('hiring_data.csv')
        new_id = len(df) + 1
        
        new_row = {
            'Resume_ID': new_id,
            'Name': data.get('name', 'Unknown'),
            'Skills': data.get('skills', ''),
            'Experience (Years)': data.get('experience', 0),
            'Education': data.get('education', ''),
            'Certifications': data.get('certifications', ''),
            'Job Role': data.get('job_role', 'Unspecified'),
            'Recruiter Decision': data.get('decision', 'Reject'),
            'Salary Expectation ($)': data.get('salary', 0),
            'Projects Count': data.get('projects', 0),
            'AI Score (0-100)': int(data.get('ai_score', 0))
        }
        
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv('hiring_data.csv', index=False)
        
        conn = sqlite3.connect('hiring.db')
        df.tail(1).to_sql('candidates', conn, if_exists='append', index=False)
        conn.close()
        
        return jsonify({'message': 'Candidate added successfully', 'id': new_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    try:
        df = pd.read_csv('hiring_data.csv')
        stats = {
            'total_candidates': len(df),
            'hiring_rate': float((df['Recruiter Decision'] == 'Hire').mean()),
            'avg_experience': float(df['Experience (Years)'].mean()),
            'avg_salary': float(df['Salary Expectation ($)'].mean()),
            'education_dist': df['Education'].value_counts().to_dict(),
            'decision_dist': df['Recruiter Decision'].value_counts().to_dict()
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/data', methods=['GET'])
def get_data():
    try:
        conn = sqlite3.connect('hiring.db')
        df = pd.read_sql_query("SELECT * FROM candidates", conn)
        conn.close()
        return jsonify(df.to_json(orient='records'))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000, debug=True)
