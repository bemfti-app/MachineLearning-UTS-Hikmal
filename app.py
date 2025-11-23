from flask import Flask, render_template, request, jsonify
import joblib
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load model dan encoders saat aplikasi dimulai
try:
    model = joblib.load('rf_model.joblib')
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        feature_columns = pickle.load(f)
    print("✓ Model dan encoders berhasil dimuat!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    label_encoders = None
    feature_columns = None

def preprocess_input(data_dict):
    """
    Preprocess input data dari form untuk prediksi
    """
    # Buat DataFrame dari input
    df_input = pd.DataFrame([data_dict])
    
    # Encode kolom kategorikal
    for col in label_encoders.keys():
        if col in df_input.columns:
            try:
                # Coba transform dengan encoder
                df_input[col + '_encoded'] = label_encoders[col].transform(df_input[col].astype(str))
            except ValueError:
                # Jika value tidak ada di training, gunakan nilai default (0)
                df_input[col + '_encoded'] = 0
    
    # Pastikan semua kolom numerik ada
    numeric_cols = ['age', 'duration', 'campaign', 'pdays', 'previous', 
                    'emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 
                    'euribor3m', 'nr.employed']
    
    for col in numeric_cols:
        if col not in df_input.columns:
            df_input[col] = 0
        else:
            # Konversi ke tipe numerik
            df_input[col] = pd.to_numeric(df_input[col], errors='coerce').fillna(0)
    
    # Siapkan features sesuai urutan feature_columns
    X = pd.DataFrame()
    for col in feature_columns:
        if col in df_input.columns:
            X[col] = df_input[col]
        else:
            X[col] = 0
    
    return X[feature_columns]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil data dari form
        data = {
            'age': int(request.form.get('age', 0)),
            'job': request.form.get('job', ''),
            'marital': request.form.get('marital', ''),
            'education': request.form.get('education', ''),
            'default': request.form.get('default', 'no'),
            'housing': request.form.get('housing', 'no'),
            'loan': request.form.get('loan', 'no'),
            'contact': request.form.get('contact', 'telephone'),
            'month': request.form.get('month', 'may'),
            'day_of_week': request.form.get('day_of_week', 'mon'),
            'duration': int(request.form.get('duration', 0)),
            'campaign': int(request.form.get('campaign', 1)),
            'pdays': int(request.form.get('pdays', 999)),
            'previous': int(request.form.get('previous', 0)),
            'poutcome': request.form.get('poutcome', 'nonexistent'),
            'emp.var.rate': float(request.form.get('emp_var_rate', 1.1)),
            'cons.price.idx': float(request.form.get('cons_price_idx', 93.994)),
            'cons.conf.idx': float(request.form.get('cons_conf_idx', -36.4)),
            'euribor3m': float(request.form.get('euribor3m', 4.857)),
            'nr.employed': float(request.form.get('nr_employed', 5191.0))
        }
        
        # Preprocess input
        X = preprocess_input(data)
        
        # Prediksi
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0]
        
        result = {
            'prediction': 'yes' if prediction == 1 else 'no',
            'prediction_label': 'Subscribe (Ya)' if prediction == 1 else 'Tidak Subscribe (Tidak)',
            'probability_no': float(probability[0]) * 100,
            'probability_yes': float(probability[1]) * 100,
            'success': True
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

