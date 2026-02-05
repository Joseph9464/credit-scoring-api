from flask import Flask, request, jsonify,render_template
from flask_sqlalchemy import SQLAlchemy
import pickle
import pandas as pd
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///loans.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- CHARGEMENT DU MODÈLE ---
if os.path.exists('credit_model.pkl'):
    with open('credit_model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
        model = artifacts["model"]
        features_list = artifacts["features"]
        encoders = artifacts["encoders"]
else:
    print("⚠️ Attention : Modèle 'credit_model.pkl' introuvable.")
    model = None

# --- BASE DE DONNÉES ---
class LoanRequest(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    income = db.Column(db.Float)
    loan_amount = db.Column(db.Float)
    cibil_score = db.Column(db.Integer)
    status_prediction = db.Column(db.String(20))
    probability = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# Création des tables
with app.app_context():
    db.create_all()

@app.route('/')
def home():
    # Flask va chercher 'index.html' dans le dossier 'templates'
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Modèle non chargé"}), 500

    data = request.get_json()
    
    try:
        # 1. Création DataFrame depuis le JSON
        input_df = pd.DataFrame([data])
        
        # 2. Vérification et Remplissage des colonnes manquantes
        for col in features_list:
            if col not in input_df.columns:
                return jsonify({"error": f"Champ manquant : {col}"}), 400

        # 3. Encodage des variables catégorielles (ex: education="Graduate" -> 1)
        for col, le in encoders.items():
            if col in input_df.columns and col != 'target':
                # Gestion simple des valeurs inconnues (fallback sur la première classe)
                known_values = le.classes_.tolist()
                input_df[col] = input_df[col].apply(lambda x: x if x in known_values else known_values[0])
                input_df[col] = le.transform(input_df[col])

        # 4. Ordre strict des colonnes
        final_input = input_df[features_list]

        # 5. Prédiction
        pred_idx = model.predict(final_input)[0]
        proba = model.predict_proba(final_input)[0].max()
        
        # Décodage de la réponse (0/1 -> "Rejected"/"Approved")
        decision = encoders['target'].inverse_transform([pred_idx])[0]

        # 6. Sauvegarde en Base de Données
        new_req = LoanRequest(
            income=data.get('income_annum'),
            loan_amount=data.get('loan_amount'),
            cibil_score=data.get('cibil_score'),
            status_prediction=decision,
            probability=round(proba, 4)
        )
        db.session.add(new_req)
        db.session.commit()

        return jsonify({
            "decision": decision,
            "confiance": f"{proba*100:.1f}%",
            "id_dossier": new_req.id
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/history', methods=['GET'])
def history():
    loans = LoanRequest.query.order_by(LoanRequest.id.desc()).limit(10).all()
    return jsonify([{
        "id": l.id, 
        "income": l.income, 
        "cibil": l.cibil_score, 
        "result": l.status_prediction
    } for l in loans])

if __name__ == '__main__':
    app.run(debug=True)