import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. Chargement
print("Chargement du dataset...")
try:
    # Assurez-vous que le fichier s'appelle bien ainsi dans votre dossier
    df = pd.read_csv('loan_approval_dataset.csv')
except FileNotFoundError:
    print("ERREUR : Fichier introuvable.")
    exit()

# 2. NETTOYAGE (Data Cleaning)
# On enlève les espaces dans les noms de colonnes (ex: " loan_amount" -> "loan_amount")
df.columns = df.columns.str.strip()

# On enlève les espaces dans les valeurs texte (ex: " Graduate" -> "Graduate")
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = df[col].str.strip()

# 3. Sélection des Features
# On retire 'loan_id' car ce n'est pas un critère de décision
# On retire 'loan_status' car c'est la réponse (Target)
target_col = 'loan_status'
ignore_col = 'loan_id'

features = [col for col in df.columns if col not in [target_col, ignore_col]]

X = df[features]
y = df[target_col]

print(f"Features utilisées ({len(features)}) : {features}")

# 4. Encodage (Texte -> Chiffres)
label_encoders = {}
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Encodage de la cible (Approved/Rejected)
target_le = LabelEncoder()
y = target_le.fit_transform(y)
label_encoders['target'] = target_le

# 5. Entraînement
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"✅ Modèle entraîné ! Précision : {model.score(X_test, y_test)*100:.2f}%")

# 6. Sauvegarde
artifacts = {
    "model": model,
    "features": features,
    "encoders": label_encoders
}

with open('credit_model.pkl', 'wb') as f:
    pickle.dump(artifacts, f)