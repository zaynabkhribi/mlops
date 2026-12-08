
# ===== 1. Importer les bibliothèques =====
import shutil  # Supprimer un dossier existant
import mlflow.sklearn  # Enregistrer le modèle dans un dossier
import pandas as pd  # Lire et préparer les données
from sklearn.ensemble import RandomForestClassifier

# ===== 2. Lire et préparer les données =====
df = pd.read_csv("churn_data.csv")

# get_dummies : transformer les valeurs textuelles de « abonnement » en colonnes 0/1
X = pd.get_dummies(df.drop(columns=["churn"]), columns=["abonnement"])
y = df["churn"]

# ===== 3. Entraîner le modèle =====
# random_state=42 : obtenir les mêmes résultats à chaque exécution (utile en CI)
modele = RandomForestClassifier(n_estimators=100, random_state=42)
modele.fit(X, y)

# ===== 4. Enregistrer le modèle dans le dossier « model » =====
# save_model refuse d'écrire dans un dossier non vide : on supprime l'ancien dossier avant.
# Cela permet de relancer le script ou d'effectuer un deuxième build Jenkins.

shutil.rmtree("model", ignore_errors=True)

# Pas de serveur MLflow ici : on enregistre directement le modèle
# dans un dossier ordinaire, comme dans le fichier exporter_modele.py du TP5.
mlflow.sklearn.save_model(
    modele,
    "model",
    serialization_format="cloudpickle"
)

print("Modèle entraîné et enregistré dans le dossier model/")
