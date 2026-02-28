from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# Carrega o dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Treina o modelo
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Avalia
acc = accuracy_score(y_test, model.predict(X_test))
print(f"Acurácia no teste: {acc:.2%}")

# Salva o modelo
os.makedirs(os.path.dirname(__file__), exist_ok=True)
joblib.dump(model, os.path.join(os.path.dirname(__file__), "model.pkl"))
print("Modelo salvo em model/model.pkl")
