import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/iris.csv")
X = df[["dai_dai", "rong_dai", "dai_canh", "rong_canh"]].to_numpy()
y = df["nhan"].to_numpy()
class_names = ["setosa", "versicolor", "virginica"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

models = {
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "MLP (16, 8)": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
    ),
}

print(f"So mau train: {len(X_tr)} | So mau test: {len(X_te)}")
print("Nhan lop:", dict(enumerate(class_names)))

for name, model in models.items():
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    train_acc = model.score(X_tr, y_tr)
    test_acc = accuracy_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred)
    print(f"\n=== {name} ===")
    print(f"Train accuracy: {train_acc:.4f} | Test accuracy: {test_acc:.4f}")
    print("Confusion matrix (test):")
    print(cm)
