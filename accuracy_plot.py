import matplotlib.pyplot as plt
import joblib
from data_loader import load_dataset
from preprocessing import preprocess_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def plot_accuracy():
    model = joblib.load("models/activity_model.pkl")

    X, y = load_dataset()
    X_scaled, y_encoded, _, _ = preprocess_data(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    plt.figure()
    plt.bar(["Train Accuracy", "Test Accuracy"], [train_acc, test_acc])
    plt.title("Model Accuracy")
    plt.ylabel("Accuracy")
    plt.ylim(0,1)
    plt.show()

if __name__ == "__main__":
    plot_accuracy()