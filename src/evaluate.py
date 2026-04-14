import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

def evaluate_model(model, test_data):

    predictions = model.predict(test_data)
    y_pred = (predictions > 0.5).astype(int).reshape(-1)

    y_true = test_data.classes

    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("outputs/confusion_matrix.png")

    report = classification_report(y_true, y_pred)
    print(report)

    with open("outputs/report.txt", "w") as f:
        f.write(report)