import os
import matplotlib.pyplot as plt

def train_model(model, train_data, val_data):

    os.makedirs("models", exist_ok=True)

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=2,
        steps_per_epoch=20,
        validation_steps=5
    )

    model.save("models/pneumonia_model.h5")

    return history


def plot_history(history):
    os.makedirs("outputs", exist_ok=True)

    plt.figure()
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title("Accuracy")
    plt.savefig("outputs/accuracy.png")

    plt.figure()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title("Loss")
    plt.savefig("outputs/loss.png")