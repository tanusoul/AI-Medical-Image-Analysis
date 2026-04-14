from src.preprocess import load_data
from src.model import build_model
from src.train import train_model, plot_history
from src.evaluate import evaluate_model
from src.predict import predict_image
from tensorflow.keras.models import load_model

# Toggle steps
RUN_TRAINING = False
RUN_EVAL = True
RUN_PREDICT = True

if RUN_TRAINING:
    train_data, val_data, _ = load_data()
    model = build_model()
    history = train_model(model, train_data, val_data)
    plot_history(history)

if RUN_EVAL:
    _, _, test_data = load_data()
    model = load_model("models/pneumonia_model.h5")
    evaluate_model(model, test_data)

if RUN_PREDICT:
    predict_image("test_images/person99_bacteria_474.jpeg")