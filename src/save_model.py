from src.logger import log_info
import joblib
import os


def save_model(model, model_name):

    # --> Create folder if not exists
    os.makedirs("Finalmodels", exist_ok=True)
    # --> Save model
    path = f"Finalmodels/{model_name}.pkl"
    joblib.dump(model, path)
    log_info(f"Model saved successfully: {path}")