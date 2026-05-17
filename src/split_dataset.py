from src.logger import log_info, log_error
from sklearn.model_selection import train_test_split


def split_data(X, y):

    try:
        # --> Train / Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
        )

        log_info("Split done successfully")
        return X_train, X_test, y_train, y_test

    except Exception as e:
        log_error(f"An error occurred while splitting the data: {e}")
        raise