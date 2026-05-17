from src.logger import log_info

from sklearn.preprocessing import StandardScaler

def scale_features(X_train, X_test):

    scaler = StandardScaler()
    # --> Fit on train
    scaler.fit(X_train)
    # --> Transform
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log_info("Features scaled successfully")
    return X_train_scaled, X_test_scaled