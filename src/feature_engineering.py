import numpy as np
from geopy.distance import geodesic
from src.logger import log_info, log_error 


def apply_feature_engineering(df):
    
    # --> Ratio Features
    df["rooms_density"] = ( df["bedrooms"] / (df["surface"] + 1) )
    df["bathrooms_per_room"] = ( df["bathrooms"] / (df["bedrooms"] + 1) )
    df["total_rooms"] = ( df["bedrooms"] + df["bathrooms"] )
    df["surface_per_room"] = ( df["surface"] / (df["bedrooms"] + 1) )
    df["floor_ratio"] = ( df["floor"] / (df["surface"] + 1) )

    # --> Interaction Features
    df["surface_bedrooms"] = ( df["surface"] * df["bedrooms"] )
    df["floor_surface"] = ( df["floor"] * df["surface"] )

    # --> Geographic Features
    # Casablanca center coordinates
    city_center = (33.5731, -7.5898)
    df["distance_center"] = df.apply(
        lambda row: geodesic( (row["latitude"], row["longitude"]), city_center).km,
        axis=1
    )

    log_info("[ok] Feature engineering applied successfully")
    return df


# --> Log Transformation Target
def log_transform_target(y_train, y_test):

    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)
    log_error("[ok] Log transformation applied")
    return y_train_log, y_test_log

# --> Reverse Log Transformation
def inverse_log_transform(y_pred_log):
    return np.expm1(y_pred_log)