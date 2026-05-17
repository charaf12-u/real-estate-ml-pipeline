from src.logger import log_info, log_error
from sklearn.model_selection import train_test_split
from src.save_model import save_model
from config.config import get_engine
from src.rapport import generate_ml_report
from src.encoding import encode_categorical_features
from src.split_dataset import split_data
from src.clean import clean_data, handle_missing_values
from src.apply_smote import balance_classes
from src.feature_engineering import (
    apply_feature_engineering,log_transform_target)
from src.scale_features import scale_features
from models.train_egression import (
    evaluate_regression_model,train_linear_regression,train_random_forest )
from models.train_classification import (
    train_logistic_regression,train_random_forest_classifier,
    evaluate_classification_model,show_feature_importance)
import pandas as pd
import numpy as np


try:    

    
    log_info("Loading data from database")

    # --> get database connection and execute query
    engine = get_engine()
    df = pd.read_sql(
        "SELECT * FROM ml_schema.dataset_ml", engine
    )

    # --> check empty dataframe
    if df.empty:
        log_info("Database query returned an empty dataframe")

    df.to_csv("data/dataset.csv", index=False)
    log_info("Data loaded and saved to data/dataset.csv")
    

    # --> Load Dataset
    #df = pd.read_csv("data/dataset.csv")
    #log_info("Dataset loaded successfully")

    # --> Cleaning
    df = clean_data(df)

    # --> Handle Missing Values
    df = handle_missing_values(df)

# --> REGRESSION PART
    # --> Features
    X = df.drop(columns=[ "price", "id", "url", "price_category","price_per_m2" ])
    # --> Target
    y = df["price"]
    # --> Split Dataset
    X_train, X_test, y_train, y_test = split_data( X,   y )
    # --> Encode Categorical Features
    X_train, X_test = encode_categorical_features( X_train, X_test )

    # --> Feature Engineering
    X_train = apply_feature_engineering(X_train)
    X_test = apply_feature_engineering(X_test)

    # --> Handle Infinite Values
    X_train = X_train.replace([np.inf, -np.inf], np.nan )
    X_test = X_test.replace( [np.inf, -np.inf], np.nan)
    X_train = X_train.fillna( X_train.median())
    X_test = X_test.fillna(X_train.median())

    log_info("[ok] Infinite values handled")

    # --> Log Transform Target
    y_train, y_test = log_transform_target( y_train, y_test)

    # --> Scaling
    X_train_scaled, X_test_scaled = scale_features( X_train, X_test )

    # --> Linear Regression
    linear_model = train_linear_regression( X_train_scaled, y_train)
    evaluate_regression_model( linear_model,X_test_scaled, y_test)

    # --> Random Forest Regression
    rf_model = train_random_forest(
        X_train_scaled,
        y_train
    )
    evaluate_regression_model(
        rf_model,
        X_test_scaled,
        y_test
    )

# --> CLASSIFICATION PART
    # --> Classification Target
    y_class = df["luxury_flag"]

    # --> Features
    X_class = df.drop(
        columns=["luxury_flag","url","price_category","price","price_per_m2","id"]
    )

    # --> Split Dataset
    X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
        X_class,
        y_class,
        test_size=0.2,
        random_state=42,
        stratify=y_class
    )

    # --> Encode Categorical Features
    X_train_cls, X_test_cls = encode_categorical_features(X_train_cls,X_test_cls)

    # --> Feature Engineering
    X_train_cls = apply_feature_engineering( X_train_cls)
    X_test_cls = apply_feature_engineering(X_test_cls)

    # --> Handle Infinite Values
    X_train_cls = X_train_cls.replace([np.inf, -np.inf],np.nan)
    X_test_cls = X_test_cls.replace( [np.inf, -np.inf],np.nan )
    X_train_cls = X_train_cls.fillna( X_train_cls.median() )
    X_test_cls = X_test_cls.fillna( X_test_cls.median())

    log_info("[ok] Classification infinite values handled")

    # --> Scaling
    X_train_cls_scaled, X_test_cls_scaled = scale_features(X_train_cls, X_test_cls)

    # --> SMOTE
    X_train_balanced, y_train_balanced = balance_classes(X_train_cls_scaled, y_train_cls)

    # --> Logistic Regression Classification
    logistic_model = train_logistic_regression(X_train_balanced, y_train_balanced)
    evaluate_classification_model( logistic_model, X_test_cls_scaled, y_test_cls )

    # --> Random Forest Classification
    rf_classifier = train_random_forest_classifier( X_train_cls, y_train_cls )
    evaluate_classification_model( rf_classifier, X_test_cls, y_test_cls)

    # --> Feature Importance
    show_feature_importance( rf_classifier, X_train_cls )
    log_info("[ok] Full ML pipeline executed successfully")
    save_model(rf_classifier, "rf_classifier")
    save_model(rf_model, "rf_regressor")

    #--------------> pour raport 
    linear_results = evaluate_regression_model( linear_model, X_test_scaled,  y_test )

    rf_results = evaluate_regression_model(
        rf_model,
        X_test_scaled,
        y_test
    )

    # --> Classification Results
    logistic_results = evaluate_classification_model( logistic_model, X_test_cls_scaled, y_test_cls )
    rf_class_results = evaluate_classification_model( rf_classifier, X_test_cls, y_test_cls )

    # --> Get Top Features
    importance = list(zip(   X_train_cls.columns, rf_classifier.feature_importances_ ))
    importance = sorted( importance, key=lambda x: x[1], reverse=True )  

    generate_ml_report(

        regression_results={
            'Linear Regression': linear_results,
            'Random Forest Regression': rf_results
        },
        classification_results={
            'Logistic Regression': logistic_results,
            'Random Forest Classifier': rf_class_results
        },
        top_features=importance[:10]
    ) 



except Exception as e:
    log_error(f"Error loading data: {str(e)}")
    raise