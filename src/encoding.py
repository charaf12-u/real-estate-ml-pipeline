from sklearn.preprocessing import OneHotEncoder
import pandas as pd
from src.logger import log_info, log_error 

def encode_categorical_features(X_train, X_test):


    categorical_cols = [ "city", "district", "size_category" ]

    # --> Encoder
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    # --> Fit on train
    encoder.fit(X_train[categorical_cols])

    # --> Transform train
    train_encoded = encoder.transform( X_train[categorical_cols])

    # --> Transform test
    test_encoded = encoder.transform( X_test[categorical_cols] )

    # --> Encoded column names
    encoded_columns = encoder.get_feature_names_out( categorical_cols )

    # --> Convert to DataFrame
    train_encoded_df = pd.DataFrame(
        train_encoded,
        columns=encoded_columns,
        index=X_train.index
    )
    test_encoded_df = pd.DataFrame(
        test_encoded,
        columns=encoded_columns,
        index=X_test.index
    )

    # --> Drop original categorical columns
    X_train = X_train.drop(columns=categorical_cols)
    X_test = X_test.drop(columns=categorical_cols)

    # --> Concatenate encoded columns
    X_train = pd.concat( [X_train, train_encoded_df], axis=1 )
    X_test = pd.concat( [X_test, test_encoded_df], axis=1 )

    log_info("Encoding done successfully")
    return X_train, X_test