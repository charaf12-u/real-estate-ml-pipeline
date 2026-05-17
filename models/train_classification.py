from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score,classification_report)
import pandas as pd


# --> Logistic Regression
def train_logistic_regression( X_train, y_train ):

    model = LogisticRegression( max_iter=1000)
    model.fit(X_train, y_train)
    print("[ok] Logistic Regression trained")
    return model


# --> Random Forest Classifier
def train_random_forest_classifier( X_train, y_train ):

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    print("[ok] Random Forest Classifier trained")
    return model


# --> Evaluation
def evaluate_classification_model( model, X_test, y_test ):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score( y_test, y_pred )
    precision = precision_score( y_test, y_pred )
    recall = recall_score( y_test, y_pred )
    f1 = f1_score( y_test, y_pred )
    roc_auc = roc_auc_score( y_test, y_prob )

    print("\n------->  CLASSIFICATION REPORT")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\n------->  DETAILED REPORT:\n")
    print( classification_report( y_test, y_pred ))

    return {

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": roc_auc
    }


# --> Feature Importance
def show_feature_importance( model, X_train ):

    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    })
    importance = importance.sort_values( by="importance", ascending=False )

    print("\n--------->  TOP FEATURES \n")
    print(importance.head(10))