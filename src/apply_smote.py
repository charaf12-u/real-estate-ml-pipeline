from imblearn.over_sampling import SMOTE
from src.logger import log_info, log_error 


def balance_classes( X_train, y_train ):

    try :
        smote = SMOTE( random_state=42 )
        X_train_balanced, y_train_balanced = smote.fit_resample( X_train, y_train )
        log_info("Classes balanced successfully with SMOTE")    
        return ( X_train_balanced, y_train_balanced )
        
    except Exception as e :
        log_error(f"Error applying SMOTE: {e}")
        