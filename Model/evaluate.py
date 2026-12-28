import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score,classification_report,confusion_matrix,precision_recall_curve
from sklearn.model_selection import StratifiedKFold,cross_val_predict

def suggest_threshold(model,x_train,y_train):
    """Cut-off with the best F1 on out-of-fold training predictions (test set untouched)."""
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    proba=cross_val_predict(clone(model),x_train,y_train,cv=cv,method="predict_proba")[:,1]
    precision,recall,thresholds=precision_recall_curve(y_train,proba)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate_model(model,x_test,y_test,threshold=0.5):
    proba=model.predict_proba(x_test)[:,1]
    preds=(proba>=threshold).astype(int)
    print(f"Threshold: {threshold:.3f}  PR-AUC: {average_precision_score(y_test,proba):.3f}")
    print("Classification Report:",classification_report(y_test,preds))
    print("Confusion Matrix:",confusion_matrix(y_test,preds))


