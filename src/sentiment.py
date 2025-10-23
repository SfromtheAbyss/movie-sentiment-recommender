from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

def train_classifier(X_train_vec, y_train, model_type='logreg'):
    if model_type == 'logreg':
        clf = LogisticRegression(max_iter=2000)
    elif model_type == 'svc':
        clf = LinearSVC(max_iter=5000)
    else:
        raise ValueError("model_type: 'logreg' or 'svc'")
    clf.fit(X_train_vec, y_train)
    return clf

def evaluate(clf, X_vec, y_true):
    probs = None
    try:
        probs = clf.predict_proba(X_vec)[:,1]
    except:
        pass
    preds = clf.predict(X_vec)
    metrics = {
        'accuracy': accuracy_score(y_true, preds),
        'precision': precision_score(y_true, preds, pos_label='positive'),
        'recall': recall_score(y_true, preds, pos_label='positive'),
        'f1': f1_score(y_true, preds, pos_label='positive'),
        'confusion_matrix': confusion_matrix(y_true, preds)
    }
    return metrics

def save_artifacts(clf, vectorizer, model_path="models/sentiment_model.joblib", vec_path="models/tfidf_vectorizer.joblib"):
    import os
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, model_path)
    joblib.dump(vectorizer, vec_path)