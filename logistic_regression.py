from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np

def train_logistic_regression_fraud_detector(X, y):
    """
    Trains a Logistic Regression model to classify rides/accounts as fraudulent or genuine.
    A baseline binary classifier.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # C is the inverse regularization strength
    model = LogisticRegression(C=1.0, class_weight='balanced')
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    print("Fraud Classification Report:")
    print(classification_report(y_test, preds, zero_division=0))
    
    return model

if __name__ == "__main__":
    # Simulate a dataset where Class 1 is Fraud, Class 0 is Genuine
    # Fraud cases often possess unusual features (e.g. extremely rapid driver/passenger assignment)
    np.random.seed(0)
    genuine = np.random.randn(800, 3) + np.array([2, 5, 1])
    fraud = np.random.randn(200, 3) + np.array([5, 1, 6])
    
    X = np.vstack((genuine, fraud))
    y = np.hstack((np.zeros(800), np.ones(200)))
    
    model = train_logistic_regression_fraud_detector(X, y)
