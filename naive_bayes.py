from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

def train_naive_bayes_classifier(X, y):
    """
    Trains a Naive Bayes model. Excellent for fast, probabilistic classification tasks
    like categorizing customer support tickets or analyzing sentiment in text logic.
    Assumes all features are conditionally independent given the class.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    gnb = GaussianNB()
    gnb.fit(X_train, y_train)
    
    y_pred = gnb.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Naive Bayes Model Accuracy: {acc * 100:.2f}%")
    return gnb

if __name__ == "__main__":
    np.random.seed(42)
    # Features e.g. sentiment score, number of words, frequent keywords
    X = np.random.rand(500, 3) 
    # Class e.g. Positive Review (1) or Negative Review (0)
    Y = (X[:, 0] + X[:, 1] > 1).astype(int) 
    
    model = train_naive_bayes_classifier(X, Y)
