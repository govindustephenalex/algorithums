from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

def train_decision_tree_classifier(X, y):
    """
    Trains a Decision Tree Classifier. Highly interpretable tree-like decision
    paths predicting customer outcomes and preferences based on explicit branch rules.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Restricting depth to avoid overfitting (very common with trees)
    dtc = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=0)
    dtc.fit(X_train, y_train)
    
    y_pred = dtc.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Decision Tree Accuracy: {acc * 100:.2f}%")
    return dtc

if __name__ == "__main__":
    np.random.seed(42)
    # Features e.g. Rating, Driver Delay, Car Cleanliness logic (scaled 0-1)
    X = np.random.rand(400, 3) 
    # Outcome: Was a Support Ticket Filed? (1=Yes, 0=No)
    Y = (X[:, 1] > 0.6) | (X[:, 2] < 0.3)
    Y = Y.astype(int)
    
    model = train_decision_tree_classifier(X, Y)
