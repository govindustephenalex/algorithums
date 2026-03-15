from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

def train_svm_classifier(X, y):
    """
    Trains a Support Vector Machine (SVM) model to classify accounts or ride behaviors.
    Constructs a hyperplane optimizing the margin between classes.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # SVM using an RBF kernel which maps inputs into non-linear high dimensional space
    svm_model = SVC(kernel='rbf', gamma='scale', C=1.0)
    svm_model.fit(X_train, y_train)
    
    y_pred = svm_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"SVM Model Accuracy on Test Set: {accuracy * 100:.2f}%")
    return svm_model

if __name__ == "__main__":
    # Synthetic binary classification dataset for SVM testing
    np.random.seed(0)
    X = np.random.randn(300, 2)
    Y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0)
    
    model = train_svm_classifier(X, Y)
