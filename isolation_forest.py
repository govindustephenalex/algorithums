from sklearn.ensemble import IsolationForest
import numpy as np

def train_isolation_forest(data):
    """
    Trains an Isolation Forest anomaly detection model.
    It isolates observation points by randomly selecting a feature and randomly
    selecting a split value between the max and min values of the selected feature.
    Excellent for uncovering unusual, hidden algorithmic anomalies (fraud bots).
    """
    # contamination represents the proportion of outliers in the dataset
    clf = IsolationForest(max_samples=100, random_state=42, contamination=0.05)
    clf.fit(data)
    
    # 1 for inliers, -1 for outliers
    predictions = clf.predict(data)
    outliers_detected = sum(predictions == -1)
    
    print(f"Isolation Forest trained. Anomalies detected: {outliers_detected} / {len(data)}")
    
    return clf

if __name__ == "__main__":
    np.random.seed(42)
    
    # Generate 1000 normal ride behaviors
    X_normal = 0.3 * np.random.randn(1000, 2)
    
    # Generate 50 anomalous behaviors (fraudulent bots/rides)
    X_outliers = np.random.uniform(low=-4, high=4, size=(50, 2))
    
    X = np.vstack([X_normal, X_outliers])
    
    iso_model = train_isolation_forest(X)
