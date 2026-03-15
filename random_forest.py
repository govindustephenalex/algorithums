from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import numpy as np

def train_random_forest(X, y):
    """
    Trains a Random Forest model for predicting ride demands.
    Often handles non-linear relationships better than linear models.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Using a typical initial configuration for regression
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X_train, y_train)
    
    score = rf_model.score(X_test, y_test)
    print(f"Random Forest R^2 Test Score: {score:.3f}")
    
    return rf_model

if __name__ == "__main__":
    # Synthetic demand dataset
    np.random.seed(1)
    X_synth = np.random.rand(200, 5) # 5 random features representing location/time context
    y_synth = np.sin(X_synth[:, 0] * 10) + (X_synth[:, 2] ** 2) * 5 + np.random.randn(200) * 0.1
    
    rf = train_random_forest(X_synth, y_synth)
