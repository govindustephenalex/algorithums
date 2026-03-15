from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
import numpy as np

def train_gradient_boosting(X, y):
    """
    Trains a Gradient Boosting Regressor for continuous outcomes like dynamic pricing multipliers.
    A powerful ensemble technique forming sequentially improving weak predictions.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
    
    gbr = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=1)
    gbr.fit(X_train, y_train)
    
    r2_score = gbr.score(X_test, y_test)
    print(f"Gradient Boosting Regressor R^2 Score: {r2_score:.3f}")
    
    return gbr

if __name__ == "__main__":
    np.random.seed(0)
    # Features predicting a pricing modifier
    X_sample = np.random.rand(500, 4) * 10 
    y_sample = X_sample[:, 0] * 2 + np.log1p(X_sample[:, 1]) - X_sample[:, 2] + np.random.randn(500)
    
    model = train_gradient_boosting(X_sample, y_sample)
