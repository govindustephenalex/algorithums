import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import numpy as np

def train_xgboost_demand_predictor(X, y):
    """
    Trains an XGBoost tree model for predicting ride demands.
    Highly effective for tabular data typical in ride-sharing systems.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize XGBRegressor
    xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror', 
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5
    )
    
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    predictions = xgb_model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    
    print(f"XGBoost Mean Absolute Error on validation set: {mae:.2f}")
    return xgb_model

if __name__ == "__main__":
    # Synthetic geospatial and temporal data for testing
    np.random.seed(42)
    X = np.random.rand(500, 10) 
    y = np.sum(X * np.array([1, 2, -1, 0, 5, 0, -2, 3, 4, 1]), axis=1) + np.random.randn(500)
    
    model = train_xgboost_demand_predictor(X, y)
