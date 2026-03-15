import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def train_linear_regression(X, y):
    """
    Trains a Linear Regression model for predicting demand (e.g., number of ride requests).
    """
    # X: Features like hour of day, day of week, weather conditions
    # y: Target (number of rides)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    
    print(f"Linear Regression Mean Squared Error: {mse:.2f}")
    return model

if __name__ == "__main__":
    # Synthetic demand dataset
    # Features: [Hour (0-23), Rain (0-1), Weekend (0-1)]
    np.random.seed(0)
    X_synth = np.random.randint(0, 24, (100, 3))
    y_synth = 5 * X_synth[:, 0] + 10 * X_synth[:, 1] + 20 * X_synth[:, 2] + np.random.normal(0, 5, 100)
    
    model = train_linear_regression(X_synth, y_synth)
    print("Model coefficients:", model.coef_)
