import numpy as np

class KalmanFilter:
    """
    A simple 1D Kalman Filter execution for GPS smoothing and location tracking.
    """
    def __init__(self, process_variance, estimated_measurement_variance):
        self.process_variance = process_variance
        self.estimated_measurement_variance = estimated_measurement_variance
        
        self.posteri estimate = 0.0
        self.posteri_error_estimate = 1.0

    def update(self, measurement):
        # Time Update (Predict)
        priori_estimate = self.posteri_estimate
        priori_error_estimate = self.posteri_error_estimate + self.process_variance

        # Measurement Update (Correct)
        blending_factor = priori_error_estimate / (priori_error_estimate + self.estimated_measurement_variance)
        
        self.posteri_estimate = priori_estimate + blending_factor * (measurement - priori_estimate)
        self.posteri_error_estimate = (1 - blending_factor) * priori_error_estimate

        return self.posteri_estimate

if __name__ == "__main__":
    import random
    
    # Simulating a moving vehicle's GPS track (true position vs noisy GPS measurement)
    true_positions = [x for x in range(20)]
    noisy_measurements = [x + random.randint(-3, 3) for x in true_positions]
    
    kf = KalmanFilter(process_variance=1e-5, estimated_measurement_variance=1.0)
    
    smoothed = []
    for m in noisy_measurements:
        smoothed.append(kf.update(m))
        
    for i, (actual, noisy, clean) in enumerate(zip(true_positions, noisy_measurements, smoothed)):
        print(f"Time {i}: Actual: {actual}, GPS: {noisy:.2f}, Kalman Smoothed: {clean:.2f}")
