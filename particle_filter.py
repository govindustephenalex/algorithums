import numpy as np
import scipy.stats

class ParticleFilter:
    """
    A simple 1D Particle Filter for non-linear location and tracking systems.
    Evaluates beliefs in positions across a set number of samples (particles).
    """
    def __init__(self, num_particles, map_size):
        self.num_particles = num_particles
        self.particles = np.random.uniform(0, map_size, num_particles)
        self.weights = np.ones(num_particles) / num_particles
        self.map_size = map_size

    def predict(self, velocity, std_pos):
        # Move particles based on estimated velocity + noise
        self.particles += velocity + np.random.randn(self.num_particles) * std_pos
        self.particles = np.clip(self.particles, 0, self.map_size)

    def update(self, measurement, std_sensor):
        # Weight particles based on how close they are to the measurement
        self.weights = scipy.stats.norm(self.particles, std_sensor).pdf(measurement)
        self.weights += 1.e-300 # Avoid zero
        self.weights /= sum(self.weights) # Normalize

    def resample(self):
        # Resamples particles proportional to their weights (Survival of the fittest)
        indices = np.random.choice(np.arange(self.num_particles), 
                                   size=self.num_particles, 
                                   p=self.weights)
        self.particles = self.particles[indices]
        self.weights.fill(1.0 / self.num_particles)

    def estimate(self):
        return np.average(self.particles, weights=self.weights)

if __name__ == "__main__":
    pf = ParticleFilter(num_particles=1000, map_size=100)
    
    # 5 time steps observing a moving vehicle
    measurements = [10, 20, 31, 40, 52]
    velocities = [10, 10, 10, 10, 10]
    
    for v, z in zip(velocities, measurements):
        pf.predict(velocity=v, std_pos=1.0)
        pf.update(measurement=z, std_sensor=2.0)
        pf.resample()
        
        pos = pf.estimate()
        print(f"Measurement: {z}, Particle Filter Estimate: {pos:.2f}")
