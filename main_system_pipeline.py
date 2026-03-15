import numpy as np
import warnings

# --- IMPORTING THE ALGORITHMS ---
# Because we created each algorithm as an independent module,
# we can orchestrate them here natively.

# 1. Routing & Navigation
from dijkstras_algorithm import Graph, dijkstra

# 2. Matching
from hungarian_algorithm import hungarian_matching

# 3. Demand Prediction
from random_forest import train_random_forest

# 4. Pricing & Optimization
from gradient_boosting import train_gradient_boosting

# 5. Location & GPS Tracking
from kalman_filter import KalmanFilter
from geohashing import geohash_encode

# 6. Fraud Detection
from isolation_forest import train_isolation_forest

# 7. Customer Experience AI
from k_means_clustering import train_kmeans_clustering

def run_system_pipeline():
    print("==================================================")
    print("🚀 INITIALIZING CENTRAL RIDE-HAILING AI PIPELINE 🚀")
    print("==================================================\n")

    # Step A: Data Pre-Training Phase
    print("[SYSTEM BOOT]: Training Core AI Models in the background...")
    
    # Train instances of our ML Algorithms
    X_demand, y_demand = np.random.rand(100, 5), np.random.rand(100)
    rf_demand_model = train_random_forest(X_demand, y_demand)
    
    X_price, y_price = np.random.rand(200, 4), np.random.rand(200) * 10
    gb_price_model = train_gradient_boosting(X_price, y_price)

    X_fraud = np.random.randn(500, 2)
    fraud_model = train_isolation_forest(X_fraud)

    print("\n[SYSTEM READY]: Awaiting Ride Requests...\n")
    print("--------------------------------------------------")

    # Step B: Live Request Triggered
    print("🔔 NEW RIDE REQUEST RECEIVED!")
    passenger_coords = (40.7128, -74.0060) # Simulated coord (e.g. NYC)
    
    print(f"📍 Passenger Geohash Index: {geohash_encode(*passenger_coords, precision=8)}")
    
    # Step C: Fraud Verification
    print("\n🛡️ Running Sub-System: Fraud Detection (Isolation Forest)...")
    req_behavior_signature = np.random.randn(1, 2)
    is_fraud = fraud_model.predict(req_behavior_signature)[0] == -1
    
    if is_fraud:
        print("❌ ALERT: Fraudulent activity detected. Request blocked.\n")
        return
    print("✅ Request passed security checks.")

    # Step D: Pricing Calculation
    print("\n💰 Running Sub-System: Dynamic Pricing (Gradient Boosting) & Surge AI...")
    surge_factors = np.random.rand(1, 4)
    predicted_surge = gb_price_model.predict(surge_factors)[0]
    base_fare = 15.00
    final_fare = base_fare + (predicted_surge * 1.5)
    print(f"💹 Calculated Fare based on real-time network load: ${final_fare:.2f}")

    # Step E: Matching Driver to Passenger
    print("\n🚗 Running Sub-System: Fleet Matching (Hungarian Algorithm)...")
    # Simulating 4 nearby drivers calculating ETAs to 4 pending passengers
    eta_matrix = np.random.randint(2, 15, size=(4, 4))
    matches, total_efficiency = hungarian_matching(eta_matrix)
    assigned_driver = matches[0][0]
    print(f"🤝 Match Found! Driver #{assigned_driver} assigned. Total efficiency index: {total_efficiency}")

    # Step F: Driver En-Route (GPS Tracking)
    print("\n📡 Running Sub-System: GPS Signal Processing (Kalman Filter)...")
    noisy_signals = [40.7100, 40.7112, 40.7119, 40.7125]
    kf = KalmanFilter(process_variance=1e-4, estimated_measurement_variance=0.1)
    smoothed = 0
    for sig in noisy_signals:
        smoothed = kf.update(sig)
    print(f"🛰️ Driver smoothed real-time position locked at: {smoothed:.4f}")

    # Step G: Routing Execution
    print("\n🗺️ Running Sub-System: Routing Engine (Dijkstra's Algorithm)...")
    city_graph = Graph()
    for n in ['Pickup', 'Intersection_A', 'Intersection_B', 'Dropoff']:
        city_graph.add_node(n)
        
    city_graph.add_edge('Pickup', 'Intersection_A', 3)
    city_graph.add_edge('Intersection_A', 'Intersection_B', 4)
    city_graph.add_edge('Intersection_A', 'Dropoff', 8)
    city_graph.add_edge('Intersection_B', 'Dropoff', 2)
    
    distances, _ = dijkstra(city_graph, 'Pickup')
    print(f"🏁 Route plotted. Fastest ETA to Dropoff: {distances['Dropoff']} minutes.")
    
    print("\n[RIDE IN PROGRESS...]")
    print("[RIDE COMPLETED]")

    # Step H: Post-Ride Analytics
    print("\n📊 Running Sub-System: Customer Experience Analysis...")
    print("Aggregating system logs via K-Means Clustering to update user profile...")
    X_customers = np.random.randn(50, 2)
    _, labels = train_kmeans_clustering(X_customers, n_clusters=3)
    print("📈 User archetype profile updated successfully.")
    
    print("\n==================================================")
    print("✨ PIPELINE EXECUTION COMPLETE ✨")
    print("==================================================")

if __name__ == "__main__":
    warnings.filterwarnings('ignore') # Keeps terminal output clean in mock
    run_system_pipeline()
