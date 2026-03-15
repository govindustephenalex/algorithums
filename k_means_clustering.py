from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt

def train_kmeans_clustering(data, n_clusters=3):
    """
    Trains a K-Means Clustering model for Customer Experience AI.
    Groups users by traits/habits into 'k' separate, distinct clusters 
    to facilitate targeted recommendations and support.
    """
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', max_iter=300, n_init=10, random_state=0)
    
    predicted_labels = kmeans.fit_predict(data)
    
    print(f"K-Means complete with {n_clusters} clusters.")
    print(f"Cluster centers:\n{kmeans.cluster_centers_}")
    
    return kmeans, predicted_labels

if __name__ == "__main__":
    np.random.seed(0)
    # E.g. 500 customers simulated by their (Avg Rides/Month, Avg Spend/Ride)
    group_1 = np.random.randn(150, 2) + np.array([5, 12]) 
    group_2 = np.random.randn(200, 2) + np.array([30, 8])
    group_3 = np.random.randn(150, 2) + np.array([2, 50])
    
    customer_data = np.vstack((group_1, group_2, group_3))
    
    model, labels = train_kmeans_clustering(customer_data, n_clusters=3)
