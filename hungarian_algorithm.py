import numpy as np
from scipy.optimize import linear_sum_assignment

def hungarian_matching(cost_matrix):
    """
    Hungarian Algorithm implementation using scipy to match drivers and passengers optimally.
    cost_matrix: a 2D numpy array where rows could represent drivers and columns represent passengers,
                 and the values represent the "cost" (e.g., distance or ETA).
    """
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    matches = list(zip(row_ind, col_ind))
    total_cost = cost_matrix[row_ind, col_ind].sum()
    
    return matches, total_cost

if __name__ == "__main__":
    # Example matrix: 3 drivers, 3 passengers
    # Values represent estimated time of arrival (ETA) in minutes
    eta_matrix = np.array([
        [4, 1, 3],  # Driver 1's ETA to Passenger 1, 2, 3
        [2, 0, 5],  # Driver 2's ETA to Passenger 1, 2, 3
        [3, 2, 2]   # Driver 3's ETA to Passenger 1, 2, 3
    ])

    matches, min_eta = hungarian_matching(eta_matrix)
    print("Driver - Passenger Matches:", matches)
    print("Total minimal ETA:", min_eta)
