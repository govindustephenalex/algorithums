def knapsack_dp(weights, values, capacity):
    """
    Classic Dynamic Programming: 0/1 Knapsack Problem.
    In ride context: maximizing revenue from rides (values) given a total active time limit (capacity),
    where weights represent trip durations.
    """
    n = len(values)
    # K[i][w] holds the maximum value that can be attained with weight <= w using items up to i
    K = [[0 for _ in range(capacity + 1)] for _ in range(n + 1)]

    for i in range(n + 1):
        for w in range(capacity + 1):
            if i == 0 or w == 0:
                K[i][w] = 0
            elif weights[i-1] <= w:
                # Maximize between taking the item or not taking the item
                K[i][w] = max(values[i-1] + K[i-1][w - weights[i-1]], K[i-1][w])
            else:
                K[i][w] = K[i-1][w]
                
    return K[n][capacity]

if __name__ == '__main__':
    # Ride revenues and trip durations
    revenues = [60, 100, 120] 
    durations = [10, 20, 30]
    total_time_limit = 50
    
    max_rev = knapsack_dp(durations, revenues, total_time_limit)
    print(f"Maximum revenue using DP optimization: ${max_rev}")
