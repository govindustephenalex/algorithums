def greedy_matching(available_drivers, available_passengers, distance_func):
    """
    Greedy Algorithm for driver-passenger matching.
    Matches the closest available driver to a passenger one by one.
    """
    matched = []
    drivers = available_drivers.copy()
    
    for passenger in available_passengers:
        if not drivers:
            break
            
        best_driver = None
        min_dist = float('inf')
        
        for driver in drivers:
            dist = distance_func(driver, passenger)
            if dist < min_dist:
                min_dist = dist
                best_driver = driver
                
        if best_driver:
            matched.append({'passenger': passenger['id'], 'driver': best_driver['id'], 'distance': min_dist})
            drivers.remove(best_driver)
            
    return matched

if __name__ == "__main__":
    drivers = [{'id': 'D1', 'loc': (0,0)}, {'id': 'D2', 'loc': (2,2)}]
    passengers = [{'id': 'P1', 'loc': (1,0)}, {'id': 'P2', 'loc': (5,5)}]
    
    def calc_dist(d, p):
        return abs(d['loc'][0] - p['loc'][0]) + abs(d['loc'][1] - p['loc'][1])
        
    result = greedy_matching(drivers, passengers, calc_dist)
    print("Greedy Matches:", result)
