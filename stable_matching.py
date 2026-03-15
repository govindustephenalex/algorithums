def stable_matching(drivers_prefs, passengers_prefs):
    """
    Gale-Shapley Stable Matching Algorithm.
    Ensures that no driver and passenger would both rather be paired with each other 
    than their current assigned partners.
    """
    free_drivers = list(drivers_prefs.keys())
    engagements = {} # passenger -> driver
    driver_next_proposal = {d: 0 for d in drivers_prefs}

    while free_drivers:
        driver = free_drivers.pop(0)
        prefs = drivers_prefs[driver]
        
        if driver_next_proposal[driver] < len(prefs):
            passenger = prefs[driver_next_proposal[driver]]
            driver_next_proposal[driver] += 1
            
            if passenger not in engagements:
                engagements[passenger] = driver
            else:
                current_fiance = engagements[passenger]
                pass_prefs = passengers_prefs[passenger]
                
                # If passenger prefers new driver to current driver
                if pass_prefs.index(driver) < pass_prefs.index(current_fiance):
                    engagements[passenger] = driver
                    free_drivers.append(current_fiance)
                else:
                    free_drivers.append(driver)

    return {v: k for k, v in engagements.items()} # Return driver -> passenger

if __name__ == "__main__":
    drivers_preferences = {
        'D1': ['P1', 'P2', 'P3'],
        'D2': ['P2', 'P1', 'P3'],
        'D3': ['P1', 'P3', 'P2']
    }
    
    passengers_preferences = {
        'P1': ['D2', 'D1', 'D3'],
        'P2': ['D1', 'D2', 'D3'],
        'P3': ['D1', 'D2', 'D3']
    }
    
    matches = stable_matching(drivers_preferences, passengers_preferences)
    print("Stable matchings (Driver -> Passenger):", matches)
