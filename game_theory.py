import numpy as np

def nash_equilibrium_2x2(payoff_matrix_1, payoff_matrix_2):
    """
    A basic representation of Game Theory logic evaluating Nash Equilibria
    for a 2x2 competitive scenario (e.g., Driver A vs Driver B picking zones).
    """
    # Simply scans for pure strategy Nash Equilibria.
    equilibria = []
    
    for i in range(2):
        for j in range(2):
            p1_best_response = payoff_matrix_1[i][j] >= payoff_matrix_1[1-i][j]
            p2_best_response = payoff_matrix_2[i][j] >= payoff_matrix_2[i][1-j]
            
            if p1_best_response and p2_best_response:
                equilibria.append((i, j))
                
    return equilibria

if __name__ == "__main__":
    # Payoffs for Agent 1 and Agent 2 if they choose (Action 0, Action 1)
    # E.g., Prisoner's Dilemma
    p1 = [[-1, -5],
          [ 0, -3]]
          
    p2 = [[-1,  0],
          [-5, -3]]
          
    equilibria = nash_equilibrium_2x2(p1, p2)
    print("Found pure strategy Nash Equilibria at indices:", equilibria)
