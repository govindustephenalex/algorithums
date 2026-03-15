import numpy as np

class QLearningAgent:
    """
    A conceptual Reinforcement Learning (Q-learning) agent implementation.
    Can be used to optimize pricing strategies (dynamic pricing) by learning
    the optimal price multipliers based on system states.
    """
    def __init__(self, states_n, actions_n, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.q_table = np.zeros([states_n, actions_n])
        self.alpha = alpha     # Learning rate
        self.gamma = gamma     # Discount factor
        self.epsilon = epsilon # Exploration rate
        self.actions_n = actions_n

    def choose_action(self, state):
        # Epsilon-greedy action selection
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.actions_n) # Explore
        else:
            return np.argmax(self.q_table[state])   # Exploit

    def learn(self, state, action, reward, next_state):
        # Update Q-Value using the Bellman Equation
        current_q = self.q_table[state, action]
        max_future_q = np.max(self.q_table[next_state])
        
        new_q = (1 - self.alpha) * current_q + self.alpha * (reward + self.gamma * max_future_q)
        self.q_table[state, action] = new_q

if __name__ == "__main__":
    # Example state: 0=Low Demand, 1=High Demand
    # Example actions: 0=Standard Price, 1=Surge Price
    agent = QLearningAgent(states_n=2, actions_n=2)
    
    print("Simulating a small interaction environment...")
    for episode in range(100):
        # Dummy environmental logic mapping price actions to demand states over time
        state = np.random.randint(0, 2)
        action = agent.choose_action(state)
        
        # Suppose surge pricing in high demand gives high reward
        if state == 1 and action == 1:
            reward = 10
        elif state == 0 and action == 0:
            reward = 5
        else:
            reward = 0
            
        next_state = 1 if np.random.rand() > 0.5 else 0
        agent.learn(state, action, reward, next_state)
        
    print("Trained Q-Table (States x Actions):")
    print(agent.q_table)
