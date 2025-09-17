import random
import numpy as np
import matplotlib.pyplot as plt

# ============================
# Environment Setup
# ============================
class TreasureEnv:
    def __init__(self, grid_size=(20, 20), treasures=None):
        self.grid_size = grid_size
        self.treasures = treasures if treasures else [(10, 6), (1, 5), (14, 9), (15, 0)]
        self.reset()

    def reset(self):
        self.agent_pos = (random.randint(0, self.grid_size[0] - 1),
                          random.randint(0, self.grid_size[1] - 1))
        self.has_treasure = False
        return (self.agent_pos, self.has_treasure)

    def step(self, action):
        x, y = self.agent_pos
        if action == "up":
            x = (x - 1) % self.grid_size[0]
        elif action == "down":
            x = (x + 1) % self.grid_size[0]
        elif action == "left":
            y = (y - 1) % self.grid_size[1]
        elif action == "right":
            y = (y + 1) % self.grid_size[1]

        reward = -0.001
        done = False

        if action == "collect" and self.agent_pos in self.treasures and not self.has_treasure:
            self.has_treasure = True
            reward = 0.01

        if action == "rest" and self.has_treasure:
            reward = 0.001
            done = True

        self.agent_pos = (x, y)
        return (self.agent_pos, self.has_treasure), reward, done


# ============================
# Q-Learning Agent
# ============================
class QLearningAgent:
    def __init__(self, actions, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.q_table = {}
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        q_values = [self.get_q(state, a) for a in self.actions]
        max_q = max(q_values)
        max_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
        return random.choice(max_actions)

    def learn(self, state, action, reward, next_state):
        old_q = self.get_q(state, action)
        future_q = max([self.get_q(next_state, a) for a in self.actions], default=0.0)
        new_q = old_q + self.alpha * (reward + self.gamma * future_q - old_q)
        self.q_table[(state, action)] = new_q


# ============================
# Training with Reward Tracking
# ============================
def train_agents(episodes=500):
    env = TreasureEnv()
    hunters = [QLearningAgent(["up", "down", "left", "right", "collect", "rest"]) for _ in range(5)]
    episode_rewards = [[] for _ in hunters]  # reward history for each hunter

    for ep in range(episodes):
        for idx, hunter in enumerate(hunters):
            state = env.reset()
            done = False
            total_reward = 0

            while not done:
                action = hunter.choose_action(state)
                next_state, reward, done = env.step(action)
                hunter.learn(state, action, reward, next_state)
                state = next_state
                total_reward += reward

            episode_rewards[idx].append(total_reward)

    return hunters, episode_rewards


# ============================
# Plot Learning Graphs
# ============================
def plot_rewards(episode_rewards):
    plt.figure(figsize=(10, 6))
    for idx, rewards in enumerate(episode_rewards):
        plt.plot(rewards, label=f"Hunter {idx}")
    plt.xlabel("Episodes")
    plt.ylabel("Total Reward per Episode")
    plt.title("Q-Learning: Episode Rewards per Hunter")
    plt.legend()
    plt.grid(True)
    plt.show()


# ============================
# Main
# ============================
if __name__ == "__main__":
    hunters, episode_rewards = train_agents(episodes=1000)
    plot_rewards(episode_rewards)
