import tkinter as tk
import random
import time

# -------------------------
# Q-Learning Implementation
# -------------------------
class QLearningAgent:
    def __init__(self, actions, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.q_table = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.actions = actions

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)  # explore
        q_vals = [self.get_q(state, a) for a in self.actions]
        max_q = max(q_vals)
        return self.actions[q_vals.index(max_q)]

    def update(self, state, action, reward, next_state):
        old_q = self.get_q(state, action)
        max_next_q = max([self.get_q(next_state, a) for a in self.actions], default=0.0)
        new_q = old_q + self.alpha * (reward + self.gamma * max_next_q - old_q)
        self.q_table[(state, action)] = new_q

# -------------------------
# Treasure
# -------------------------
class Treasure:
    values = {"bronze": 0.03, "silver": 0.07, "gold": 0.13}
    def __init__(self, pos, kind):
        self.pos = pos
        self.kind = kind
        self.value = Treasure.values[kind]

    def decay(self):
        self.value -= 0.001
        return self.value > 0

# -------------------------
# Hunter
# -------------------------
class Hunter:
    def __init__(self, name, pos, skill, grid_size):
        self.name = name
        self.pos = pos
        self.skill = skill
        self.stamina = 1.0
        self.carrying = None
        self.memory = {"treasures": [], "hideouts": []}
        self.agent = QLearningAgent(["up","down","left","right","rest","collect"])
        self.grid_size = grid_size
        self.alive = True
        self.steps_without_stamina = 0

    def move(self, action):
        x, y = self.pos
        if action == "up": y = (y - 1) % self.grid_size
        elif action == "down": y = (y + 1) % self.grid_size
        elif action == "left": x = (x - 1) % self.grid_size
        elif action == "right": x = (x + 1) % self.grid_size
        self.pos = (x, y)
        self.stamina -= 0.02

    def rest(self):
        self.stamina = min(1.0, self.stamina + 0.01)

# -------------------------
# Knight
# -------------------------
class Knight:
    def __init__(self, pos, grid_size):
        self.pos = pos
        self.grid_size = grid_size
        self.energy = 1.0

    def move(self):
        if self.energy <= 0.2:
            self.energy += 0.1
            return
        x, y = self.pos
        self.pos = ((x + random.choice([-1,0,1])) % self.grid_size,
                    (y + random.choice([-1,0,1])) % self.grid_size)
        self.energy -= 0.05

# -------------------------
# Hideout
# -------------------------
class Hideout:
    def __init__(self, pos):
        self.pos = pos
        self.hunters = []

# -------------------------
# Grid & Simulation
# -------------------------
class EldoriaSim:
    def __init__(self, size=20, treasures=15, hunters=5, knights=3, hideouts=2):
        self.size = size
        self.treasures = []
        self.hunters = []
        self.knights = []
        self.hideouts = []
        self.canvas = None
        self.root = None
        self.finished = False

        # place treasures
        for _ in range(treasures):
            pos = (random.randrange(size), random.randrange(size))
            kind = random.choice(["bronze","silver","gold"])
            self.treasures.append(Treasure(pos, kind))

        # place hideouts
        for _ in range(hideouts):
            pos = (random.randrange(size), random.randrange(size))
            self.hideouts.append(Hideout(pos))

        # place hunters
        skills = ["navigation","endurance","stealth"]
        for i in range(hunters):
            h = Hunter(f"H{i}", (random.randrange(size), random.randrange(size)),
                       random.choice(skills), size)
            self.hunters.append(h)

        # place knights
        for _ in range(knights):
            self.knights.append(Knight((random.randrange(size), random.randrange(size)), size))

    def run(self):
        self.root = tk.Tk()
        self.root.title("Eldoria Simulation")
        self.canvas = tk.Canvas(self.root, width=self.size*20, height=self.size*20)
        self.canvas.pack()
        self.update()
        self.root.mainloop()
        # after GUI closes, print Q-tables
        self.print_q_tables()

    def update(self):
        # decay treasures
        self.treasures = [t for t in self.treasures if t.decay()]

        # move knights
        for k in self.knights:
            k.move()

        # hunters act
        for h in self.hunters:
            if not h.alive:
                continue

            state = (h.pos, h.carrying is not None)
            action = h.agent.choose_action(state)

            reward = -0.01  # default penalty to encourage efficiency
            if action in ["up","down","left","right"]:
                h.move(action)
            elif action == "rest":
                h.rest()
                reward += 0.02
            elif action == "collect":
                for t in self.treasures:
                    if t.pos == h.pos:
                        h.carrying = t
                        self.treasures.remove(t)
                        reward += t.value
                        break

            # stamina check
            if h.stamina <= 0:
                h.steps_without_stamina += 1
                if h.steps_without_stamina > 3:
                    h.alive = False
                    reward -= 1  # heavy penalty
            else:
                h.steps_without_stamina = 0

            # define next state
            next_state = (h.pos, h.carrying is not None)

            # update Q-values
            h.agent.update(state, action, reward, next_state)

        self.draw()
        if self.treasures and any(h.alive for h in self.hunters):
            self.root.after(300, self.update)
        else:
            self.finished = True
            self.root.destroy()

    def draw(self):
        self.canvas.delete("all")
        # draw grid
        for x in range(self.size):
            for y in range(self.size):
                self.canvas.create_rectangle(x*20, y*20, (x+1)*20, (y+1)*20, fill="white")

        # treasures
        for t in self.treasures:
            color = "gold" if t.kind=="gold" else ("silver" if t.kind=="silver" else "brown")
            x, y = t.pos
            self.canvas.create_oval(x*20+5,y*20+5,x*20+15,y*20+15,fill=color)

        # hideouts
        for h in self.hideouts:
            x,y = h.pos
            self.canvas.create_rectangle(x*20,y*20,(x+1)*20,(y+1)*20,fill="green")

        # knights
        for k in self.knights:
            x,y = k.pos
            self.canvas.create_rectangle(x*20,y*20,(x+1)*20,(y+1)*20,fill="red")

        # hunters
        for h in self.hunters:
            if h.alive:
                x,y = h.pos
                self.canvas.create_oval(x*20+3,y*20+3,x*20+17,y*20+17,fill="blue")

        self.root.update()

    def print_q_tables(self):
        print("\n=== Q-TABLES AFTER SIMULATION ===")
        for h in self.hunters:
            print(f"\nQ-Table for {h.name}:")
            if not h.agent.q_table:
                print("  (empty, no learning happened)")
            for (state, action), value in h.agent.q_table.items():
                print(f"State: {state}, Action: {action} => Q: {value:.3f}")

# -------------------------
# Run Simulation
# -------------------------
if __name__ == "__main__":
    sim = EldoriaSim(size=20, treasures=20, hunters=5, knights=3, hideouts=2)
    sim.run()
