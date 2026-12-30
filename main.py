import json, math
import matplotlib.pyplot as plt
import numpy as np

with open("./data.json", "r") as file:
    data = json.load(file)

G = data["constants"]["G"]
print(G)

class Planet:
    def __init__(self, m, x, y, vx, vy):
        self.m = m
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        
    def step(self, dt):
        pass
    
    
    
class Modelling:
    def __init__(self, m1, m2, x1, y1, v1x, v1y, x2, y2, v2x, v2y):
        self.planet1 = Planet(m1, x1, y1, v1x, v1y)
        self.planet2 = Planet(m2, x2, y2, v2x, v2y)
        
        (
            self.planet1.ax,
            self.planet1.ay,
            self.planet2.ax,
            self.planet2.ay
        ) = self._acceleration()
    
    
    def _distance(self):
        r = math.sqrt((self.planet1.x - self.planet2.x) ** 2 + (self.planet1.y - self.planet2.y) ** 2)
        return r
    
    def _acceleration(self):
        Fx = G * self.planet1.m * self.planet2.m * (self.planet2.x - self.planet1.x) / self._distance() ** 3
        Fy = G * self.planet1.m * self.planet2.m * (self.planet2.y - self.planet1.y) / self._distance() ** 3
        return (Fx / self.planet1.m, Fy / self.planet1.m, -Fx / self.planet2.m, -Fy / self.planet2.m)
        
    def step(self, dt):
        self.planet1.x = self.planet1.x + self.planet1.vx * dt + 0.5 * self.planet1.ax * dt ** 2
        self.planet1.y = self.planet1.y + self.planet1.vy * dt + 0.5 * self.planet1.ay * dt ** 2
        self.planet2.x = self.planet2.x + self.planet2.vx * dt + 0.5 * self.planet2.ax * dt ** 2
        self.planet2.y = self.planet2.y + self.planet2.vy * dt + 0.5 * self.planet2.ay * dt ** 2
                
        new_ax_1, new_ay_1, new_ax_2, new_ay_2 = self._acceleration()
        
        self.planet1.vx = self.planet1.vx + 0.5 * (self.planet1.ax + new_ax_1) * dt
        self.planet1.vy = self.planet1.vy + 0.5 * (self.planet1.ay + new_ay_1) * dt
        self.planet2.vx = self.planet2.vx + 0.5 * (self.planet2.ax + new_ax_2) * dt
        self.planet2.vy = self.planet2.vy + 0.5 * (self.planet2.ay + new_ay_2) * dt
        
        self.planet1.ax = new_ax_1
        self.planet1.ay = new_ay_1
        self.planet2.ax = new_ax_2
        self.planet2.ay = new_ay_2       
        
        
    def simulate(self, t, dt):
        steps = math.floor(t / dt)
        curr_t = 0
        self.t_hist = [0]
        self.planet1_hist_x = [self.planet1.x]
        self.planet1_hist_y = [self.planet1.y]
        self.planet2_hist_x = [self.planet2.x]
        self.planet2_hist_y = [self.planet2.y]
        
        for i in range(steps):
            curr_t += dt
            
            self.step(dt)
            
            self.t_hist.append(curr_t)
            self.planet1_hist_x.append(self.planet1.x)
            self.planet1_hist_y.append(self.planet1.y)
            self.planet2_hist_x.append(self.planet2.x)
            self.planet2_hist_y.append(self.planet2.y)
            

        fig, axs = plt.subplots(1, 3, figsize=(11, 4.5))
        
        axs[0].plot(self.planet1_hist_x, self.planet1_hist_y)
        axs[0].set_title("Body1")
        axs[0].set_aspect("equal")
        
        axs[1].plot(self.planet2_hist_x, self.planet2_hist_y)
        axs[1].set_title("Body2")
        axs[1].set_aspect("equal")
        
        axs[2].plot(self.planet1_hist_x, self.planet1_hist_y, label="Body 1")
        axs[2].scatter(self.planet1_hist_x[0], self.planet1_hist_y[0], marker='o')
        axs[2].plot(self.planet2_hist_x, self.planet2_hist_y, label="Body 2")
        axs[2].scatter(self.planet2_hist_x[0], self.planet2_hist_y[0], marker='o')
        axs[2].set_title("Two-Body Orbits")
        axs[2].set_aspect("equal")
        
        plt.savefig("orbits.pdf")
        plt.show()
        
if __name__ == "__main__":
    Modelling(
        m1 = data["data"]["body1"]["mass"],
        x1 = data["data"]["body1"]["x"],
        y1 = data["data"]["body1"]["y"],
        v1x = data["data"]["body1"]["velocity_x"],
        v1y = data["data"]["body1"]["velocity_y"],
        
        m2 = data["data"]["body2"]["mass"],
        x2 = data["data"]["body2"]["x"],
        y2 = data["data"]["body2"]["y"],
        v2x = data["data"]["body2"]["velocity_x"],
        v2y = data["data"]["body2"]["velocity_y"],
    ).simulate(
        t = data["simulation"]["t"],
        dt = data["simulation"]["dt"],
    )
    
    