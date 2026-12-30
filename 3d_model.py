import json, math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import numpy as np

with open("./data/data_3d.json", "r") as file:
    data = json.load(file)

G = data["constants"]["G"]
print(G)

class Planet:
    def __init__(self, m, x, y, z, vx, vy, vz):
        self.m = m
        self.pos = np.array([x, y, z], dtype=float)
        self.vel = np.array([vx, vy, vz], dtype=float)
        self.acc = np.zeros(3, dtype=float)


class Modelling:
    def __init__(self, m1, m2, x1, y1, z1, v1x, v1y, v1z, x2, y2, z2, v2x, v2y, v2z):
        self.planet1 = Planet(m1, x1, y1, z1, v1x, v1y, v1z)
        self.planet2 = Planet(m2, x2, y2, z2, v2x, v2y, v2z)

        self.planet1.acc, self.planet2.acc = self._acceleration()

    def _distance(self):
        return np.linalg.norm(self.planet2.pos - self.planet1.pos)

    def _acceleration(self):
        F = G * self.planet1.m * self.planet2.m * (self.planet2.pos - self.planet1.pos) / self._distance() ** 3
        return (F / self.planet1.m, -F / self.planet2.m)

    def step(self, dt):
        self.planet1.pos = self.planet1.pos + self.planet1.vel * dt + 0.5 * self.planet1.acc * dt ** 2
        self.planet2.pos = self.planet2.pos + self.planet2.vel * dt + 0.5 * self.planet2.acc * dt ** 2

        new_acc1, new_acc2 = self._acceleration()

        self.planet1.vel = self.planet1.vel + 0.5 * (self.planet1.acc + new_acc1) * dt
        self.planet2.vel = self.planet2.vel + 0.5 * (self.planet2.acc + new_acc2) * dt

        self.planet1.acc = new_acc1
        self.planet2.acc = new_acc2

    def simulate(self, t, dt):
        steps = math.floor(t / dt)
        curr_t = 0
        self.t_hist = [0]
        self.planet1_hist = np.zeros((steps + 1, 3))
        self.planet2_hist = np.zeros((steps + 1, 3))

        self.planet1_hist[0] = self.planet1.pos
        self.planet2_hist[0] = self.planet2.pos

        for i in range(steps):
            curr_t += dt
            self.step(dt)

            self.t_hist.append(curr_t)
            self.planet1_hist[i + 1] = self.planet1.pos
            self.planet2_hist[i + 1] = self.planet2.pos

        fig, axs = plt.subplots(1, 3, figsize=(13, 4.5), subplot_kw={"projection": "3d"})

        axs[0].plot(self.planet1_hist[:, 0], self.planet1_hist[:, 1], self.planet1_hist[:, 2])
        axs[0].set_title("Body 1")

        axs[1].plot(self.planet2_hist[:, 0], self.planet2_hist[:, 1], self.planet2_hist[:, 2])
        axs[1].set_title("Body 2")

        axs[2].plot(self.planet1_hist[:, 0], self.planet1_hist[:, 1], self.planet1_hist[:, 2], label="Body 1")
        axs[2].scatter(*self.planet1_hist[0], marker="o")
        axs[2].plot(self.planet2_hist[:, 0], self.planet2_hist[:, 1], self.planet2_hist[:, 2], label="Body 2")
        axs[2].scatter(*self.planet2_hist[0], marker="o")
        axs[2].set_title("Two-Body Orbits")
        axs[2].legend()

        for ax in axs:
            ax.set_xlabel("x, m")
            ax.set_ylabel("y, m")
            ax.set_zlabel("z, m")
            ax.set_box_aspect((1, 1, 1))

        plt.tight_layout()
        plt.savefig("orbits.pdf")
        plt.show()

    def animate(self, dt, speed=1, fps=60):
        frame_dt = 1.0 / fps
        self.speed = speed
        self.paused = False
        self.time_acc = 0.0
        self.sim_time = 0.0

        p1_x, p1_y, p1_z = [self.planet1.pos[0]], [self.planet1.pos[1]], [self.planet1.pos[2]]
        p2_x, p2_y, p2_z = [self.planet2.pos[0]], [self.planet2.pos[1]], [self.planet2.pos[2]]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "3d"})
        fig.subplots_adjust(bottom=0.2)

        
        com = (self.planet1.m * self.planet1.pos + self.planet2.m * self.planet2.pos) / (
            self.planet1.m + self.planet2.m
        )
        r_lim = 1.25 * self._distance()
        ax.set_xlim(com[0] - r_lim, com[0] + r_lim)
        ax.set_ylim(com[1] - r_lim, com[1] + r_lim)
        ax.set_zlim(com[2] - r_lim, com[2] + r_lim)
        ax.set_box_aspect((1, 1, 1))

        ax.set_xlabel("x, m")
        ax.set_ylabel("y, m")
        ax.set_zlabel("z, m")
        ax.set_title("Two-Body Orbits")

        trail1, = ax.plot([], [], [], color="C0", lw=1.2, label="Body 1")
        dot1,   = ax.plot([], [], [], "o", color="C0", ms=10)
        trail2, = ax.plot([], [], [], color="C1", lw=1.2, label="Body 2")
        dot2,   = ax.plot([], [], [], "o", color="C1", ms=6)
        info_text = ax.text2D(0.02, 0.96, "", transform=ax.transAxes, va="top")
        ax.legend(loc="upper right")

        ax_slow  = fig.add_axes((0.15, 0.05, 0.20, 0.06))
        ax_pause = fig.add_axes((0.40, 0.05, 0.20, 0.06))
        ax_fast  = fig.add_axes((0.65, 0.05, 0.20, 0.06))

        self.btn_slow  = Button(ax_slow, "Slower (÷2)")
        self.btn_pause = Button(ax_pause, "Pause")
        self.btn_fast  = Button(ax_fast, "Faster (×2)")

        def slow_down(_event):
            self.speed = max(0.0625, self.speed / 2)

        def speed_up(_event):
            self.speed = min(32.0, self.speed * 2)

        def toggle_pause(_event):
            self.paused = not self.paused
            self.btn_pause.label.set_text("Play" if self.paused else "Pause")

        self.btn_slow.on_clicked(slow_down)
        self.btn_pause.on_clicked(toggle_pause)
        self.btn_fast.on_clicked(speed_up)

        def update(_frame):
            if not self.paused:
                self.time_acc += frame_dt * self.speed

                while self.time_acc >= dt:
                    self.step(dt)
                    self.sim_time += dt
                    self.time_acc -= dt
                    p1_x.append(self.planet1.pos[0])
                    p1_y.append(self.planet1.pos[1])
                    p1_z.append(self.planet1.pos[2])
                    p2_x.append(self.planet2.pos[0])
                    p2_y.append(self.planet2.pos[1])
                    p2_z.append(self.planet2.pos[2])

            trail1.set_data_3d(p1_x, p1_y, p1_z)
            dot1.set_data_3d([self.planet1.pos[0]], [self.planet1.pos[1]], [self.planet1.pos[2]])
            trail2.set_data_3d(p2_x, p2_y, p2_z)
            dot2.set_data_3d([self.planet2.pos[0]], [self.planet2.pos[1]], [self.planet2.pos[2]])

            r = self._distance()
            F = G * self.planet1.m * self.planet2.m / (r ** 2)

            status = "PAUSED" if self.paused else f"{self.speed:g}x"
            info_text.set_text(
                f"t = {self.sim_time:.2f} s  ({status})\n"
                f"r = {r:.2f} m\n"
                f"F = {F:.2e} N"
            )

            return trail1, dot1, trail2, dot2, info_text

        self.anim = FuncAnimation(
            fig, update, interval=int(frame_dt * 1000), cache_frame_data=False
        )
        plt.show()


if __name__ == "__main__":
    b1 = data["data"]["body1"]
    b2 = data["data"]["body2"]
    m = Modelling(
        m1=b1["mass"], x1=b1["x"], y1=b1["y"], z1=b1["z"],
        v1x=b1["velocity_x"], v1y=b1["velocity_y"], v1z=b1["velocity_z"],
        m2=b2["mass"], x2=b2["x"], y2=b2["y"], z2=b2["z"],
        v2x=b2["velocity_x"], v2y=b2["velocity_y"], v2z=b2["velocity_z"],
    )
    if int(input("Select the option 1 or 2:")) == 1:
        m.simulate(
            t=data["simulation"]["t"],
            dt=data["simulation"]["dt"],
        )
    else:
        m.animate(
            dt=data["simulation"]["dt"],
            fps=data["simulation"]["fps"],
        )