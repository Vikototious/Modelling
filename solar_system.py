import json, math
import matplotlib.pyplot as plt
from collections import deque
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import numpy as np

class Planet:
    def __init__(self, name, m, x, y, z, vx, vy, vz, color="C0", size=6):
        self.name = name
        self.m = m
        self.pos = np.array([x, y, z], dtype=float)
        self.vel = np.array([vx, vy, vz], dtype=float)
        self.acc = np.zeros(3, dtype=float)
        self.color = color
        self.size = size


class Modelling:
    def __init__(self, bodies, G):
        self.bodies = bodies
        self.G = G
        
        
        total_mass = sum(b.m for b in self.bodies)
        v_com = sum(b.m * b.vel for b in self.bodies) / total_mass
        for b in self.bodies:
            b.vel -= v_com

        for b, acc in zip(self.bodies, self._compute_accelerations()):
            b.acc = acc

    def _distance(self):
        return np.linalg.norm(self.planet2.pos - self.planet1.pos)

    def _compute_accelerations(self):
        n = len(self.bodies)
        accs = [np.zeros(3, dtype=float) for _ in range(n)]
        
        for i in range(n):
            for j in range(i + 1, n):
                delta = self.bodies[j].pos - self.bodies[i].pos
                r = np.linalg.norm(delta)
                factor = self.G * delta / (r ** 3)
                accs[i] += factor * self.bodies[j].m
                accs[j] -= factor * self.bodies[i].m

        return accs    

    def step(self, dt):
        for b in self.bodies:
            b.pos += b.vel * dt + 0.5 * b.acc * dt ** 2

        new_accs = self._compute_accelerations()

        for b, new_acc in zip(self.bodies, new_accs):
            b.vel += 0.5 * (b.acc + new_acc) * dt
            b.acc = new_acc

    def simulate(self, t, dt):
        steps = math.floor(t / dt)
        n = len(self.bodies)
        hist = np.zeros((n, steps + 1, 3))

        for i, b in enumerate(self.bodies):
            hist[i, 0] = b.pos

        for s in range(1, steps + 1):
            self.step(dt)
            for i, b in enumerate(self.bodies):
                hist[i, s] = b.pos

        fig, axs = plt.subplots(1, 2, figsize=(13, 6), subplot_kw={"projection": "3d"})
        views = [("Inner Solar System", 1.8), ("Full Solar System", 50.0)]

        for ax, (title, lim) in zip(axs, views):
            for i, b in enumerate(self.bodies):
                ax.plot(
                    hist[i, :, 0], hist[i, :, 1], hist[i, :, 2],
                    color=b.color, lw=1.1, label=b.name,
                )
                ax.scatter(*hist[i, -1], color=b.color, s=b.size * 4)

            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_zlim(-lim, lim)
            ax.set_box_aspect((1, 1, 1))
            ax.set_xlabel("x, AU")
            ax.set_ylabel("y, AU")
            ax.set_zlabel("z, AU")
            ax.set_title(title)

        axs[1].legend(loc="upper right", fontsize=8)
        plt.tight_layout()
        plt.savefig("solar_system.pdf")
        plt.show()

    def animate(self, dt, speed=1, fps=60, trail_len=2000):
        frame_dt = 1.0 / fps
        self.speed = speed
        self.paused = False
        self.time_acc = 0.0
        self.sim_time = 0.0

        # Bounded trails per body so FPS and memory stay constant
        trails_data = [
            (
                deque([b.pos[0]], maxlen=trail_len),
                deque([b.pos[1]], maxlen=trail_len),
                deque([b.pos[2]], maxlen=trail_len),
            )
            for b in self.bodies
        ]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "3d"})
        fig.subplots_adjust(bottom=0.18)

        zoom_levels = [
            ("Inner (1.8 AU)", 1.8),
            ("Outer (32 AU)", 32.0),
            ("Full + Pluto (52 AU)", 52.0),
        ]
        self.zoom_idx = 0

        def apply_zoom():
            label, lim = zoom_levels[self.zoom_idx]
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_zlim(-lim, lim)
            ax.set_title(f"Solar System 3D — {label}")
            fig.canvas.draw_idle()

        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x, AU")
        ax.set_ylabel("y, AU")
        ax.set_zlabel("z, AU")
        apply_zoom()

        trail_lines = []
        dot_markers = []
        for b in self.bodies:
            trail, = ax.plot([], [], [], color=b.color, lw=1.0, label=b.name)
            dot,   = ax.plot([], [], [], "o", color=b.color, ms=b.size)
            trail_lines.append(trail)
            dot_markers.append(dot)

        info_text = ax.text2D(0.02, 0.96, "", transform=ax.transAxes, va="top")
        ax.legend(loc="upper right", fontsize=8)

        # Control buttons
        ax_slow  = fig.add_axes((0.08, 0.05, 0.18, 0.06))
        ax_pause = fig.add_axes((0.29, 0.05, 0.18, 0.06))
        ax_fast  = fig.add_axes((0.50, 0.05, 0.18, 0.06))
        ax_zoom  = fig.add_axes((0.71, 0.05, 0.21, 0.06))

        self.btn_slow  = Button(ax_slow, "Slower (÷2)")
        self.btn_pause = Button(ax_pause, "Pause")
        self.btn_fast  = Button(ax_fast, "Faster (×2)")
        self.btn_zoom  = Button(ax_zoom, "Switch Zoom")

        def slow_down(_event):
            self.speed = max(0.0625, self.speed / 2)

        def speed_up(_event):
            self.speed = min(64.0, self.speed * 2)

        def toggle_pause(_event):
            self.paused = not self.paused
            self.btn_pause.label.set_text("Play" if self.paused else "Pause")

        def cycle_zoom(_event):
            self.zoom_idx = (self.zoom_idx + 1) % len(zoom_levels)
            apply_zoom()

        self.btn_slow.on_clicked(slow_down)
        self.btn_pause.on_clicked(toggle_pause)
        self.btn_fast.on_clicked(speed_up)
        self.btn_zoom.on_clicked(cycle_zoom)

        def update(_frame):
            stepped = False
            if not self.paused:
                self.time_acc += frame_dt * self.speed

                while self.time_acc >= dt:
                    self.step(dt)
                    self.sim_time += dt
                    self.time_acc -= dt
                    stepped = True

            for b, (tx, ty, tz), trail, dot in zip(
                self.bodies, trails_data, trail_lines, dot_markers
            ):
                if stepped:
                    tx.append(b.pos[0])
                    ty.append(b.pos[1])
                    tz.append(b.pos[2])

                trail.set_data_3d(list(tx), list(ty), list(tz))
                dot.set_data_3d([b.pos[0]], [b.pos[1]], [b.pos[2]])

            status = "PAUSED" if self.paused else f"{self.speed:g} yr/s"
            info_text.set_text(f"t = {self.sim_time:.2f} yr  ({status})")

            return (*trail_lines, *dot_markers, info_text)

        self.anim = FuncAnimation(
            fig, update, interval=int(frame_dt * 1000), cache_frame_data=False
        )
        plt.show()


if __name__ == "__main__":
    with open("./data/solar_system.json", "r") as file:
        data = json.load(file)

    G = data["constants"]["G"]
    
    bodies = [
        Planet(
            b["name"], b["mass"],
            b["x"], b["y"], b["z"],
            b["velocity_x"], b["velocity_y"], b["velocity_z"],
            b.get("color", "C0"), b.get("size", 6),
        )
        for b in data["bodies"]
    ]
    
    m = Modelling(bodies, G)
    if int(input("Select option (1 = static 3D plot, 2 = live 3D animation): ")) == 1:
        m.simulate(
            t=data["simulation"]["t"],
            dt=data["simulation"]["dt"],
        )
    else:
        m.animate(
            dt=data["simulation"]["dt"],
            fps=data["simulation"]["fps"],
        )