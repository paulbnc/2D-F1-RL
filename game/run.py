"""
Moteur de jeu batché pour le RL : B parties en parallèle, une voiture par circuit.

- reset : génère B nouveaux circuits et place les voitures au départ.
- place : remet les voitures au départ sur les mêmes circuits.
- step : applique les actions pendant un pas dt et renvoie (crashed, finished).
  Actions (B,) chacune : throttle dans [-1, 1] (négatif = frein), steer dans [-1, 1].
  Une voiture s'arrête définitivement dès qu'un coin sort de la piste (crashed)
  ou que son centre arrive à moins de finish_radius de l'arrivée (finished).
- render : images RGB uint8 (B, 3, H, L) de l'état courant, utilisables comme observations.
- save_gif : une partie est la suite des images de la trajectoire, enregistrée en GIF.

Seules les positions et caps sont gardés à chaque pas : les images de la partie sont
recalculées à la demande, ce qui garde une mémoire minuscule même avec un grand batch.
"""
from typing import Literal

import torch
from PIL import Image

from game.objects.car import Car
from game.objects.circuit import Circuit


class Engine:

    def __init__(self,
                 circuit: Circuit,
                 car: Car,
                 profile: Literal["walker", "maze"],
                 batch_size: int,
                 finish_radius: float,
                 road_color: tuple[float, float, float],
                 off_color: tuple[float, float, float],
                 start_color: tuple[float, float, float],
                 finish_color: tuple[float, float, float],
                 car_color: tuple[float, float, float]):
        """Relie un générateur de circuits et un modèle de voiture ; couleurs dans [0, 1]."""

        self.circuit = circuit
        self.car = car
        self.profile = profile
        self.batch_size = batch_size
        self.finish_radius = finish_radius

        self.colors = (road_color, off_color, start_color, finish_color)
        self.car_color = (torch.tensor(car_color, device=car.device) * 255).round().to(torch.uint8)

        self.background = None
        self.time = None
        self.crashed = None
        self.finished = None
        self.history = None

    def reset(self) -> None:
        """Génère B nouveaux circuits, précalcule leurs images et place les voitures au départ."""

        self.circuit.generate(self.batch_size, self.profile)
        self.background = (self.circuit.render(*self.colors) * 255).round().to(torch.uint8)
        self.place()

    def place(self) -> None:
        """Remet les voitures à l'arrêt juste après la ligne de départ, chrono et historique à zéro."""

        heading = self.circuit.start_heading
        direction = torch.stack([torch.cos(heading), torch.sin(heading)], -1)
        self.car.reset(self.circuit.start + self.car.length * direction, heading)

        self.time = torch.zeros_like(heading)
        self.crashed = torch.zeros_like(heading, dtype=torch.bool)
        self.finished = torch.zeros_like(heading, dtype=torch.bool)
        self.history = [(self.car.position, self.car.heading)]

    def step(self, throttle: torch.Tensor, steer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Avance d'un pas les parties en cours avec throttle (B,) et steer (B,) ; renvoie crashed (B,) et finished (B,)."""

        running = ~(self.crashed | self.finished)
        self.car.step(throttle, steer, running)
        self.time = self.time + self.car.dt * running

        arrived = (self.car.position - self.circuit.finish).norm(dim=-1) <= self.finish_radius
        self.finished = self.finished | (running & arrived)
        self.crashed = self.crashed | (running & ~self.finished & self.car.off_track(self.circuit.track))

        self.history.append((self.car.position, self.car.heading))

        return self.crashed, self.finished

    def render(self) -> torch.Tensor:
        """Images RGB uint8 (B, 3, H, L) des circuits avec les voitures dans leur état courant."""

        return self.car.paint(self.background, self.car.position, self.car.heading, self.car_color)

    def save_gif(self, index: int, path: str, every: int, frame_duration: int) -> None:
        """Enregistre en GIF la partie numéro index, une image tous les every pas, frame_duration ms par image."""

        background = self.background[index:index + 1]
        one = slice(index, index + 1)
        frames = (
            Image.fromarray(self.car.paint(background, p[one], h[one], self.car_color)[0].permute(1, 2, 0).cpu().numpy())
            for p, h in self.history[::every]
        )

        first = next(frames)
        first.save(path, save_all=True, append_images=frames, duration=frame_duration, loop=0)
