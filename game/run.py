"""
Moteur de jeu batché pour le RL : B parties en parallèle, une voiture par circuit.

- reset : génère B nouveaux circuits et place les voitures au départ.
- place : remet les voitures au départ sur les mêmes circuits.
- step : applique les actions pendant un pas dt et renvoie (crashed, finished).
  Actions (B,) chacune : throttle dans [-1, 1] (négatif = frein), steer dans [-1, 1].
  Une voiture s'arrête définitivement dès qu'un coin sort de la piste (crashed)
  ou que son centre arrive à moins de finish_radius de l'arrivée (finished).
- render : images RGB uint8 (B, 3, H, L) du circuit entier dans l'état courant.
- render_view : images RGB uint8 (B, 3, size, size) centrées sur chaque voiture (caméra qui suit),
  utilisables comme observations ; ce qui dépasse du circuit est en off_color.
- save_gif : une partie est la suite des images de la trajectoire, enregistrée en GIF.

Seuls les positions, caps et vitesses sont gardés à chaque pas : les images de la partie sont
recalculées à la demande, ce qui garde une mémoire minuscule même avec un grand batch.
"""
import math
from collections.abc import Callable
from typing import Literal

import torch
from PIL import Image, ImageDraw

from game.config import PIXELS_PER_METER
from game.objects.car import Car
from game.objects.circuit import Circuit
from game.objects.speedometer import speedometer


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
        self.off_color = (torch.tensor(off_color, device=car.device) * 255).round().to(torch.uint8)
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
        self.history = [(self.car.position, self.car.heading, self.car.speed)]

    def step(self, throttle: torch.Tensor, steer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Avance d'un pas les parties en cours avec throttle (B,) et steer (B,) ; renvoie crashed (B,) et finished (B,)."""

        running = ~(self.crashed | self.finished)
        self.car.step(throttle, steer, running)
        self.time = self.time + self.car.dt * running

        arrived = (self.car.position - self.circuit.finish).norm(dim=-1) <= self.finish_radius
        self.finished = self.finished | (running & arrived)
        self.crashed = self.crashed | (running & ~self.finished & self.car.off_track(self.circuit.track))

        self.history.append((self.car.position, self.car.heading, self.car.speed))

        return self.crashed, self.finished

    def render(self) -> torch.Tensor:
        """Images RGB uint8 (B, 3, H, L) des circuits avec les voitures dans leur état courant."""

        return self.car.paint(self.background, self.car.position, self.car.heading, self.car_color)

    def render_view(self, size: int) -> torch.Tensor:
        """Images RGB uint8 (B, 3, size, size) centrées sur chaque voiture, hors circuit en off_color."""

        B, _, H, L = self.background.shape
        corner = self.car.position.round().long() - size // 2
        offsets = torch.arange(size, device=corner.device)

        xs = corner[:, 0, None] + offsets
        ys = corner[:, 1, None] + offsets
        valid = ((ys >= 0) & (ys < H))[:, :, None] & ((xs >= 0) & (xs < L))[:, None, :]

        rows = torch.arange(B, device=corner.device)[:, None, None]
        view = self.background[rows, :, ys.clamp(0, H - 1)[:, :, None], xs.clamp(0, L - 1)[:, None, :]].permute(0, 3, 1, 2)
        view = torch.where(valid[:, None], view, self.off_color[:, None, None])

        return self.car.paint(view, self.car.position - corner, self.car.heading, self.car_color)

    def save_gif(self, index: int, path: str, every: int, frame_duration: int, reduce: int = 1, end_pause: int = 0,
                 ray_ends: Callable | None = None, ray_color: tuple[float, float, float] | None = None) -> None:
        """
        Enregistre en GIF la partie numéro index, une image tous les every pas, frame_duration ms par image, taille divisée par reduce.

        S'arrête avec cette partie, même si d'autres du lot continuent ; la dernière image reste end_pause ms de plus.
        Sous le circuit, un compteur à aiguille donne la vitesse de la voiture à cet instant, de 0 à sa vitesse de pointe.

        Si ray_color est donné, trace les rayons de la voiture : ray_ends(track, position, heading) renvoie leurs bouts (1, n, 2).
        """

        one = slice(index, index + 1)
        background = Image.fromarray(self.background[index, :, ::reduce, ::reduce].permute(1, 2, 0).cpu().numpy())
        pixels = lambda points: [tuple(p) for p in (points / reduce).tolist()]
        car_color = tuple(self.car_color.tolist())

        kmh = 3.6 / PIXELS_PER_METER
        top_speed = math.sqrt(self.car.max_accel / self.car.drag) * kmh
        board = Image.new("RGB", (background.width, background.height + background.height // 4), (25, 25, 25))
        board.paste(background)

        def draw(position: torch.Tensor, heading: torch.Tensor, speed: torch.Tensor) -> Image.Image:
            """Image du circuit avec les rayons, la voiture par-dessus et le compteur dessous."""

            frame = board.copy()
            pen = ImageDraw.Draw(frame)
            if ray_color is not None:
                center = pixels(position)[0]
                for end in pixels(ray_ends(self.circuit.track[one], position, heading)[0]):
                    pen.line([center, end], fill=tuple(round(c * 255) for c in ray_color))
            pen.polygon(pixels(self.car.corners(position, heading)[0]), fill=car_color)
            dial = speedometer(speed.item() * kmh, top_speed, frame.height - background.height, car_color)
            frame.paste(dial, ((frame.width - dial.width) // 2, background.height))

            return frame

        steps = round(self.time[index].item() / self.car.dt)
        states = self.history[:steps:every] + [self.history[steps]]
        frames = [draw(p[one], h[one], v[one]) for p, h, v in states]
        # une seule palette pour tout le GIF : en recalculer une par image prenait l'essentiel du temps
        palette = frames[0].quantize()
        first, *others = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
        durations = [frame_duration] * len(others) + [frame_duration + end_pause]
        first.save(path, save_all=True, append_images=others, duration=durations, loop=0)
