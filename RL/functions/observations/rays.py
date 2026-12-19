import math

import torch


def cast(track: torch.Tensor, position: torch.Tensor, heading: torch.Tensor,
         n_rays: int, fov: float, max_distance: float, ray_step: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Lance les rayons de B voitures ; renvoie la part libre (B, n_rays) dans [0, 1] et le bout (B, n_rays, 2) de chaque rayon.

    Les n_rays rayons forment un éventail de fov radians centré sur le cap. Chacun avance par pas de ray_step pixels
    jusqu'au bord de la piste ou jusqu'à max_distance (part libre = 1).

    Hors de l'image, un rayon est libre : la route ne sort de l'image qu'à l'arrivée (ou au départ, derrière),
    donc l'arrivée ressemble à une ligne droite dégagée et pas à un mur.
    """

    B, H, L = track.shape

    angles = heading[:, None] + torch.linspace(-fov / 2, fov / 2, n_rays, device=track.device)
    distances = torch.arange(1, int(max_distance / ray_step) + 1, device=track.device) * ray_step
    directions = torch.stack([torch.cos(angles), torch.sin(angles)], -1)

    cells = (position[:, None, None] + distances[:, None] * directions[:, :, None]).round().long()
    x, y = cells[..., 0], cells[..., 1]
    inside = (x >= 0) & (x < L) & (y >= 0) & (y < H)
    index = torch.where(inside, y * L + x, 0)
    free = (track.reshape(B, -1).gather(1, index.flatten(1)).view_as(x) < 0.5) | ~inside

    seen = free.int().cumprod(-1).float().mean(-1)
    ends = position[:, None] + seen[..., None] * distances[-1] * directions

    return seen, ends


def rays(engine, **settings) -> torch.Tensor:
    """État (B, n_rays + 1) dans [0, 1] : la part libre de chaque rayon (voir cast), puis vitesse / vitesse de pointe."""

    car = engine.car
    seen, _ = cast(engine.circuit.track, car.position, car.heading, **settings)
    speed = car.speed / math.sqrt(car.max_accel / car.drag)

    return torch.cat([seen, speed[:, None]], 1)


def ray_ends(track: torch.Tensor, position: torch.Tensor, heading: torch.Tensor, **settings) -> torch.Tensor:
    """Bouts (B, n_rays, 2) des rayons, pour les dessiner dans les GIF (Engine.save_gif)."""

    return cast(track, position, heading, **settings)[1]
