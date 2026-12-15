"""
Formule 1 batchée en 2D (B voitures en parallèle), unités : pixels et secondes.

État : position (B, 2), cap (B,) et vitesse (B,) toujours positive (pas de marche arrière).

Actions :
- throttle (B,) dans [-1, 1] : positif = accélérateur, négatif = frein ;
- steer (B,) dans [-1, 1] : volant, positif = à droite à l'écran.

Modèle bicyclette cinématique avec cercle d'adhérence :

- adhérence disponible : grip = base_grip + downforce * v², l'appui aérodynamique croît avec la vitesse ;
- demande latérale : v² tan(steer * max_steer) / wheelbase ;
- demande longitudinale : throttle * max_accel si throttle ≥ 0, throttle * max_brake sinon ;
- si la demande totale sqrt(latérale² + longitudinale²) dépasse grip, les deux composantes sont
  réduites dans la même proportion : freiner fort en virage fait tourner moins (sous-virage),
  mais le frein agit toujours ;
- la traînée - drag * v² s'ajoute ensuite. La vitesse de pointe vaut sqrt(max_accel / drag).

Le modèle n'a pas de masse explicite : une voiture plus légère se règle par des accélérations
(max_accel, base_grip, downforce) plus grandes.

La voiture est dessinée comme un rectangle length x width centré sur sa position.
"""
import torch


class Car:

    def __init__(self,
                 length: float,
                 width: float,
                 wheelbase: float,
                 max_steer: float,
                 max_accel: float,
                 max_brake: float,
                 drag: float,
                 base_grip: float,
                 downforce: float,
                 dt: float,
                 device: torch.device):
        """Stocke la géométrie, les paramètres physiques et le pas de temps."""

        self.length = length
        self.width = width
        self.wheelbase = wheelbase
        self.max_steer = max_steer

        self.max_accel = max_accel
        self.max_brake = max_brake
        self.drag = drag
        self.base_grip = base_grip
        self.downforce = downforce

        self.dt = dt
        self.device = device

        self.half_extent = torch.tensor([[1, 1], [1, -1], [-1, -1], [-1, 1]], device=device) * torch.tensor([length / 2, width / 2], device=device)

        self.position = None
        self.heading = None
        self.speed = None

    def reset(self, position: torch.Tensor, heading: torch.Tensor) -> None:
        """Place les voitures à position (B, 2) avec le cap heading (B,), à l'arrêt."""

        self.position = position.clone()
        self.heading = heading.clone()
        self.speed = torch.zeros_like(heading)

    def step(self, throttle: torch.Tensor, steer: torch.Tensor, active: torch.Tensor) -> None:
        """Avance d'un pas dt les voitures où active (B,) est vrai ; les autres restent figées."""

        v = self.speed
        throttle = throttle.clamp(-1, 1)
        grip = self.base_grip + self.downforce * v ** 2

        wanted_lateral = v ** 2 * torch.tan(steer.clamp(-1, 1) * self.max_steer) / self.wheelbase
        wanted_longitudinal = torch.where(throttle >= 0, throttle * self.max_accel, throttle * self.max_brake)
        demand = torch.sqrt(wanted_lateral ** 2 + wanted_longitudinal ** 2)
        scale = (grip / demand.clamp_min(1e-6)).clamp(max=1)

        lateral = wanted_lateral * scale
        longitudinal = wanted_longitudinal * scale - self.drag * v ** 2
        yaw_rate = lateral / v.clamp_min(1e-6)

        speed = (v + longitudinal * self.dt).clamp_min(0)
        heading = self.heading + yaw_rate * self.dt
        position = self.position + (speed * self.dt)[:, None] * torch.stack([torch.cos(heading), torch.sin(heading)], -1)

        self.speed = torch.where(active, speed, self.speed)
        self.heading = torch.where(active, heading, self.heading)
        self.position = torch.where(active[:, None], position, self.position)

    def corners(self, position: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
        """Coins (B, 4, 2) du rectangle de chaque voiture pour une position (B, 2) et un cap (B,) donnés."""

        cos, sin = torch.cos(heading)[:, None], torch.sin(heading)[:, None]
        dx, dy = self.half_extent[:, 0], self.half_extent[:, 1]

        return position[:, None] + torch.stack([cos * dx - sin * dy, sin * dx + cos * dy], -1)

    def off_track(self, track: torch.Tensor) -> torch.Tensor:
        """Booléen (B,) : vrai si un coin de la voiture est hors piste ou hors de l'image track (B, H, L)."""

        B, H, L = track.shape
        cells = self.corners(self.position, self.heading).round().long()
        x, y = cells[..., 0], cells[..., 1]

        inside = (x >= 0) & (x < L) & (y >= 0) & (y < H)
        index = torch.where(inside, y * L + x, 0)
        off = track.reshape(B, -1).gather(1, index) > 0.5

        return (off | ~inside).any(-1)

    def paint(self, image: torch.Tensor, position: torch.Tensor, heading: torch.Tensor, color: torch.Tensor) -> torch.Tensor:
        """Dessine le rectangle de chaque voiture de couleur color (3,) sur image (B, 3, H, L) ; renvoie une nouvelle image."""

        H, L = image.shape[-2:]
        y, x = torch.meshgrid(torch.arange(H, device=self.device), torch.arange(L, device=self.device), indexing="ij")

        dx = x - position[:, 0, None, None]
        dy = y - position[:, 1, None, None]
        cos, sin = torch.cos(heading)[:, None, None], torch.sin(heading)[:, None, None]

        along = dx * cos + dy * sin
        across = -dx * sin + dy * cos
        inside = (along.abs() <= self.length / 2) & (across.abs() <= self.width / 2)

        return torch.where(inside[:, None], color[:, None, None], image)
