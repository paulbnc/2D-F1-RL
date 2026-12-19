"""
Génération procédurale batchée de circuits 2D.

Un circuit est un tenseur H x L : 1 = hors piste, 0 = route.
Départ et arrivée sont toujours sur un bord. La route ne se touche jamais : un seul trajet possible.

Deux profils, choisis dans generate :

- "walker" : un marcheur à cap continu. Sa courbure suit une chaîne de Markov AR(1),
  il refuse tout pas qui le rapprocherait de son propre tracé à moins de 2 * half_width + clearance,
  il erre pendant exit_after pas puis sort par le bord le plus proche. Les marcheurs bloqués
  sont rejetés et régénérés. Virages variés, mais génération lente pour les longs circuits.

- "maze" : une grille grossière de pas cell_size forme un graphe. Une marche aléatoire à boucles
  effacées (algorithme de Wilson) donne le chemin unique entre deux sommets du bord dans un arbre
  couvrant uniforme. Ce chemin est lissé puis dessiné. Les chemins de moins de min_cells sommets
  sont rejetés et régénérés. Aspect plus « grille ».

Les maths sont détaillées dans circuit.md.
"""
import math
import os
from typing import Literal

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torchvision.utils import save_image


class Circuit:

    def __init__(self,
                 H: int,
                 L: int,
                 half_width: float,
                 clearance: float,
                 step: float,
                 min_radius: float,
                 curvature_persistence: float,
                 curvature_std: float,
                 n_candidates: int,
                 lookahead: int,
                 exit_after: int,
                 exit_gain: float,
                 exit_max_angle: float,
                 max_steps: int,
                 max_attempts: int,
                 cell_size: float,
                 min_cells: int,
                 dtype: torch.dtype,
                 device: torch.device,
                 generator: torch.Generator):
        """Stocke les paramètres et précalcule les grandeurs dérivées des deux profils."""

        self.H = H
        self.L = L
        self.half_width = half_width
        self.clearance = clearance
        self.step = step
        self.min_radius = min_radius

        self.curvature_persistence = curvature_persistence
        self.curvature_std = curvature_std
        self.noise_scale = math.sqrt(1 - curvature_persistence ** 2) * curvature_std

        self.lookahead = lookahead
        self.exit_after = exit_after
        self.exit_gain = exit_gain
        self.exit_cos = math.cos(exit_max_angle)

        self.max_steps = max_steps
        self.max_attempts = max_attempts

        self.dtype = dtype
        self.device = device
        self.generator = generator

        self.reach = 2 * half_width + clearance
        self.wall = half_width + clearance
        assert step <= half_width and 2 * min_radius > self.reach + step
        self.lag = math.ceil(2 * min_radius * math.asin((self.reach + step) / (2 * min_radius)) / step) + 1
        self.straight = math.ceil(self.wall / step) + 1

        self.max_turn = step / min_radius
        self.turns = torch.linspace(-self.max_turn, self.max_turn, n_candidates, device=device)
        self.ahead = torch.arange(1, lookahead + 1, device=device)
        self.normals = torch.tensor([math.pi, 0.0, -math.pi / 2, math.pi / 2], device=device)

        self.cell_size = cell_size
        self.min_cells = min_cells
        assert cell_size >= self.reach
        self.nx = int((L - 1 - 2 * self.wall) // cell_size) + 1
        self.ny = int((H - 1 - 2 * self.wall) // cell_size) + 1
        assert self.nx >= 2 and self.ny >= 2
        self.origin = torch.tensor([(L - 1 - (self.nx - 1) * cell_size) / 2, (H - 1 - (self.ny - 1) * cell_size) / 2], device=device)
        self.outward = torch.tensor([[0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], device=device)
        self.neighbors, self.degree = self._grid_graph()
        self.sub_steps = math.ceil(cell_size / step)

        self.road_disc = self._disc(half_width)
        self.reach_disc = self._disc(self.reach)

        self.track = None
        self.start = None
        self.start_heading = None
        self.finish = None
        self.path = None

    def _disc(self, radius: float) -> torch.Tensor:
        """Décalages entiers (dx, dy) de tous les pixels d'un disque de rayon donné, forme (D, 2)."""

        k = math.ceil(radius)
        r = torch.arange(-k, k + 1, device=self.device)
        dy, dx = torch.meshgrid(r, r, indexing="ij")
        keep = dx ** 2 + dy ** 2 <= radius ** 2

        return torch.stack([dx[keep], dy[keep]], -1)

    def _flat(self, points: torch.Tensor, disc: torch.Tensor) -> torch.Tensor:
        """Indices aplatis (B, N * D) des disques centrés sur points (B, N, 2) ; hors image -> case poubelle H * L."""

        p = points.round().long().unsqueeze(-2) + disc
        x, y = p[..., 0], p[..., 1]
        inside = (x >= 0) & (x < self.L) & (y >= 0) & (y < self.H)

        return torch.where(inside, y * self.L + x, self.H * self.L).flatten(1)

    def _paint(self, points: torch.Tensor, disc: torch.Tensor, background: float, value: float) -> torch.Tensor:
        """Image (B, H, L) remplie de background, avec value sur les disques centrés sur points (B, N, 2)."""

        B = points.shape[0]
        canvas = torch.full((B, self.H * self.L + 1), background, dtype=self.dtype, device=self.device)
        canvas.scatter_(1, self._flat(points, disc), value)

        return canvas[:, :-1].view(B, self.H, self.L)

    def _rand(self, *shape: int) -> torch.Tensor:
        """Uniforme [0, 1) sur le device avec le générateur de la classe."""

        return torch.rand(*shape, device=self.device, generator=self.generator)

    def _edge_error(self, x: torch.Tensor, y: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Écart angulaire, ramené dans [-pi, pi], entre le cap theta et la normale sortante du bord le plus proche."""

        nearest = torch.stack([x, self.L - 1 - x, y, self.H - 1 - y], -1).argmin(-1)
        error = self.normals[nearest] - theta

        return torch.atan2(torch.sin(error), torch.cos(error))

    def _sample_start(self, B: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Walker : départ uniforme sur un des 4 bords (hors coins) et cap perpendiculaire vers l'intérieur."""

        side = torch.randint(0, 4, (B, 1), device=self.device, generator=self.generator)
        u = self._rand(B)

        along_x = self.reach + u * (self.L - 1 - 2 * self.reach)
        along_y = self.reach + u * (self.H - 1 - 2 * self.reach)
        zero = torch.zeros_like(u)

        x = torch.stack([along_x, along_x, zero, zero + self.L - 1], 1).gather(1, side)
        y = torch.stack([zero, zero + self.H - 1, along_y, along_y], 1).gather(1, side)
        heading = torch.tensor([math.pi / 2, -math.pi / 2, 0.0, math.pi], device=self.device)[side[:, 0]]

        return torch.cat([x, y], 1), heading

    def _desired_turn(self, kappa: torch.Tensor, pos: torch.Tensor, theta: torch.Tensor, t: int) -> torch.Tensor:
        """Walker : virage voulu (B,), courbure AR(1) + attraction vers le bord le plus proche une fois exit_after atteint."""

        pull = self.exit_gain * self._edge_error(pos[:, 0], pos[:, 1], theta) if t >= self.exit_after else 0

        return (kappa * self.max_turn + pull).clamp(-self.max_turn, self.max_turn)

    def _free_turns(self, pos: torch.Tensor, theta: torch.Tensor, stamps: torch.Tensor, t: int) -> torch.Tensor:
        """Walker : masque (B, K) des virages dont l'arc d'anticipation ne touche ni l'ancien tracé ni un bord interdit."""

        j = self.ahead
        angles = theta[:, None, None] + self.turns[None, :, None] * j
        arc = pos[:, None, None] + self.step * torch.stack([torch.cos(angles), torch.sin(angles)], -1).cumsum(2)

        cells = arc.round().long()
        x, y = cells[..., 0], cells[..., 1]

        in_image = (x >= 0) & (x < self.L) & (y >= 0) & (y < self.H)
        gone = (~in_image).int().cummax(-1).values.bool()
        interior = (x >= self.wall) & (x <= self.L - 1 - self.wall) & (y >= self.wall) & (y <= self.H - 1 - self.wall)

        exiting = t + j >= self.exit_after
        facing = torch.cos(self._edge_error(x, y, angles)) >= self.exit_cos

        seen = stamps.gather(1, torch.where(in_image, y * self.L + x, self.H * self.L).flatten(1)).view_as(x)
        far_from_track = seen >= t + j - self.lag

        free = (interior | (exiting & facing)) & far_from_track

        return torch.where(gone, exiting, free).all(-1)

    def _attempt_walker(self, B: int) -> tuple[torch.Tensor, ...]:
        """Walker : fait marcher B marcheurs en parallèle ; renvoie pistes, départs, caps, arrivées, tracés et masque de réussite."""

        start, heading = self._sample_start(B)

        path = torch.full((B, self.max_steps + 1, 2), -1e6, device=self.device)
        path[:, 0] = start
        stamps = torch.full((B, self.H * self.L + 1), torch.iinfo(torch.long).max, dtype=torch.long, device=self.device)

        pos = start.clone()
        theta = heading.clone()
        kappa = torch.zeros(B, device=self.device)
        active = torch.ones(B, dtype=torch.bool, device=self.device)
        success = torch.zeros(B, dtype=torch.bool, device=self.device)

        for t in range(self.max_steps):

            idx = self._flat(pos[:, None], self.reach_disc)
            stamps.scatter_reduce_(1, idx, torch.full_like(idx, t), reduce="amin")

            kappa = self.curvature_persistence * kappa + self.noise_scale * torch.randn(B, device=self.device, generator=self.generator)
            desired = self._desired_turn(kappa, pos, theta, t)
            ok = self._free_turns(pos, theta, stamps, t)

            best = ((self.turns - desired[:, None]).abs() + (~ok) * 1e9).argmin(1)

            if t < self.straight:
                turn = torch.zeros_like(theta)
                stuck = torch.zeros_like(active)
            else:
                turn = self.turns[best]
                stuck = ~ok.gather(1, best[:, None])[:, 0]

            move = active & ~stuck
            theta = torch.where(move, theta + turn, theta)
            pos = torch.where(move[:, None], pos + self.step * torch.stack([torch.cos(theta), torch.sin(theta)], -1), pos)
            path[:, t + 1] = torch.where(move[:, None], pos, path[:, t + 1])

            cell = pos.round()
            outside = (cell[:, 0] < 0) | (cell[:, 0] > self.L - 1) | (cell[:, 1] < 0) | (cell[:, 1] > self.H - 1)
            reached = move & outside
            success |= reached
            active = move & ~reached

            if not active.any():
                break

        finish = torch.stack([pos[:, 0].clamp(0, self.L - 1), pos[:, 1].clamp(0, self.H - 1)], -1)
        track = self._paint(path, self.road_disc, 1, 0)

        return track, start, heading, finish, path, success

    def _grid_graph(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Maze : voisins (N, 4) de chaque sommet de la grille, valides rangés en premier, et degrés (N,)."""

        idx = torch.arange(self.nx * self.ny, device=self.device)
        ix, iy = idx % self.nx, idx // self.nx

        candidates = torch.stack([idx - self.nx, idx + self.nx, idx - 1, idx + 1], 1)
        valid = torch.stack([iy > 0, iy < self.ny - 1, ix > 0, ix < self.nx - 1], 1)
        order = valid.int().argsort(dim=1, descending=True, stable=True)

        return candidates.gather(1, order), valid.sum(1)

    def _coords(self, nodes: torch.Tensor) -> torch.Tensor:
        """Maze : coordonnées de grille (ix, iy) en flottants des sommets, forme (..., 2)."""

        return torch.stack([nodes % self.nx, nodes // self.nx], -1).float()

    def _sample_boundary(self, B: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Maze : sommet uniforme sur un des 4 côtés de la grille (B,) et indice de ce côté (B,)."""

        side = torch.randint(0, 4, (B, 1), device=self.device, generator=self.generator)
        u = self._rand(B)

        along_x = (u * self.nx).long()
        along_y = (u * self.ny).long()
        zero = torch.zeros_like(along_x)

        ix = torch.stack([along_x, along_x, zero, zero + self.nx - 1], 1).gather(1, side)[:, 0]
        iy = torch.stack([zero, zero + self.ny - 1, along_y, along_y], 1).gather(1, side)[:, 0]

        return iy * self.nx + ix, side[:, 0]

    def _loop_erased_walk(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Maze : chemin à boucles effacées de source à target (B, N), complété en répétant target."""

        B = source.shape[0]
        N = self.nx * self.ny
        rows = torch.arange(B, device=self.device)

        exit_to = torch.full((B, N), -1, dtype=torch.long, device=self.device)
        current = source.clone()
        active = current != target

        while active.any():
            pick = (self._rand(B) * self.degree[current]).long()
            following = self.neighbors[current, pick]
            exit_to[rows[active], current[active]] = following[active]
            current = torch.where(active, following, current)
            active = current != target

        nodes = [source]
        while (nodes[-1] != target).any():
            nodes.append(torch.where(nodes[-1] == target, target, exit_to[rows, nodes[-1]]))

        return torch.stack(nodes, 1)

    def _maze_path(self, B: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Maze : tracé lissé en pixels (B, T, 2), départs (B, 2), caps de départ (B,), arrivées (B, 2) et nombre de sommets (B,)."""

        start, start_side = self._sample_boundary(B)
        finish, finish_side = self._sample_boundary(B)
        same = finish == start
        while same.any():
            finish[same], finish_side[same] = (v[same] for v in self._sample_boundary(B))
            same = finish == start

        nodes = self._loop_erased_walk(start, finish)
        nodes = torch.cat([nodes, finish[:, None].expand(B, 2)], 1)

        out_start = self.outward[start_side][:, None]
        out_finish = self.outward[finish_side][:, None]
        before_finish = (nodes != finish[:, None]).sum(1, keepdim=True)
        beyond = (torch.arange(nodes.shape[1], device=self.device) - before_finish).clamp(0, 2)

        body = self._coords(nodes) + out_finish * beyond[..., None]
        first = self._coords(start)[:, None]
        polyline = torch.cat([first + 2 * out_start, first + out_start, body], 1)

        u = torch.arange(self.sub_steps, device=self.device) / self.sub_steps
        a, b = polyline[:, :-1, None], polyline[:, 1:, None]
        dense = (a + (b - a) * u[:, None]).flatten(1, 2)
        dense = self.origin + self.cell_size * torch.cat([dense, polyline[:, -1:]], 1)

        k = self.sub_steps
        padded = F.pad(dense.transpose(1, 2), (k // 2, (k - 1) // 2), mode="replicate")
        path = F.avg_pool1d(padded, k, 1).transpose(1, 2)

        bound = torch.tensor([self.L - 1.0, self.H - 1.0], device=self.device)
        on_border = lambda node, out: torch.where(out < 0, 0.0, torch.where(out > 0, bound, self.origin + self.cell_size * self._coords(node)))
        heading = torch.atan2(-out_start[:, 0, 1], -out_start[:, 0, 0])

        return path, on_border(start, out_start[:, 0]), heading, on_border(finish, out_finish[:, 0]), before_finish[:, 0] + 1

    def _attempt_maze(self, B: int) -> tuple[torch.Tensor, ...]:
        """Maze : dessine B circuits labyrinthe ; même sortie que _attempt_walker, réussite si au moins min_cells sommets."""

        path, start, heading, finish, cells = self._maze_path(B)
        track = self._paint(path, self.road_disc, 1, 0)

        return track, start, heading, finish, path, cells >= self.min_cells

    def generate(self, batch_size: int, profile: Literal["walker", "maze"]) -> None:
        """Remplit self.track (B, H, L), self.start (B, 2), self.start_heading (B,), self.finish (B, 2) et self.path (B, T, 2) avec le profil choisi."""

        attempt = {"walker": self._attempt_walker, "maze": self._attempt_maze}[profile]
        parts = []
        count = 0

        for _ in range(self.max_attempts):
            *out, ok = attempt(batch_size)
            parts.append([o[ok] for o in out])
            count += int(ok.sum())
            if count >= batch_size:
                break

        assert count >= batch_size
        *parts, paths = zip(*parts)
        self.track, self.start, self.start_heading, self.finish = (torch.cat(p)[:batch_size] for p in parts)
        self.path = pad_sequence([path for part in paths for path in part][:batch_size], batch_first=True, padding_value=-1e6)

    def advance(self, position: torch.Tensor) -> torch.Tensor:
        """Avancée (B,) dans [0, 1] : longueur du tracé jusqu'à son point le plus proche de position (B, 2), sur la longueur totale."""

        x, y = self.path[..., 0], self.path[..., 1]
        inside = (x >= 0) & (x <= self.L - 1) & (y >= 0) & (y <= self.H - 1)

        lengths = self.path.diff(dim=1).norm(dim=-1) * (inside[:, 1:] & inside[:, :-1])
        travelled = F.pad(lengths.cumsum(1), (1, 0))
        nearest = (self.path - position[:, None]).norm(dim=-1).masked_fill(~inside, torch.inf).argmin(1, keepdim=True)

        return (travelled.gather(1, nearest) / travelled[:, -1:])[:, 0]

    def render(self,
               road_color: tuple[float, float, float],
               off_color: tuple[float, float, float],
               start_color: tuple[float, float, float],
               finish_color: tuple[float, float, float]) -> torch.Tensor:
        """Images RGB (B, 3, H, L) dans [0, 1] des circuits générés, départ et arrivée marqués en couleur."""

        rgb = lambda color: torch.tensor(color, device=self.device)[:, None, None]
        off = self.track.float()[:, None]
        image = off * rgb(off_color) + (1 - off) * rgb(road_color)

        for point, color in ((self.start, start_color), (self.finish, finish_color)):
            mark = self._paint(point[:, None], self.road_disc, 0, 1).bool()[:, None]
            image = torch.where(mark, rgb(color), image)

        return image

    def save_visuals(self,
                     n: int,
                     folder: str,
                     profile: Literal["walker", "maze"],
                     road_color: tuple[float, float, float],
                     off_color: tuple[float, float, float],
                     start_color: tuple[float, float, float],
                     finish_color: tuple[float, float, float]) -> None:
        """Génère n circuits du profil choisi et les enregistre en PNG (folder/circuit_i.png), départ et arrivée en couleur."""

        self.generate(n, profile)
        os.makedirs(folder, exist_ok=True)
        image = self.render(road_color, off_color, start_color, finish_color)

        for i in range(n):
            save_image(image[i], os.path.join(folder, f"circuit_{i}.png"))
