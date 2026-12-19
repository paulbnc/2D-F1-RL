"""
Réglages par défaut partagés par human_run et le RL.

Unités : pixels et secondes, avec PIXELS_PER_METER pixels par mètre.
Le circuit fait 1024 px soit 341 m de côté, piste de 13 m de large, virages walker d'au moins 30 m de rayon.
CAR reprend les ordres de grandeur d'une F1 : 0-100 km/h en 2,3 s, 0-200 en 5 s, pointe 340 km/h,
300 -> 100 km/h en 1,4 s, adhérence 1,8 g à l'arrêt et 5,5 g à 250 km/h, rayon de braquage 7,6 m.
HUMAN["time_scale"] accélère seulement l'affichage pour l'humain ; gif_every sous-échantillonne les GIF.
Chaque dictionnaire se passe tel quel en arguments nommés : Circuit(**CIRCUIT, dtype=..., device=..., generator=...),
Car(**CAR, device=...), Engine(circuit, car, **ENGINE, batch_size=..., **COLORS).
"""

PIXELS_PER_METER = 3.0

CIRCUIT = {
    "H": 1024,
    "L": 1024,
    "half_width": 20.0,
    "clearance": 16.0,
    "step": 2.0,
    "min_radius": 90.0,
    "curvature_persistence": 0.995,
    "curvature_std": 0.6,
    "n_candidates": 15,
    "lookahead": 120,
    "exit_after": 1500,
    "exit_gain": 0.05,
    "exit_max_angle": 0.785,
    "max_steps": 6000,
    "max_attempts": 40,
    "cell_size": 128.0,
    "min_cells": 20,
}

CAR = {
    "length": 17.0,
    "width": 6.0,
    "wheelbase": 11.0,
    "max_steer": 0.45,
    "max_accel": 38.0,
    "max_brake": 150.0,
    "drag": 0.000475,
    "base_grip": 53.0,
    "downforce": 0.0025,
    "dt": 0.016667,
}

ENGINE = {
    "profile": "walker",
    "finish_radius": 20.0,
}

COLORS = {
    "road_color": (0.35, 0.35, 0.35),
    "off_color": (0.1, 0.45, 0.1),
    "start_color": (0.1, 0.9, 0.1),
    "finish_color": (0.9, 0.1, 0.1),
    "car_color": (1.0, 0.85, 0.0),
}

HUMAN = {
    "view": 512,
    "pixels_per_meter": PIXELS_PER_METER,
    "time_scale": 2.0,
    "end_pause": 1.5,
    "gif_every": 4,
    "gif_frame_duration": 33,
    "opponent": "aucun",
}

RIVAL_COLOR = (0.2, 0.6, 1.0)

KEYS = {
    "throttle": "Up",
    "brake": "Down",
    "left": "Left",
    "right": "Right",
    "retry": "space",
    "new_circuit": "n",
    "menu": "Escape",
}
