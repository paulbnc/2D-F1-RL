"""
Réglages par défaut de l'entraînement, regroupés par section. C'est la seule liste de paramètres :
main.py les utilise tels quels et interface.py en fait un formulaire (un champ par valeur).
Circuit, voiture et couleurs viennent de game/config.py.
"""
import math

from game import config

PARAMS = {
    "Circuit": dict(config.CIRCUIT),
    "Voiture": dict(config.CAR),
    "Partie": {
        "profile": "maze",            # walker : 30 à 80 s par génération, maze : 1 à 5 s
        "finish_radius": config.ENGINE["finish_radius"],
        "n_games": 32,                # parties en parallèle
        "max_steps": 1000,            # décisions maximum par époque
        "action_repeat": 4,           # pas dt du moteur par décision
        "new_circuits_every": [20, 1], # époques entre deux générations de circuits : à 0 % d'avancée, à 100 %
    },
    "Observation": {
        "n_rays": 15,
        "fov": math.pi,
        "max_distance": 300.0,
        "ray_step": 4.0,
    },
    "Actions": {                      # une action = un couple (throttle, steer)
        "throttles": [-1.0, 0.0, 1.0],
        "steers": [-1.0, -0.3, 0.0, 0.3, 1.0],
    },
    "Modèle": {                       # mêmes priorités que MLP : hidden, sinon nb_layers, sinon divisions par 2
        "hidden": [128, 128],
        "nb_layers": None,
        "activation": "ReLU",
    },
    "Récompenses": {
        "progress": 0.01,             # par pixel parcouru
        "speed": 0.02,                # par pixel parcouru, multiplié par vitesse / vitesse de pointe
        "crash": -1.0,
        "finish": 1.0,
        "step": -0.01,                # par décision, pour ne pas rester à l'arrêt
    },
    "Entraînement": {
        "epochs": 200,
        "N": 100000,                  # taille du replay buffer, en transitions
        "batch_size": 256,
        "updates_per_step": 1,        # pas de gradient par décision
        "target_every": 500,          # pas de gradient entre deux mises à jour du réseau cible, 1 = sans réseau cible
        "gamma": 0.98,
        "epsilon": [1.0, 0.02, 0.9],  # départ, minimum, facteur par époque
        "optimizer": "Adam",
        "lr": 0.0005,
        "device": "cpu",
        "seed": 0,
    },
    "Sorties": {
        "freq": 10,                   # époques entre deux sauvegardes (poids et GIF)
        "model_path": "checkpoints",
        "gifs_path": "gifs",
        "plots_path": "plots",        # courbes de la loss et des stats, en fin d'entraînement
        "plot_smoothing": 10,         # époques de la moyenne glissante des courbes
        # nom des poids, GIF et courbes, sans extension ; avancée moyenne pour les poids, de la partie montrée pour les GIF
        "name": " {date:%Y-%m-%d_%Hh%M}_{model}_epoch{epoch}_{progress:.0f}pct",
        "gif_game": 0,                # numéro de la partie montrée
        "gif_every": 8,               # une image tous les gif_every pas dt
        "gif_frame_duration": 60,     # ms
        "gif_end_pause": 1000,        # ms en plus sur la dernière image
        "gif_reduce": 2,              # image divisée par gif_reduce
        "ray_color": (0.3, 0.8, 1.0), # rayons vus par l'IA dans les GIF, None pour les cacher
        "verbose": True,
    },
    "Couleurs": dict(config.COLORS),
}

CHOICES = {
    "profile": ["maze", "walker"],
    "activation": ["ReLU", "LeakyReLU", "ELU", "GELU", "SiLU", "Tanh"],
    "optimizer": ["Adam", "AdamW", "RMSprop", "SGD"],
    "device": ["cpu", "mps", "cuda"],
}
