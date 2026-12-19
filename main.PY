"""
python main.py           : ouvre l'interface (choix des réglages, GIF de chaque époque)
python main.py --console : entraîne sans fenêtre avec les réglages de RL/config.py
"""
import sys
from functools import partial

import torch

from game.objects.car import Car
from game.objects.circuit import Circuit
from game.run import Engine
from RL.agent import build_model
from RL.config import PARAMS
from RL.functions.observations.rays import ray_ends, rays
from RL.functions.trains.replayBufferDQN import _train_dqn_replay


def run(params: dict[str, dict], on_epoch=lambda stats: None, stop=lambda: False):
    """Construit moteur, modèle et optimiseur à partir de params (même forme que PARAMS), puis entraîne."""

    game = dict(params["Partie"])
    training = dict(params["Entraînement"])

    device = torch.device(training.pop("device"))
    seed = training.pop("seed")
    torch.manual_seed(seed)

    engine = Engine(circuit=Circuit(**params["Circuit"], dtype=torch.float32, device=device,
                                    generator=torch.Generator(device=device).manual_seed(seed)),
                    car=Car(**params["Voiture"], device=device),
                    profile=game.pop("profile"),
                    batch_size=game.pop("n_games"),
                    finish_radius=game.pop("finish_radius"),
                    **params["Couleurs"])

    model, actions_table = build_model(params, device)
    optimizer = getattr(torch.optim, training.pop("optimizer"))(model.parameters(), lr=training.pop("lr"))

    return _train_dqn_replay(engine=engine,
                             model=model,
                             observe=partial(rays, **params["Observation"]),
                             ray_ends=partial(ray_ends, **params["Observation"]),
                             actions_table=actions_table,
                             rewards=params["Récompenses"],
                             optimizer=optimizer,
                             params=params,
                             on_epoch=on_epoch,
                             stop=stop,
                             **training, **game, **params["Sorties"])


if __name__ == "__main__":
    if "--console" in sys.argv:
        run(PARAMS)
    else:
        from interface import open_interface   # ici et pas en haut : interface importe run depuis ce fichier
        open_interface()
