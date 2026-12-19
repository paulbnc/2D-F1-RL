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
from RL.config import PARAMS
from RL.functions.observations.rays import ray_ends, rays
from RL.functions.trains.replayBufferDQN import _train_dqn_replay
from RL.models.MLP import MLP


def run(params: dict[str, dict], on_epoch=lambda stats: None, stop=lambda: False):
    """Construit moteur, modèle et optimiseur à partir de params (même forme que PARAMS), puis entraîne."""

    game, net = dict(params["Partie"]), params["Modèle"]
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

    actions_table = torch.cartesian_prod(torch.tensor(params["Actions"]["throttles"], dtype=torch.float32, device=device),
                                         torch.tensor(params["Actions"]["steers"], dtype=torch.float32, device=device))

    dim_in, dim_out = params["Observation"]["n_rays"] + 1, len(actions_table)
    layers_size = None
    if net["hidden"] is not None:
        sizes = [dim_in, *net["hidden"], dim_out]
        layers_size = list(zip(sizes, sizes[1:]))
    model = MLP(dim_in, dim_out, net["nb_layers"], layers_size, getattr(torch.nn, net["activation"])).to(device)

    optimizer = getattr(torch.optim, training.pop("optimizer"))(model.parameters(), lr=training.pop("lr"))

    return _train_dqn_replay(engine=engine,
                             model=model,
                             observe=partial(rays, **params["Observation"]),
                             ray_ends=partial(ray_ends, **params["Observation"]),
                             actions_table=actions_table,
                             rewards=params["Récompenses"],
                             optimizer=optimizer,
                             on_epoch=on_epoch,
                             stop=stop,
                             **training, **game, **params["Sorties"])


if __name__ == "__main__":
    if "--console" in sys.argv:
        run(PARAMS)
    else:
        from interface import open_interface   # ici et pas en haut : interface importe run depuis ce fichier
        open_interface()
