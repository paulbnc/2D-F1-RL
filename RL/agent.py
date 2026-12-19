"""
Le modèle et sa façon de conduire : construit pour l'entraînement (main.py), rechargé pour jouer contre lui (game/human_run.py).
"""
import torch

from RL.config import PARAMS
from RL.functions.observations.rays import rays
from RL.models.MLP import MLP


def build_model(params: dict[str, dict], device: torch.device) -> tuple[MLP, torch.Tensor]:
    """Modèle non entraîné et table (nb_actions, 2) des couples (throttle, steer), à partir de params (même forme que PARAMS)."""

    levels = [torch.tensor(params["Actions"][name], dtype=torch.float32, device=device) for name in ("throttles", "steers")]
    actions_table = torch.cartesian_prod(*levels)

    net = params["Modèle"]
    dim_in, dim_out = params["Observation"]["n_rays"] + 1, len(actions_table)
    layers_size = None
    if net["hidden"] is not None:
        sizes = [dim_in, *net["hidden"], dim_out]
        layers_size = list(zip(sizes, sizes[1:]))

    return MLP(dim_in, dim_out, net["nb_layers"], layers_size, getattr(torch.nn, net["activation"])).to(device), actions_table


class Agent:

    def __init__(self, path: str, device: torch.device):
        """
        Recharge un modèle enregistré par l'entraînement, avec les réglages utilisés alors (rayons, actions, réseau).

        Les anciens fichiers ne contiennent que les poids : on suppose qu'ils ont été entraînés avec les réglages de RL/config.py.
        """

        saved = torch.load(path, map_location=device, weights_only=True)
        params, weights = (saved["params"], saved["weights"]) if "params" in saved else (PARAMS, saved)

        self.model, self.actions_table = build_model(params, device)
        self.model.load_state_dict(weights)
        self.model.eval()

        self.observation = params["Observation"]
        self.action_repeat = params["Partie"]["action_repeat"]

    @torch.no_grad()
    def act(self, engine) -> tuple[torch.Tensor, torch.Tensor]:
        """Meilleure action selon le modèle, sans hasard : throttle (B,) et steer (B,), à garder action_repeat pas dt."""

        return self.actions_table[self.model(rays(engine, **self.observation)).argmax(1)].unbind(1)
