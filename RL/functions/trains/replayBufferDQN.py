import copy
import math
import os
import time
from datetime import datetime

import torch

from RL.functions.losses.dqn import dqnLoss
from utils.log import _log
from utils.plots import plot_stats
from game.config import PIXELS_PER_METER


def _train_dqn_replay(
                    engine,
                    model,
                    observe,
                    ray_ends,
                    actions_table,
                    rewards:dict,
                    optimizer,
                    params:dict,
                    epochs:int,
                    N:int,
                    batch_size:int,
                    updates_per_step:int,
                    target_every:int,
                    gamma:float,
                    epsilon:list,
                    max_steps:int,
                    action_repeat:int,
                    new_circuits_every:list,
                    freq:int,
                    model_path:str,
                    gifs_path:str,
                    plots_path:str,
                    plot_smoothing:int,
                    name:str,
                    gif_game:int,
                    gif_every:int,
                    gif_frame_duration:int,
                    gif_end_pause:int,
                    gif_reduce:int,
                    ray_color:tuple,
                    verbose:bool=True,
                    criterion=dqnLoss,
                    on_epoch=lambda stats: None,
                    stop=lambda: False
                ):

    '''DQN avec experience replay (algorithme 1 de https://arxiv.org/pdf/1312.5602).

    Une époque = une partie par voiture, jusqu'à ce que toutes soient arrivées ou sorties, ou max_steps décisions.

    observe(engine) -> état (B, dim_in) en float
    ray_ends(track, position, heading) -> bouts des rayons, dessinés dans les GIF si ray_color n'est pas None
    actions_table (nb_actions, 2) : le couple (throttle, steer) de chaque action du modèle
    rewards : progress (par pixel parcouru), speed (par pixel, fois vitesse / vitesse de pointe),
              crash, finish, step (par décision)
    params : tous les réglages, enregistrés avec les poids pour pouvoir recharger le modèle (RL/agent.py)
    name : modèle du nom des fichiers, avec {date}, {model}, {epoch} et {progress} (avancée en %)
    epsilon : [départ, minimum, facteur multiplicatif par époque]
    target_every : pas de gradient entre deux copies du modèle dans le réseau cible (1 = pas de réseau cible)
    new_circuits_every : [début, fin], époques entre deux générations de circuits quand l'avancée moyenne vaut 0 puis 1.
              Entre les deux, début^(1-avancée) * fin^avancée : [20, 1] donne 20, 4 à mi-parcours, 1 dès 87 %.
              [10, 10] = intervalle fixe
    N : taille du replay buffer ; batch_size : transitions tirées par pas de gradient

    Chaque époque écrit son GIF et efface le précédent, sauf si l'époque du précédent est un multiple de freq.
    À la fin, ou si l'entraînement est arrêté avant, les courbes de toutes les stats vont dans plots_path.
    on_epoch(stats) est appelé à la fin de chaque époque ; stop() est testé à chaque décision.
    '''

    B = engine.batch_size
    device = actions_table.device
    nb_actions = len(actions_table)

    assert N >= B, f"le replay buffer (N={N}) doit contenir au moins une transition par partie ({B})"
    assert 0 <= gif_game < B, f"gif_game={gif_game} doit être entre 0 et {B - 1}"
    assert min(max_steps, action_repeat, *new_circuits_every, target_every, freq, gif_every, gif_reduce, plot_smoothing) >= 1, \
        "max_steps, action_repeat, new_circuits_every, target_every, freq, gif_every, gif_reduce et plot_smoothing doivent valoir au moins 1"

    date = datetime.now()   # fixée au lancement : tous les fichiers d'un entraînement ont la même

    def label(epoch:int, progress:float) -> str:
        return name.format(date=date, model=type(model).__name__, epoch=epoch, progress=100 * progress)

    label(0, 0.0)   # un modèle de nom invalide doit échouer ici, pas après la première époque

    top_speed = math.sqrt(engine.car.max_accel / engine.car.drag)

    os.makedirs(model_path, exist_ok=True)
    os.makedirs(gifs_path, exist_ok=True)

    log_file = os.path.join(model_path, "console.txt")
    _log(f"\n\nentraînement REPLAY\nmodel : {model}\noptimizer : {optimizer}", log_file, verbose)

    model.train()
    target_model = copy.deepcopy(model)
    total_updates = 0

    LOSSES = []
    history = []
    temps = []
    best_reward = -float('inf')
    previous_gif = None
    previous_best = None
    epsilon_current = epsilon[0]
    mean_progress = 0.0
    circuits_age = 0

    D = None
    D_idx = 0
    D_size = 0

    for e in range(epochs):

        s = time.time()

        first, last = new_circuits_every
        circuits_every = round(first ** (1 - mean_progress) * last ** mean_progress)
        if e == 0 or circuits_age >= circuits_every:
            engine.reset()
            circuits_age = 0
        else:
            engine.place()
        circuits_age += 1

        state = observe(engine)

        if D is None:
            D = {
                "st":   torch.zeros(N, state.shape[1], device=device),
                "at":   torch.zeros(N, dtype=torch.long, device=device),
                "rt":   torch.zeros(N, device=device),
                "st+1": torch.zeros(N, state.shape[1], device=device),
                "done": torch.zeros(N, dtype=torch.bool, device=device),
            }

        sum_loss, updates = 0, 0
        total_reward = torch.zeros(B, device=device)
        distance = torch.zeros(B, device=device)

        for _ in range(max_steps):

            running = ~(engine.crashed | engine.finished)
            if stop() or not running.any():
                break

            previous_state = state
            previous_position = engine.car.position

            with torch.no_grad():
                greedy_actions = model(previous_state).argmax(dim=1)
            random_mask = torch.rand(B, device=device) < epsilon_current
            random_actions = torch.randint(0, nb_actions, (B,), device=device)
            actions = torch.where(random_mask, random_actions, greedy_actions)

            throttle, steer = actions_table[actions].unbind(1)
            for _ in range(action_repeat):
                crashed, finished = engine.step(throttle, steer)

            state = observe(engine)
            moved = (engine.car.position - previous_position).norm(dim=1)
            # moved * vitesse et pas vitesse seule : la somme des vitesses redonne la distance, sans avantage à aller vite
            pace = moved / (action_repeat * engine.car.dt * top_speed)
            reward = (rewards["progress"] + rewards["speed"] * pace) * moved + rewards["crash"] * crashed + rewards["finish"] * finished + rewards["step"]

            distance += moved
            total_reward += reward * running

            # seules les parties en cours donnent une transition : les autres voitures sont figées
            k = int(running.sum())
            idx = (D_idx + torch.arange(k, device=device)) % N
            D["st"]  [idx] = previous_state[running]
            D["at"]  [idx] = actions[running]
            D["rt"]  [idx] = reward[running]
            D["st+1"][idx] = state[running]
            D["done"][idx] = (crashed | finished)[running]
            D_idx = (D_idx + k) % N
            D_size = min(D_size + k, N)

            if D_size >= min(batch_size, N):
                for _ in range(updates_per_step):
                    if total_updates % target_every == 0:
                        target_model.load_state_dict(model.state_dict())
                    total_updates += 1
                    idx = torch.randint(0, D_size, (batch_size,), device=device)
                    loss = criterion(
                        gamma, model, target_model,
                        previous_state=D["st"]  [idx],
                        state         =D["st+1"][idx],
                        actions       =D["at"]  [idx],
                        r             =D["rt"]  [idx],
                        done          =D["done"][idx]
                    )
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    sum_loss += loss.item()
                    updates += 1

        if stop():
            _log(f"\narrêt demandé pendant l'époque {e}", log_file, verbose)
            break

        mean_reward = total_reward.mean().item()
        progress = torch.where(engine.finished, 1.0, engine.circuit.advance(engine.car.position))
        mean_progress = progress.mean().item()
        LOSSES.append(sum_loss / max(updates, 1))

        if e % freq == 0:
            torch.save({"weights": model.state_dict(), "params": params}, os.path.join(model_path, label(e, mean_progress) + ".pth"))

        if mean_reward > best_reward:
            best_reward = mean_reward
            best = os.path.join(model_path, label(e, mean_progress) + "_best.pth")
            torch.save({"weights": model.state_dict(), "params": params}, best)
            if previous_best not in (None, best):
                os.remove(previous_best)
            previous_best = best

        gif = os.path.join(gifs_path, label(e, progress[gif_game].item()) + ".gif")
        engine.save_gif(gif_game, gif, gif_every, gif_frame_duration, gif_reduce, gif_end_pause, ray_ends, ray_color)
        if previous_gif not in (None, gif) and (e - 1) % freq != 0:
            os.remove(previous_gif)
        previous_gif = gif

        temps.append(time.time() - s)
        stats = {
            "epoch": e,
            "loss": LOSSES[-1],
            "reward": mean_reward,
            "distance": distance.mean().item(),
            "progress": mean_progress,
            "speed": (distance.sum() / engine.time.sum()).item() / PIXELS_PER_METER * 3.6,
            "finished": engine.finished.float().mean().item(),
            "crashed": engine.crashed.float().mean().item(),
            "epsilon": epsilon_current,
            "circuits_age": circuits_age,
            "circuits_every": circuits_every,
            "seconds": temps[-1],
            "remaining": sum(temps) / len(temps) * (epochs - e - 1),
            "gif": gif,
        }
        _log(f"EPOCH {e+1}/{epochs} | loss {stats['loss']:.4f} | récompense {mean_reward:.2f} | distance {stats['distance']:.0f} px"
             f" | avancée {mean_progress:.0%} | vitesse {stats['speed']:.0f} km/h"
             f" | arrivées {stats['finished']:.0%} | sorties {stats['crashed']:.0%} | epsilon {epsilon_current:.3f}"
             f" | circuits {circuits_age}/{circuits_every}"
             f" | {temps[-1]:.1f} s, reste {stats['remaining']/60:.0f} min", log_file, verbose)
        history.append(stats)
        on_epoch(stats)

        epsilon_current = max(epsilon[1], epsilon_current * epsilon[2])

    if history:
        plot = os.path.join(plots_path, label(history[-1]["epoch"], history[-1]["progress"]) + ".png")
        plot_stats(history, plot, f"{type(model).__name__}, {date:%d/%m/%Y %H:%M}, {len(history)} époques", plot_smoothing)
        _log(f"\ncourbes : {plot}", log_file, verbose)

    _log("\nentraînement terminé\n", log_file, verbose)

    return temps, LOSSES, best_reward
