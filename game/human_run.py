"""
Pilotage humain, seul ou contre un modèle entraîné (pas utilisé par l'entraînement).

Les valeurs initiales du menu viennent de game/config.py, partagé avec le RL.
Un menu permet de régler la génération des circuits, la voiture, la partie et les couleurs,
puis le bouton Jouer lance la partie. La fenêtre affiche Engine.render_view : une caméra de view x view
pixels placée derrière la voiture, qui pointe toujours vers le haut. Les GIF montrent le circuit entier.

Duel : choisir un modèle de checkpoints/ dans le champ opponent. Les deux voitures partent ensemble sur le même circuit,
avec la même physique, et se traversent. La partie dure jusqu'à l'arrivée ou la sortie de piste du joueur.
Gagne le premier arrivé ; si les deux sortent de la piste, celui qui est allé le plus loin.

Touches : flèche haut = accélérer, bas = freiner, gauche / droite = tourner,
espace = recommencer sur le même circuit, n = nouveau circuit, Échap = retour au menu.
Chaque partie terminée (arrivée ou sortie de piste) est enregistrée en GIF,
puis le menu revient après end_pause secondes.

La physique suit le temps réel multiplié par time_scale (2 = deux fois plus vite) : à chaque affichage, le moteur fait
autant de pas dt que le temps écoulé depuis l'affichage précédent, quel que soit le coût du rendu.

Lancer depuis la racine du projet : python -m game.human_run
"""
import glob
import os
import threading
import time
import tkinter as tk
from collections.abc import Callable
from pickle import UnpicklingError
from tkinter import colorchooser, messagebox

import torch

from game import config
from game.objects.car import Car
from game.objects.circuit import Circuit
from game.run import Engine
from RL.agent import Agent

NO_OPPONENT = config.HUMAN["opponent"]


def to_hex(color: tuple[float, float, float]) -> str:
    """Couleur (r, g, b) dans [0, 1] vers le format Tk #rrggbb."""

    return "#" + "".join(f"{round(c * 255):02x}" for c in color)


def build_engine(params: dict[str, dict[str, int | float | str]],
                 colors: dict[str, tuple[float, float, float]],
                 dtype: torch.dtype,
                 device: torch.device) -> Engine:
    """Construit circuit, voiture et moteur (une seule partie) à partir des valeurs du menu."""

    generator = torch.Generator(device=device)
    generator.seed()

    circuit = Circuit(**params["Circuit"], dtype=dtype, device=device, generator=generator)
    car = Car(**params["Voiture"], device=device)

    return Engine(circuit=circuit,
                  car=car,
                  profile=params["Partie"]["profile"],
                  batch_size=1,
                  finish_radius=params["Partie"]["finish_radius"],
                  **colors)


def build_rival(engine: Engine,
                params: dict[str, dict[str, int | float | str]],
                colors: dict[str, tuple[float, float, float]],
                rival_color: tuple[float, float, float]) -> Engine:
    """Moteur de l'adversaire : sa propre voiture, sur le circuit de engine."""

    rival = Engine(circuit=engine.circuit,
                   car=Car(**params["Voiture"], device=engine.car.device),
                   profile=engine.profile,
                   batch_size=1,
                   finish_radius=engine.finish_radius,
                   **{**colors, "car_color": rival_color})
    rival.follow(engine)

    return rival


def list_models(folder: str) -> list[str]:
    """Chemins des modèles de folder et de ses sous-dossiers : les _best d'abord, puis du plus récent au plus ancien."""

    paths = glob.glob(os.path.join(folder, "**", "*.pth"), recursive=True)

    return sorted(paths, key=lambda path: (path.endswith("_best.pth"), os.path.getmtime(path)), reverse=True)


def duel_result(engine: Engine, rival: Engine) -> str:
    """Résultat pour le joueur une fois sa partie finie : le premier arrivé gagne, sinon celui qui va le plus loin."""

    if rival.finished[0]:
        return "DÉFAITE"
    if engine.finished[0]:
        return "VICTOIRE"
    if not rival.crashed[0]:
        return "DÉFAITE"

    mine, other = (e.circuit.advance(e.car.position)[0] for e in (engine, rival))

    return "VICTOIRE" if mine > other else "DÉFAITE"


def show_menu(root: tk.Tk,
              params: dict[str, dict[str, int | float | str]],
              colors: dict[str, tuple[float, float, float]],
              keys: dict[str, str],
              gif_folder: str,
              model_folder: str,
              dtype: torch.dtype,
              device: torch.device) -> None:
    """Affiche le menu : un champ par paramètre, une pastille cliquable par couleur et le bouton Jouer."""

    frame = tk.Frame(root, padx=16, pady=16)
    frame.pack()

    fields = {}
    for column, (section, values) in enumerate(params.items()):

        box = tk.LabelFrame(frame, text=section, padx=8, pady=8)
        box.grid(row=0, column=column, sticky="n", padx=8)

        for row, (name, value) in enumerate(values.items()):
            tk.Label(box, text=name).grid(row=row, column=0, sticky="w")
            variable = tk.StringVar(value=str(value))
            if name == "profile":
                tk.OptionMenu(box, variable, "walker", "maze").grid(row=row, column=1, sticky="ew")
            elif name == "opponent":
                tk.OptionMenu(box, variable, NO_OPPONENT, *list_models(model_folder)).grid(row=row, column=1, sticky="ew")
            else:
                tk.Entry(box, textvariable=variable, width=10).grid(row=row, column=1)
            fields[section, name] = (variable, type(value))

    chosen = dict(colors)
    palette = tk.LabelFrame(frame, text="Couleurs", padx=8, pady=8)
    palette.grid(row=0, column=len(params), sticky="n", padx=8)

    def pick(name: str, swatch: tk.Label) -> None:
        """Ouvre le sélecteur de couleur et met à jour la pastille."""

        rgb, _ = colorchooser.askcolor(initialcolor=to_hex(chosen[name]), parent=root)
        if rgb is not None:
            chosen[name] = tuple(c / 255 for c in rgb)
            swatch.configure(bg=to_hex(chosen[name]))

    for row, name in enumerate(chosen):
        tk.Label(palette, text=name).grid(row=row, column=0, sticky="w")
        swatch = tk.Label(palette, width=4, bg=to_hex(chosen[name]), relief="ridge", cursor="hand2")
        swatch.grid(row=row, column=1, pady=2)
        swatch.bind("<Button-1>", lambda event, name=name, swatch=swatch: pick(name, swatch))

    def launch() -> None:
        """Lit le menu, construit le moteur, génère un circuit et lance la partie ; affiche l'erreur sinon."""

        try:
            values = {section: {name: fields[section, name][1](fields[section, name][0].get()) for name in names} for section, names in params.items()}
            game_colors = {name: color for name, color in chosen.items() if name != "rival_color"}
            engine = build_engine(values, game_colors, dtype, device)
            engine.reset()
        except (ValueError, AssertionError, TypeError) as error:
            messagebox.showerror("Paramètres invalides",
                                 f"{type(error).__name__} {error}\n\nContraintes : step ≤ half_width, "
                                 "2 min_radius > 2 half_width + clearance + step, cell_size ≥ 2 half_width + clearance, "
                                 "au moins 2 x 2 sommets, et assez de circuits réussis en max_attempts lots.",
                                 parent=root)
            return

        agent = rival = None
        if values["Partie"]["opponent"] != NO_OPPONENT:
            try:
                agent = Agent(values["Partie"]["opponent"], device)
            except (OSError, KeyError, RuntimeError, UnpicklingError) as error:
                messagebox.showerror("Modèle illisible", f"{values['Partie']['opponent']}\n\n{error}", parent=root)
                return
            rival = build_rival(engine, values, game_colors, chosen["rival_color"])

        frame.destroy()
        back = lambda: show_menu(root, values, chosen, keys, gif_folder, model_folder, dtype, device)
        play(root, engine, values["Partie"]["view"], values["Partie"]["pixels_per_meter"], values["Partie"]["time_scale"],
             values["Partie"]["end_pause"], gif_folder, values["Partie"]["gif_every"], values["Partie"]["gif_frame_duration"], keys, back, agent, rival)

    tk.Button(frame, text="Jouer", command=launch, padx=24, pady=6).grid(row=1, column=0, columnspan=len(params) + 1, pady=(16, 0))


def play(root: tk.Tk,
         engine: Engine,
         view: int,
         pixels_per_meter: float,
         time_scale: float,
         end_pause: float,
         gif_folder: str,
         gif_every: int,
         gif_frame_duration: int,
         keys: dict[str, str],
         back_to_menu: Callable[[], None],
         agent: Agent | None,
         rival: Engine | None) -> None:
    """Lance la boucle de jeu sur la partie 0 du moteur, dans la fenêtre root, contre agent au volant de rival s'ils sont donnés."""

    canvas = tk.Canvas(root, width=view, height=view, highlightthickness=0)
    canvas.pack()
    picture = canvas.create_image(0, 0, anchor="nw")
    hud = canvas.create_text(12, 12, anchor="nw", fill="white", font=("Helvetica", 18, "bold"))

    pressed = set()
    root.bind("<KeyPress>", lambda event: pressed.add(event.keysym))
    root.bind("<KeyRelease>", lambda event: pressed.discard(event.keysym))

    games = {"clock": time.perf_counter(), "lag": 0.0, "steps": 0, "rival_action": None}
    device = engine.car.device
    header = f"P6 {view} {view} 255\n".encode()

    def show() -> None:
        """Affiche l'image courante du moteur et le chrono, la vitesse et l'état de la partie."""

        frame = engine.render_view(view, rival)[0].permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
        image = tk.PhotoImage(data=header + frame, format="PPM")
        canvas.itemconfigure(picture, image=image)
        canvas.image = image

        speed = engine.car.speed[0].item() / pixels_per_meter * 3.6
        status = "ARRIVÉE" if engine.finished[0] else "SORTIE DE PISTE" if engine.crashed[0] else ""
        text = f"{engine.time[0].item():6.2f} s   {speed:4.0f} km/h   {status}"
        if rival is not None:
            mine, other = (round(100 * e.circuit.advance(e.car.position)[0].item()) for e in (engine, rival))
            state = f"arrivée en {rival.time[0].item():.2f} s" if rival.finished[0] else "sortie de piste" if rival.crashed[0] else "en course"
            text += f"\nToi {mine} %   IA {other} % ({state})"
            if status:
                text += f"\n{duel_result(engine, rival)}"
        canvas.itemconfigure(hud, text=text)

    def restart(new_circuit: bool) -> None:
        """Remet la ou les voitures au départ, sur un nouveau circuit si new_circuit."""

        engine.reset() if new_circuit else engine.place()
        if rival is not None:
            rival.follow(engine)
        games["steps"] = 0

    def leave() -> None:
        """Ferme la partie et revient au menu."""

        root.unbind("<KeyPress>")
        root.unbind("<KeyRelease>")
        canvas.destroy()
        back_to_menu()

    def end() -> None:
        """Affiche l'état final, enregistre la partie en GIF en arrière-plan puis revient au menu après end_pause secondes."""

        show()
        root.update_idletasks()

        os.makedirs(gif_folder, exist_ok=True)
        count = len([f for f in os.listdir(gif_folder) if f.endswith(".gif")])
        path = os.path.join(gif_folder, f"game_{count}.gif")
        threading.Thread(target=engine.save_gif, args=(0, path, gif_every, gif_frame_duration), kwargs={"rival": rival}).start()

        root.after(round(end_pause * 1000), leave)

    def tick() -> None:
        """Lit le clavier, avance le moteur en temps réel et réaffiche ; passe à end en fin de partie."""

        if keys["menu"] in pressed:
            leave()
            return

        if keys["new_circuit"] in pressed:
            pressed.discard(keys["new_circuit"])
            restart(True)

        if keys["retry"] in pressed:
            pressed.discard(keys["retry"])
            restart(False)

        now = time.perf_counter()
        games["lag"] = min(games["lag"] + (now - games["clock"]) * time_scale, 0.25)
        games["clock"] = now

        throttle = torch.tensor([float(keys["throttle"] in pressed) - float(keys["brake"] in pressed)], device=device)
        steer = torch.tensor([float(keys["right"] in pressed) - float(keys["left"] in pressed)], device=device)

        while games["lag"] >= engine.car.dt and not (engine.crashed[0] or engine.finished[0]):
            if rival is not None:
                if games["steps"] % agent.action_repeat == 0:
                    games["rival_action"] = agent.act(rival)
                rival.step(*games["rival_action"])
                games["steps"] += 1
            engine.step(throttle, steer)
            games["lag"] -= engine.car.dt

        if engine.crashed[0] or engine.finished[0]:
            end()
            return

        show()
        # le temps déjà passé compte dans l'attente : sinon chaque image dure dt + calcul, soit 40 images/s au lieu de 60
        spent = time.perf_counter() - now
        root.after(max(1, round((engine.car.dt - spent) * 1000)), tick)

    tick()


if __name__ == "__main__":

    params = {"Circuit": dict(config.CIRCUIT), "Voiture": dict(config.CAR), "Partie": {**config.ENGINE, **config.HUMAN}}

    root = tk.Tk()
    root.title("F1")
    show_menu(root, params, {**config.COLORS, "rival_color": config.RIVAL_COLOR}, dict(config.KEYS), "game/visuals/games", "checkpoints", torch.float32, torch.device("cpu"))
    root.mainloop()
