"""
Interface d'entraînement, ouverte par python main.py

Un formulaire reprend tous les paramètres de RL/config.py avec leurs valeurs par défaut, puis Entraîner lance
main.run dans un thread. À la fin de chaque époque, le GIF de la partie suivie remplace le précédent à l'écran.
Les fichiers GIF eux-mêmes sont gérés par l'entraînement : seuls ceux des époques multiples de freq sont gardés.

Les listes, couleurs et None s'écrivent comme en Python : [128, 128], (0.1, 0.9, 0.1), None.
"""
import ast
import io
import queue
import threading
import tkinter as tk
import traceback
from tkinter import messagebox

from PIL import Image, ImageTk

from main import run
from RL.config import CHOICES, PARAMS

COLUMNS = [["Circuit"], ["Voiture", "Partie"], ["Entraînement", "Récompenses"], ["Observation", "Actions", "Modèle"], ["Sorties", "Couleurs"]]


def parse(text: str, default):
    """Convertit le texte d'un champ vers le type de sa valeur par défaut (littéral Python pour les listes, booléens et None)."""

    if isinstance(default, str):
        return text
    if type(default) in (int, float):
        return type(default)(text)

    return ast.literal_eval(text)


def show_menu(root: tk.Tk, params: dict[str, dict]) -> None:
    """Formulaire : un champ par paramètre, pré-rempli avec params, et les boutons Entraîner et Valeurs par défaut."""

    frame = tk.Frame(root, padx=12, pady=12)
    frame.pack()

    fields = {}
    for column, sections in enumerate(COLUMNS):
        stack = tk.Frame(frame)
        stack.grid(row=0, column=column, sticky="n", padx=4)

        for section in sections:
            box = tk.LabelFrame(stack, text=section, padx=6, pady=4)
            box.pack(fill="x", pady=(0, 8))

            for row, (name, value) in enumerate(params[section].items()):
                tk.Label(box, text=name).grid(row=row, column=0, sticky="w")
                variable = fields[section, name] = tk.StringVar(value=str(value))
                if name in CHOICES:
                    tk.OptionMenu(box, variable, *CHOICES[name]).grid(row=row, column=1, sticky="ew")
                else:
                    tk.Entry(box, textvariable=variable, width=12).grid(row=row, column=1)

    def launch() -> None:
        """Lit tous les champs et lance l'entraînement ; signale le champ fautif sinon."""

        values = {section: {} for section in PARAMS}
        for (section, name), variable in fields.items():
            try:
                values[section][name] = parse(variable.get(), PARAMS[section][name])
            except (ValueError, SyntaxError):
                messagebox.showerror("Paramètre invalide", f"{section} / {name} : {variable.get()!r}", parent=root)
                return

        frame.destroy()
        train(root, values)

    def restore() -> None:
        """Remet toutes les valeurs par défaut."""

        for (section, name), variable in fields.items():
            variable.set(str(PARAMS[section][name]))

    buttons = tk.Frame(frame)
    buttons.grid(row=1, column=0, columnspan=len(COLUMNS), pady=(8, 0))
    tk.Button(buttons, text="Valeurs par défaut", command=restore, padx=12, pady=6).pack(side="left", padx=8)
    tk.Button(buttons, text="Entraîner", command=launch, padx=24, pady=6).pack(side="left", padx=8)


def train(root: tk.Tk, params: dict[str, dict]) -> None:
    """Lance l'entraînement dans un thread ; chaque GIF est joué jusqu'au bout avant de passer à la dernière époque terminée."""

    frame = tk.Frame(root, padx=12, pady=12)
    frame.pack()
    info = tk.Label(frame, text="Génération des circuits…", font=("Helvetica", 14), justify="left")
    info.pack(anchor="w")
    screen = tk.Label(frame)
    screen.pack(pady=(8, 0))
    caption = tk.Label(frame)
    caption.pack(pady=(0, 8))

    # Tk n'accepte que le thread principal : l'entraînement ne fait que déposer des messages dans events
    events = queue.Queue()
    stop = threading.Event()
    shown = {"gif": None, "job": None, "next": None}

    def on_epoch(stats: dict) -> None:
        """Côté entraînement : lit le GIF tout de suite, car l'époque suivante peut effacer le fichier."""

        with open(stats["gif"], "rb") as f:
            events.put(("epoch", stats, f.read()))

    def work() -> None:
        """Côté entraînement : tout le calcul ; une erreur est renvoyée à l'interface au lieu de tuer le thread en silence."""

        try:
            run(params, on_epoch, stop.is_set)
            events.put(("end", None, None))
        except Exception:
            traceback.print_exc()
            # limit=-1 : la ligne fautive suffit, et elle montre la condition des assert sans message
            events.put(("error", traceback.format_exc(limit=-1), None))

    def animate(index: int) -> None:
        """Affiche l'image index puis programme la suivante ; après la dernière, passe au GIF en attente ou rejoue le même."""

        if index == 0 and shown["next"] is not None:
            epoch, content = shown["next"]
            shown["next"] = None
            shown["gif"] = Image.open(io.BytesIO(content))
            caption.configure(text=f"GIF de l'époque {epoch + 1}")

        gif = shown["gif"]
        gif.seek(index)
        screen.image = ImageTk.PhotoImage(gif.convert("RGB"))
        screen.configure(image=screen.image)
        shown["job"] = root.after(gif.info["duration"], animate, (index + 1) % gif.n_frames)

    def poll() -> None:
        """Traite les messages de l'entraînement ; si plusieurs époques attendent, seul le GIF de la dernière sera joué."""

        latest = None
        while not events.empty():
            kind, data, content = events.get()
            if kind == "epoch":
                latest = data, content
            elif kind == "error":
                messagebox.showerror("Entraînement interrompu", data, parent=root)
                back()
                return
            else:
                button.configure(text="Retour aux réglages", command=back, state="normal")

        if latest is not None:
            stats, content = latest
            info.configure(text=f"Époque {stats['epoch'] + 1} / {params['Entraînement']['epochs']}     "
                                f"epsilon {stats['epsilon']:.3f}     reste {stats['remaining'] / 60:.0f} min\n"
                                f"récompense {stats['reward']:.2f}     loss {stats['loss']:.4f}\n"
                                f"distance {stats['distance']:.0f} px     avancée {stats['progress']:.0%}     vitesse moyenne {stats['speed']:.0f} km/h\n"
                                f"arrivées {stats['finished']:.0%}     sorties de piste {stats['crashed']:.0%}     "
                                f"circuits : époque {stats['circuits_age']}, changés toutes les {stats['circuits_every']}")
            shown["next"] = stats["epoch"], content
            if shown["job"] is None:
                animate(0)

        shown["poll"] = root.after(100, poll)

    def halt() -> None:
        """Demande l'arrêt ; le bouton devient Retour quand le thread a fini."""

        stop.set()
        button.configure(text="Arrêt en cours…", state="disabled")

    def back() -> None:
        """Revient au formulaire avec les réglages utilisés."""

        for job in (shown["job"], shown["poll"]):
            if job is not None:
                root.after_cancel(job)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        frame.destroy()
        show_menu(root, params)

    def close() -> None:
        """Fermeture de la fenêtre : le thread s'arrête à sa prochaine décision."""

        stop.set()
        root.destroy()

    button = tk.Button(frame, text="Arrêter", command=halt, padx=24, pady=6)
    button.pack()
    root.protocol("WM_DELETE_WINDOW", close)

    threading.Thread(target=work).start()
    shown["poll"] = root.after(100, poll)


def open_interface() -> None:
    """Ouvre la fenêtre sur le formulaire ; rend la main à sa fermeture."""

    root = tk.Tk()
    root.title("F1 : entraînement DQN")
    show_menu(root, PARAMS)
    root.mainloop()
