import math
import os

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

SURFACE, INK, MUTED, GRID, LINE = "#ffffff", "#191919", "#666666", "#e5e5e5", "#257de0"

# (clé dans stats, titre, facteur d'affichage)
PANELS = [
    ("loss", "Loss", 1),
    ("reward", "Récompense moyenne", 1),
    ("progress", "Avancée sur le circuit (%)", 100),
    ("finished", "Arrivées (%)", 100),
    ("crashed", "Sorties de piste (%)", 100),
    ("speed", "Vitesse moyenne (km/h)", 1),
    ("distance", "Distance moyenne (px)", 1),
    ("epsilon", "Epsilon (part d'actions au hasard)", 1),
    ("circuits_every", "Époques entre deux changements de circuits", 1),
]


def plot_stats(history: list[dict], path: str, title: str, smoothing: int) -> None:
    """
    Enregistre en PNG une courbe par statistique en fonction de l'époque.

    Trait clair : valeur de chaque époque ; trait foncé : moyenne des smoothing dernières époques.
    Figure est utilisée sans pyplot, qui ne supporte pas d'être appelé hors du thread principal.
    """

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    columns = 3
    figure = Figure(figsize=(15, 10), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(math.ceil(len(PANELS) / columns), columns).flatten()
    epochs = [stats["epoch"] + 1 for stats in history]

    for axis, (key, name, factor) in zip(axes, PANELS):

        values = [stats[key] * factor for stats in history]
        windows = [values[max(0, i + 1 - smoothing):i + 1] for i in range(len(values))]
        means = [sum(window) / len(window) for window in windows]

        raw, = axis.plot(epochs, values, color=LINE, alpha=0.35, linewidth=1, marker="o", markersize=2)
        mean, = axis.plot(epochs, means, color=LINE, linewidth=2)

        axis.set_title(name, loc="left", color=INK, fontsize=12)
        axis.set_facecolor(SURFACE)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(colors=MUTED, length=0)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if factor == 100:
            axis.set_ylim(-3, 103)
        else:
            axis.set_ylim(bottom=min(0, *values))

    for axis in axes[-columns:]:
        axis.set_xlabel("Époque", color=MUTED)

    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=15)
    figure.legend([raw, mean], ["chaque époque", f"moyenne des {smoothing} dernières"],
                  loc="outside upper right", ncols=2, frameon=False, labelcolor=MUTED)
    figure.savefig(path, dpi=120)
