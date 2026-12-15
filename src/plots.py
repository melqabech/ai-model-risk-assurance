import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C

PALETTE = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b56576"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 9.5, "axes.titleweight": "bold", "axes.prop_cycle": matplotlib.cycler(color=PALETTE)})
LIGHT = {"vert": "#81b29a", "orange": "#f2a65a", "rouge": "#d1495b"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG / name, bbox_inches="tight")
    plt.close(fig)
