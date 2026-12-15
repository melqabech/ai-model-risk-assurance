"""Utilitaire commun : construit des notebooks de présentation à partir des artefacts (tables, figures, results.json)."""
from pathlib import Path

import nbformat as nbf

SETUP = """import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display, Markdown
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
T, F = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
R = json.loads((ROOT / "reports" / "results.json").read_text())
def tab(name, **kw): return pd.read_csv(T / f"{name}.csv", **kw)
def fig(name): display(Image(filename=str(F / name)))"""


def md(s):
    return ("md", s)


def code(s):
    return ("code", s)


def build(nb_dir, name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    Path(nb_dir).mkdir(exist_ok=True)
    nbf.write(nb, Path(nb_dir) / name)
