"""Builds notebook.ipynb (the public Kaggle notebook) from train.py so the two never drift."""
import json, os

here = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(here, "train.py"), encoding="utf-8").read()
code = code.split('\nif __name__ == "__main__":')[0]

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

cells = [
    md("# Longest Wait\n\nWhich pets are likely to be still waiting 100 days after listing (`AdoptionSpeed == 4`)? "
       "Boosted trees on 11 listing facts, exported as JSON so they run in a visitor's browser at no cost per visit.\n\n"
       "Without the competition file this notebook runs on **synthetic** profiles, and its numbers mean nothing about real pets."),
    cell(code),
    md("## Train, check against a baseline, and export the model"),
    cell('import glob\nfound = sorted(glob.glob("/kaggle/input/**/train/train.csv", recursive=True))\nmain(found[0] if found else None)'),
    md("## How to read the output\n\n"
       "- `auc` is measured once on a fifth of rescuers (chosen by hash) that were never used to choose features or settings. "
       "`auc_dev` is the 5-fold figure on the other rescuers, each fold predicted by a model that never saw its rescuers.\n"
       "- Baselines: `auc_first_version` is a 15-input logistic regression, `auc_photos_only` uses photo count alone.\n"
       "- `fifths` lists the estimated against the observed waiting rate, highest-risk fifth first.\n\n"
       "Vet care (vaccination, deworming, sterilisation) is left out on purpose, at a cost of under 0.01 AUC: it goes with longer waits in this data, and the tool must never argue against care.\n\nLimits: associations, not causes; listing facts miss photo quality and temperament; folds are not split by time; "
       "the held-back rescuers wait less often than the rest, so estimates run a few points high there."),
]
nb = {"nbformat": 4, "nbformat_minor": 4, "cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
with open(os.path.join(here, "notebook.ipynb"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, indent=1)
