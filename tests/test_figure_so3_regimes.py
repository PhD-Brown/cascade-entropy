"""Tests de `scripts/26_figure_so3_regimes.py`."""

import csv
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "fig_so3", Path(__file__).resolve().parents[1] / "scripts" / "26_figure_so3_regimes.py")
fig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig)


def _csv(dossier, gs=(1.0, 0.1), **changements):
    chemin = dossier / "entropie.csv"
    base = {"n_noeuds": 94, "observable": "nombre_effectif", "mesure": "mse", "echelle": 200,
            "valeur": 0.4, "melange_moyenne": 0.14, "melange_bas": 0.12, "melange_haut": 0.17,
            "iaaft_moyenne": 0.42, "iaaft_bas": 0.38, "iaaft_haut": 0.45, **changements}
    lignes = [{**base, "G": G} for G in gs]
    lignes += [{**base, "G": 0.5, "mesure": "pe_d3"}, {**base, "G": 0.5, "echelle": 100},
               {**base, "G": 0.5, "n_noeuds": 46}]
    with chemin.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    return chemin


def test_lecture_filtre_et_trie(tmp_path):
    c = fig.lire_courbes(_csv(tmp_path), 94, "nombre_effectif", 200)
    assert [x["G"] for x in c] == [0.1, 1.0] and c[0]["valeur"] == 0.4


def test_absent_doublon_et_nan_refuses(tmp_path):
    chemin = _csv(tmp_path)
    with pytest.raises(ValueError, match="Aucune MSE"):
        fig.lire_courbes(chemin, 190, "nombre_effectif", 200)
    with pytest.raises(ValueError, match="deux fois"):
        fig.lire_courbes(_csv(tmp_path, gs=(1.0, 1.0)), 94, "nombre_effectif", 200)
    with pytest.raises(ValueError, match="manquante"):
        fig.lire_courbes(_csv(tmp_path, valeur="nan"), 94, "nombre_effectif", 200)


def test_figure_ordonnees_et_trois_series(tmp_path):
    t = fig.tikz(fig.lire_courbes(_csv(tmp_path), 94, "nombre_effectif", 200))
    # Maximum 0,45 : axe jusqu'à 0,5, donc 0,4 est à 80 % de la hauteur.
    assert f",{0.8 * fig.HAUTEUR:.3f}) circle" in t
    assert all(nom in t for nom in ("série originale", "IAAFT", "mélanges"))
    assert t.count("\\begin{tikzpicture}") == t.count("\\end{tikzpicture}") == 1
    assert t.count("{") == t.count("}")


def test_main_ecrit(tmp_path):
    (tmp_path / "r").mkdir()
    _csv(tmp_path / "r")
    s = tmp_path / "s" / "f.tex"
    assert fig.main(["--run", "r", "--so3", str(tmp_path), "--sortie", str(s)]) == 0
    assert s.read_text(encoding="utf-8").startswith("% Écrit par scripts/26")
