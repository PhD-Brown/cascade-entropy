"""Figure 1 du rapport (script 20) : physique de l'exemple et fichier écrit. Tests autonomes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.carreras import configuration_arbre

_spec = importlib.util.spec_from_file_location(
    "figure_arbre_46", Path(__file__).resolve().parents[1] / "scripts" / "20_figure_arbre_46.py")
fig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig)


@pytest.fixture(scope="module")
def arbre46():
    return configuration_arbre(46)


def test_ilot_de_la_ligne_8(arbre46):
    ilot = fig.aval(arbre46, 8)
    assert len(ilot) == 7
    assert len(set(ilot) & set(arbre46.reseau.generateurs.tolist())) == 2


def test_delestage_selon_le_bilan_de_chaque_partie(arbre46):
    # À 0,80, chaque partie couvre sa demande. À 0,99, l'îlot (5 charges, 2 générateurs) y arrive,
    # mais pas le reste du réseau (29 charges, 10 générateurs).
    # Tolérance : une ligne perdue garde une limite de 1e-6 fois sa capacité (méthode de l'article).
    fuite = 1.01e-6 * arbre46.limites[8]
    assert fig.repartition(arbre46, 0.80, 8)[1] == pytest.approx(0, abs=fuite)
    p_g, p_d = 2623.9, 0.99 * 12 * 2623.9
    assert 5 * p_d / 34 < 2 * p_g
    assert fig.repartition(arbre46, 0.99, 8)[1] == pytest.approx(29 * p_d / 34 - 10 * p_g, abs=fuite)


def test_flux_des_lignes_exterieures(arbre46):
    m, _ = fig.repartition(arbre46, 0.80)
    # Une ligne extérieure alimente une seule charge : M = (P_D/34)/F_max du niveau 4.
    assert m[21:] == pytest.approx(np.full(24, 0.80 * arbre46.p_c / 34 / 1844.9), rel=1e-6)


def test_code_tikz_et_refus(arbre46, tmp_path):
    code = fig.code_tikz(arbre46, 0.80, 8)
    assert code.count("\\begin{tikzpicture}") == code.count("\\end{tikzpicture}") == 1
    assert "Avant la perte de la ligne 8" in code and "nan" not in code
    with pytest.raises(ValueError):
        fig.code_tikz(arbre46, 0.99, 8)
    sortie = tmp_path / "f.tex"
    assert fig.main(["--sortie", str(sortie)]) == 0
    with pytest.raises(FileExistsError):
        fig.main(["--sortie", str(sortie)])
