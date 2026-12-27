"""Tests de la planche des 12 réseaux (script 18), sur de petits graphes connus."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_CHEMIN = Path(__file__).resolve().parents[1] / "scripts" / "18_figure_12_reseaux.py"
_SPEC = importlib.util.spec_from_file_location("figure_12_reseaux", _CHEMIN)
fig12 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fig12)


def _b(a, b, service="1"):
    return {"indice_a": str(a), "indice_b": str(b), "en_service": service}


def test_aretes_simples_fusionne_et_filtre():
    """Lignes parallèles fusionnées, branche hors service et boucle ignorées."""
    aretes = fig12.aretes_simples([_b(0, 1), _b(1, 0), _b(1, 2), _b(2, 3, "0"), _b(2, 2)])
    assert aretes.tolist() == [[0, 1], [1, 2]]


def test_groupes_triangle_avec_antenne():
    """Triangle 0-1-2 et antenne 2-3-4 : 3 est hors cycle sans être une feuille."""
    aretes = np.array([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4]])
    groupes, est_pont = fig12.groupes_noeuds(5, aretes)
    assert np.flatnonzero(groupes["cycle"]).tolist() == [0, 1, 2]
    assert np.flatnonzero(groupes["autre"]).tolist() == [3]
    assert np.flatnonzero(groupes["feuille"]).tolist() == [4]
    assert est_pont.tolist() == [False, False, False, True, True]
    assert (sum(m.astype(int) for m in groupes.values()) == 1).all()


def test_charger_refuse_des_positions_qui_ne_concordent_pas(tmp_path):
    """Des nœuds dans un autre ordre donneraient un schéma faux : on refuse."""
    (tmp_path / "x_noeuds.csv").write_text("indice,noeud,dans_un_cycle\n0,1,0\n1,2,0\n", encoding="utf-8")
    (tmp_path / "x.csv").write_text("indice,noeud,x,y\n0,2,0,0\n1,1,1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="concordent"):
        fig12.charger("x", tmp_path, tmp_path)


def test_identifiant_de_run_invalide():
    """Un run-id ne peut pas sortir du dossier de figures."""
    with pytest.raises(SystemExit):
        fig12.main(["--run-id", "../ailleurs"])
