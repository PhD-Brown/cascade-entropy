"""Tests de `scripts/27_figures_centralites_rapport.py`."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.centralites_noeuds import GrapheElectrique, calculer_centralites
from cascade_entropy.classements_centralites import centralite_degre

_spec = importlib.util.spec_from_file_location(
    "fig_ctr", Path(__file__).resolve().parents[1] / "scripts" / "27_figures_centralites_rapport.py")
fig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig)


def _noeuds(g):
    c = calculer_centralites(g).comme_dict()
    d = centralite_degre(g)
    return [{"degre_T": str(d[i]), **{k: str(v[i]) for k, v in c.items()}} for i in range(g.n_noeuds)]


def test_format_francais():
    assert fig.fr(0.754, 2) == "0{,}75" and fig.fr(-0.001, 2) == "0{,}00" and fig.fr(-0.05, 2) == "-0{,}05"
    with pytest.raises(ValueError):
        fig.fr(float("nan"), 2)


def test_chemins_ex_aequo_du_carre():
    # Carré : les deux paires opposées ont deux chemins minimaux, soit 2 paires sur 6.
    g = GrapheElectrique(4, np.array([[0, 1], [1, 2], [2, 3], [0, 3]]), np.ones(4))
    assert fig.part_paires_ex_aequo(g, False) == pytest.approx(1 / 3)
    # Des réactances différentes suppriment une partie de ces égalités.
    g = GrapheElectrique(4, g.aretes, np.array([1.0, 1.0, 1.0, 1.5]))
    assert fig.part_paires_ex_aequo(g, True) == 0.0


def test_borne_proximite_K_degre_F():
    # R_ij >= 1/B_ii : relier tous les autres nœuds entre eux ne peut que réduire la résistance.
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 8
        aretes = {(i, i + 1) for i in range(n - 1)} | {tuple(sorted(rng.choice(n, 2, replace=False).tolist()))
                                                       for _ in range(6)}
        a = np.array(sorted(aretes))
        g = GrapheElectrique(n, a, rng.uniform(0.01, 2.0, len(a)))
        m = fig.mesures_complementaires(g, _noeuds(g))
        assert 0 < m["max_proximite_K_sur_degre_F"] <= 1 + 1e-12


def test_premiers_refuse_une_egalite_a_la_limite():
    lignes = [{"rang_x": r} for r in ("1", "2.5", "2.5", "4")]
    assert fig.premiers(lignes, "x", 3) == {0, 1, 2}
    with pytest.raises(ValueError, match="limite"):
        fig.premiers(lignes, "x", 2)


def test_noeuds_incoherents_refuses():
    g = GrapheElectrique(3, np.array([[0, 1], [1, 2]]), np.ones(2))
    lignes = _noeuds(g)
    with pytest.raises(ValueError, match="correspondent"):
        fig.mesures_complementaires(g, lignes[::-1][:2])


def test_figure_accord_et_valeur_hors_axe():
    rho = {("case14", f"{f}_K", f"{f}_{m}"): 0.8 for f in ("proximite", "intermediarite") for m in "TF"}
    t = fig.figure_accord(rho, ["case14"])
    assert t.count("IEEE 14") == 1 and t.rstrip().endswith("\\end{tikzpicture}")
    with pytest.raises(ValueError, match="hors"):
        fig.figure_accord({**rho, ("case14", "proximite_K", "proximite_T"): 0.1}, ["case14"])


def test_figure_trajet_reproduit_le_triangle():
    # Réactances 1, 1 et 3 : T prend l'arête directe, F passe par B, K partage 60/40.
    g = GrapheElectrique(3, np.array([[0, 1], [1, 2], [0, 2]]), np.array([1.0, 1.0, 3.0]))
    assert fig.chemin_minimal(g, 0, 2, False) == [0, 2] and fig.chemin_minimal(g, 0, 2, True) == [0, 1, 2]
    t = fig.figure_trajet(g, [1, 2, 3], {1: (0, 0), 2: (1, 1), 3: (2, 0)}, 1, 3)
    assert t.count("$60\\,\\%$") == 2 and t.count("$40\\,\\%$") == 1 and "autres trajets" not in t


def test_chemin_minimal_non_unique_refuse():
    g = GrapheElectrique(4, np.array([[0, 1], [1, 2], [2, 3], [0, 3]]), np.ones(4))
    with pytest.raises(ValueError, match="unique"):
        fig.chemin_minimal(g, 0, 2, False)
