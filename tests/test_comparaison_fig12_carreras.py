"""Figure 12 du rapport (script 21) : lecture graphique, densités et fichier écrit. Tests autonomes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.carreras import configuration_arbre, delestage_bilan_ilots, groupes_regions

_spec = importlib.util.spec_from_file_location(
    "comparaison_fig12", Path(__file__).resolve().parents[1] / "scripts" / "21_comparaison_fig12_carreras.py")
fig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig)


@pytest.fixture
def modele():
    rng = np.random.default_rng(20261227)
    return {r: np.where(rng.random(5000) < 0.4, 10 ** rng.uniform(-3, 0, 5000), 0.0) for _, r, _, _ in fig.COURBES}


def test_aire_d_une_loi_de_puissance():
    x = np.geomspace(0.01, 1, 7)
    assert fig.aire(x, x ** -2.0, 0.01, 1) == pytest.approx(99, rel=1e-4)
    assert fig.aire(x, x ** -2.0, 0.5, 2) == pytest.approx(1, rel=1e-4)
    assert fig.aire(x, x ** -2.0, 2, 3) == 0.0
    with pytest.raises(ValueError):
        fig.aire(x[::-1], x, 0, 1)


@pytest.mark.parametrize("r", list(fig.PUBLIE))
def test_courbes_publiees_dans_le_cadre_et_d_aire_proche_de_un(r):
    x, y = np.array(fig.PUBLIE[r]).T
    assert np.all(np.diff(x) > 0) and 1e-3 <= x[0] and x[-1] <= 1
    assert 1e-2 <= y.min() and y.max() <= 1e3
    # Compatible avec une densité calculée parmi les seules journées avec délestage.
    assert fig.aire(x, y, 0, 1) == pytest.approx(1, abs=0.12)


def test_densite_normalisee_parmi_les_pannes():
    rng = np.random.default_rng(1)
    pannes = 10 ** rng.uniform(-3, 0, 20000)
    seules, avec_zeros = fig.densite(pannes), fig.densite(np.concatenate([pannes, np.zeros(80000)]))
    assert np.array_equal(seules[1], avec_zeros[1])
    assert np.sum(seules[1] * np.diff(fig.BORNES)) == pytest.approx(1)


@pytest.mark.parametrize("mauvaises", [[0.1, 1.2], [0.1, np.nan], [-0.1, 0.2], [0.0, 0.0]])
def test_densite_refuse_les_tailles_invalides(mauvaises):
    with pytest.raises(ValueError):
        fig.densite(np.array(mauvaises))


def test_a_faible_demande_la_taille_ne_depend_pas_de_r():
    # Une ligne terminale puis une ligne de niveau 4 perdues, demande au facteur régional variable.
    c = configuration_arbre(382)
    groupes, facteurs = groupes_regions(c.reseau, n_regions=3), np.array([1.9, 0.4, 1.1])
    niveau = np.array([c.reseau.niveaux[v] for _, v in c.reseau.lignes])
    for n in (7, 4):
        perdues = np.zeros(c.reseau.n_lignes, dtype=bool)
        perdues[np.flatnonzero(niveau == n)[0]] = True
        tailles = []
        for r in (0.308, 0.433587):
            demande = r * c.p_c / c.n_charges * facteurs[groupes]
            tailles.append(delestage_bilan_ilots(c, demande, perdues) / demande.sum())
        assert tailles[0] > 0
        assert tailles[0] == pytest.approx(tailles[1], rel=1e-12)


def test_ecart_typique_nul_si_le_modele_suit_la_courbe_publiee():
    x, y = np.array(fig.PUBLIE[0.308]).T
    grille = np.geomspace(x[0], x[-1], 20001)
    f = np.exp(np.interp(np.log(grille), np.log(x), np.log(y)))
    cumul = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(grille))])
    u = (np.arange(200_000) + 0.5) / 200_000
    tirages = np.interp(u, cumul / cumul[-1], grille)
    # Les tirages suivent la courbe normalisée à 1 : l'écart restant vaut l'aire manquante.
    assert fig.ecart_typique(0.308, tirages) == pytest.approx(1 / fig.aire(x, y, 0, 1) - 1, abs=0.005)


def test_code_tikz(modele):
    code = fig.code_tikz(modele)
    assert code.count("\\begin{scope}") == code.count("\\end{scope}") == 2
    assert code.count("{") == code.count("}")
    assert "nan" not in code and "inf" not in code
    assert "$r=0{,}308$" in code and "$r=0{,}434$" in code and "lecture graphique" in code


def test_resume(modele):
    lignes = fig.resume(modele)
    assert [ligne["r_article"] for ligne in lignes] == [0.308, 0.77, 1.54]
    assert lignes[0]["part_grandes_pannes_article"] == 0
    assert 0.003 < lignes[1]["part_grandes_pannes_article"] < 0.01
    assert all(ligne["taille_max_modele"] <= 1 for ligne in lignes)


def test_main_ecrit_puis_refuse_d_ecraser(tmp_path, monkeypatch, modele):
    monkeypatch.setattr(fig, "tailles_du_modele", lambda: modele)
    assert fig.main(["--sortie", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s" / "chiffres.csv").read_text("utf-8").count("\n") == 4
    with pytest.raises(FileExistsError):
        fig.main(["--sortie", str(tmp_path / "s")])
