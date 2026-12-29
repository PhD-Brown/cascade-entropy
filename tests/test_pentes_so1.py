"""Pentes de SO1 (script 22) : lois synthétiques connues, bornes communes, sorties. Tests autonomes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.carreras import configuration_arbre

_spec = importlib.util.spec_from_file_location(
    "pentes_so1", Path(__file__).resolve().parents[1] / "scripts" / "22_pentes_so1.py")
s22 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s22)


def loi_puissance(alpha, a, b, n, rng):
    """Tirage exact de p(s) ~ s^-alpha sur [a, b]."""
    k = 1 - alpha
    return (a ** k + rng.random(n) * (b ** k - a ** k)) ** (1 / k)


@pytest.mark.parametrize("alpha", [0.45, 1.3, 2.0])
def test_pente_fixe_retrouve_l_exposant(alpha):
    s = loi_puissance(alpha, 0.001, 0.9, 200_000, np.random.default_rng(1))
    assert s22.pente_fixe(s, (0.01, 0.2)) == pytest.approx(-alpha, abs=0.04)


def test_pente_independante_des_zeros_et_des_tailles_hors_plage():
    s = loi_puissance(1.2, 0.01, 0.2, 20_000, np.random.default_rng(2))
    autres = np.concatenate([s, np.zeros(5000), np.full(300, 0.5)])
    assert s22.pente_fixe(s, (0.01, 0.2)) == pytest.approx(s22.pente_fixe(autres, (0.01, 0.2)), abs=1e-12)


def test_entrees_invalides():
    with pytest.raises(ValueError):
        s22.pente_fixe(np.array([0.05]), (0.01, 0.2))
    with pytest.raises(ValueError):
        s22.pente_fixe(np.ones(10), (0.2, 0.01))
    with pytest.raises(ValueError):
        s22.pente_publiee(0.308, (0.01, 0.2))
    with pytest.raises(ValueError):
        s22.comparer_lois(np.full(10, 0.1), (0.01, 0.2))


def test_pentes_publiees():
    # Second relevé, fait indépendamment : -1,80 et -1,32.
    assert s22.pente_publiee(0.308, s22.FAIBLE) == pytest.approx(-1.80, abs=0.1)
    assert s22.pente_publiee(0.77, s22.INTERMEDIAIRE) == pytest.approx(-1.32, abs=0.1)


def test_loi_de_puissance_non_rejetee():
    p = []
    for graine in range(20):
        s = loi_puissance(1.3, 0.001, 0.9, 6000, np.random.default_rng(graine))
        r = s22.comparer_lois(s, (0.01, 0.2))
        p.append(r["p_loi_puissance"])
        assert r["pente"] == pytest.approx(-1.3, abs=0.12)
    # Environ un faux rejet attendu sur vingt au seuil de 5 %.
    assert np.sum(np.array(p) < 0.05) <= 4


def test_lognormale_reconnue_sur_la_meme_plage():
    s = np.exp(np.random.default_rng(3).normal(np.log(0.05), 1.0, 20_000))
    r = s22.comparer_lois(s, (0.01, 0.2))
    assert r["n_pannes"] == np.sum((s >= 0.01) & (s <= 0.2))
    assert r["p_loi_puissance"] < 1e-6
    assert r["courbure"] == pytest.approx(-0.5, abs=0.08)       # -1 / (2 sigma²)


def test_quatre_tailles_de_sous_arbres_en_aval_des_generateurs():
    c = configuration_arbre(382)
    enfants = {}
    for u, v in c.reseau.lignes.tolist():
        enfants.setdefault(u, []).append(v)

    def taille(n):
        return 1 + sum(taille(e) for e in enfants.get(n, []))

    niveaux = c.reseau.niveaux
    compte = {}
    for _, v in c.reseau.lignes.tolist():
        if niveaux[v] > 3:
            compte[taille(v)] = compte.get(taille(v), 0) + 1
    assert compte == {15: 24, 7: 48, 3: 96, 1: 192}


def test_main_ecrit_trois_tableaux_puis_refuse_d_ecraser(tmp_path, monkeypatch):
    rng = np.random.default_rng(4)
    cas = {(n, r): np.concatenate([loi_puissance(1.2, 0.001, 0.9, 8000, rng), np.zeros(2000)])
           for _, n, r, _, _ in s22.CAS_PENTES}
    monkeypatch.setattr(s22, "charger", lambda: {"nominale": cas, "realisee": cas})
    sortie = tmp_path / "v1"
    assert s22.main(["--sortie", str(sortie), "--bootstrap", "5"]) == 0
    assert sorted(f.name for f in sortie.iterdir()) == ["etendues.csv", "pentes.csv", "vraisemblance.csv"]
    with pytest.raises(FileExistsError):
        s22.main(["--sortie", str(sortie)])
