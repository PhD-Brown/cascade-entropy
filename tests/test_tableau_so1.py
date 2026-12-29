"""Valeurs du tableau de SO1 (script 23) : contrôles analytiques et sorties. Tests autonomes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.carreras import configuration_arbre

_spec = importlib.util.spec_from_file_location(
    "tableau_so1", Path(__file__).resolve().parents[1] / "scripts" / "23_tableau_so1.py")
s23 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s23)


@pytest.fixture(scope="module")
def arbre():
    return configuration_arbre(382)


def test_etat_reference_selon_la_table_1(arbre):
    e = s23.etat_reference(arbre)
    partiel = 370 * 74 / 2623.9 - 10
    assert e["M_ligne_terminale"] == pytest.approx(74 / 123, abs=1e-6)
    assert e["production_relative"] == pytest.approx([0, partiel] + [1] * 10, abs=1e-6)
    # La ligne la plus chargée du niveau 2 alimente 61 consommateurs et les deux générateurs incomplets.
    assert e["M_max_niveau_2"] == pytest.approx((61 * 74 - partiel * 2623.9) / 7748.7, abs=1e-6)


def test_plateau_avant_saturation(arbre):
    v = s23.plateau_et_creux(arbre, 1.04)
    # Un sous-arbre de niveau 4 entièrement servi : 15 consommateurs, capacité 1844,9.
    assert v["maximum"] == pytest.approx(15 * 1.04 * arbre.p_c / 370 / 1844.9, abs=1e-6)
    # Creux : sous-arbres dont la couronne est coupée, soit 7, 3 et 1 consommateurs servis.
    demande = 1.04 * arbre.p_c / 370
    assert v["creux_niveaux_4_a_6"] == pytest.approx(
        [7 * demande / 1844.9, 3 * demande / 860.97, demande / 368.99], abs=1e-6)


def test_p1_nul_laisse_toutes_les_lignes(arbre):
    j = s23.simuler(arbre, 1.6, p1=0.0)
    assert not j.hors_service.any()
    assert j.solution.delestage_total / j.demande.sum() == pytest.approx(1 - 1 / 1.6, abs=1e-6)


def test_etat_apres_cascade(arbre):
    e = s23.etat_apres_cascade(arbre, 1.73)
    assert 0.9 < e["delestage"] < 1 and e["lignes_tombees"] > 0
    assert e["lignes_chargees"] < 40 and e["M_max"] < 0.99


def test_entrees_invalides(arbre):
    for r, p1 in ((0, 1), (np.nan, 1), (1, 1.5)):
        with pytest.raises(ValueError):
            s23.simuler(arbre, r, p1)
    with pytest.raises(ValueError):
        s23.effet_p1(arbre, 0.1, 1, 0)


def test_main_ecrit_puis_refuse_d_ecraser(tmp_path, monkeypatch):
    monkeypatch.setattr(s23, "DEMANDES_P1", (1.5,))
    sortie = tmp_path / "v" / "valeurs.json"
    assert s23.main(["--sortie", str(sortie), "--repetitions", "2"]) == 0
    assert set(json.loads(sortie.read_text("utf-8"))) == {
        "fig_3_et_4", "fig_6", "fig_7", "fig_8", "fig_11_p1_0,1", "parametres"}
    with pytest.raises(FileExistsError):
        s23.main(["--sortie", str(sortie)])
