"""Tests de `scripts/25_sensibilite_p0.py` (aucune simulation longue)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "sensibilite_p0", RACINE / "scripts" / "25_sensibilite_p0.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

CONFIG = {"G": [2.0], "tailles": [94], "p0": 1e-4, "p1": 1.0, "mu": 1.05, "graine": 1,
          "lambda_annuel": 1.018, "jours": 10, "transitoire": 2}


def _series():
    """Dix jours, dont deux écartés ; blackouts aux jours 2 (petit) et 5 (grand)."""
    demande = np.full(10, 100.0)
    demande[5] = 150.0
    deleste = np.zeros(10)
    deleste[[0, 2, 5]] = 50.0, 10.0, 30.0
    lignes = np.zeros(10)
    lignes[[0, 2, 5, 7]] = 40, 1, 16, 20      # jour 7 : lignes sans délestage
    return {"jour": np.arange(1, 11), "demande_totale": demande,
            "demande_moyenne": np.full(10, 100.0), "delestage_total": deleste,
            "n_lignes_tombees": lignes}


def _run(dossier, nom, **changements):
    d = dossier / nom
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"config": {**CONFIG, **changements}}),
                                     encoding="utf-8")
    np.savez(d / "cas_N94_G2p0000.npz", **_series())
    return d


def test_observables_calcul_a_la_main():
    r = sp.observables(_series(), 2, 8.0)
    assert (r["jours"], r["n_blackouts"], r["n_grands"]) == (8, 2, 1)
    assert r["blackouts_par_300j"] == pytest.approx(75.0)
    assert r["lignes_par_blackout"] == pytest.approx(8.5)
    assert r["part_grands"] == pytest.approx(0.5)
    assert r["grands_par_cycle"] == pytest.approx(1.0)
    assert r["fraction_servie"] == pytest.approx(1 - (0.1 + 0.2) / 8)
    assert r["livree_absolue"] == pytest.approx((850 - 40) / 800)
    assert r["livree_jours_blackout"] == pytest.approx((0.9 + 1.2) / 2)


def test_quinze_lignes_n_est_pas_un_grand_blackout():
    s = _series()
    s["n_lignes_tombees"][5] = 15
    assert sp.observables(s, 2, 8.0)["n_grands"] == 0


def test_sans_blackout_les_moyennes_sont_nan():
    s = _series()
    s["delestage_total"][:] = 0
    r = sp.observables(s, 2, 8.0)
    assert r["blackouts_par_300j"] == 0 and np.isnan(r["lignes_par_blackout"])


def test_periode_du_cycle():
    assert sp.periode_cycle(1.05, 1.018) == pytest.approx(998.2, abs=0.1)
    with pytest.raises(ValueError):
        sp.periode_cycle(1.0, 1.018)


def test_seul_p0_peut_differer():
    sp.verifier_comparables(CONFIG, {**CONFIG, "p0": 0.005})
    with pytest.raises(ValueError, match="mu"):
        sp.verifier_comparables(CONFIG, {**CONFIG, "p0": 0.005, "mu": 1.1})
    with pytest.raises(ValueError, match="graine"):
        sp.verifier_comparables(CONFIG, {**CONFIG, "graine": 2})


def test_cas_incomplet_refuse(tmp_path):
    d = _run(tmp_path, "a", jours=11)
    with pytest.raises(ValueError, match="incomplet"):
        sp.analyser_run(d, 94)


def test_predictions_consignees_coherentes():
    p = json.loads(sp.PREDICTIONS.read_text(encoding="utf-8"))
    assert [c["G"] for c in p["cas"]] == [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    for c in p["cas"]:
        assert c["part_grands"] * c["blackouts_par_300j"] == pytest.approx(
            c["grands_par_300j"], abs=0.02)
    # Fréquence plancher : 72 lignes sans générateur en aval.
    assert min(c["blackouts_par_300j"] for c in p["cas"]) > 300 * (1 - 0.995 ** 72)


@pytest.mark.parametrize("valeur, attendu", [(0.91, "compatible"), (0.4, "écartée")])
def test_verdict_suit_le_critere_fixe_d_avance(valeur, attendu):
    p = json.loads(sp.PREDICTIONS.read_text(encoding="utf-8"))
    assert attendu in sp.verdict_dilution({2.0: {"grands_par_300j": valeur}}, p)


def test_main_ecrit_puis_refuse_d_ecraser(tmp_path, capsys):
    _run(tmp_path / "runs", "ref")
    _run(tmp_path / "runs", "essai", p0=0.005)
    argv = ["--reference", "ref", "--essai", "essai", "--runs", str(tmp_path / "runs"),
            "--sortie", str(tmp_path / "s")]
    assert sp.main(argv) == 0
    assert {f.name for f in (tmp_path / "s").iterdir()} == {
        "comparaison.csv", "predictions.csv", "metadata.json"}
    assert "Dilution" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="existe déjà"):
        sp.main(argv)
