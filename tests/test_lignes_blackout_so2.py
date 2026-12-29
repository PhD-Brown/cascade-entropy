"""Option `--lignes` de `08_analyse_so2.py` : lignes tombées pendant un blackout.

Run synthétique dans un dossier temporaire. On vérifie que le défaut ne change
rien, que l'option garde toutes les journées, et qu'elle ne touche qu'à la série
des lignes.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parents[1]
JOURS, TRANSITOIRE = 9000, 1000
CONFIG = {"tailles": [46], "G": [1.0], "jours": JOURS, "transitoire": TRANSITOIRE,
          "mu": 1.05, "lambda_annuel": 1.018, "k": 0.02, "g": 0.9}


@pytest.fixture(scope="module")
def script08():
    spec = importlib.util.spec_from_file_location(
        "script08_lignes", RACINE / "scripts" / "08_analyse_so2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(script08, tmp_path, monkeypatch):
    """Blackouts au cycle de 998 jours, plus des chutes sans délestage par longues bouffées."""
    rng = np.random.default_rng(20261227)
    t = np.arange(JOURS)
    pendant = rng.poisson(0.3 * (1 + np.sin(2 * np.pi * t / 998)))
    fraction = np.where(pendant > 0, 0.1 + 0.1 * rng.random(JOURS), 0.0)
    sans = np.where((pendant == 0) & (t // 2000 % 2 == 0), 6, 0)
    demande = np.full(JOURS, 1000.0)
    dossier = tmp_path / "runs" / "essai"
    dossier.mkdir(parents=True)
    (dossier / "metadata.json").write_text(json.dumps({"config": CONFIG}), "utf-8")
    np.savez(dossier / "cas_N46_G1p0000.npz", jour=t, demande_moyenne=demande,
             delestage_total=fraction * demande, fraction_delestee=fraction,
             n_lignes_tombees=pendant + sans, n_mises_a_niveau=(t % 30 == 0).astype(int),
             etat_puissance_max=np.ones(12))
    monkeypatch.setattr(script08, "DOSSIER_RUNS_07", tmp_path / "runs")
    monkeypatch.setattr(script08, "DOSSIER_SORTIE", tmp_path / "sortie")
    monkeypatch.setattr(script08, "DOSSIER_FIG", tmp_path / "figures")
    return tmp_path / "sortie"


def _analyser(script08, sortie, *options):
    nom = "-".join(o.strip("-") for o in options) or "defaut"
    script08.main(["--run", "essai", "--melanges", "4", "--sans-figures-rs",
                   "--sortie", nom, *options])
    def lire(f):
        with (sortie / nom / f).open(encoding="utf-8") as g:
            return list(csv.DictReader(g))
    return lire("cas.csv")[0], lire("hurst.csv"), json.loads(
        (sortie / nom / "metadata.json").read_text("utf-8"))


def test_serie_lignes(script08):
    lignes = np.array([3, 3, 8, 0, 2, 6])
    blackout = np.array([False, False, True, False, False, True])
    np.testing.assert_array_equal(script08.serie_lignes(lignes, blackout), lignes)
    b = script08.serie_lignes(lignes, blackout, "blackout")
    np.testing.assert_array_equal(b, [0, 0, 8, 0, 0, 6])
    assert b.size == lignes.size                       # aucun jour retiré
    np.testing.assert_array_equal(lignes, [3, 3, 8, 0, 2, 6])


def test_serie_lignes_entrees_invalides(script08):
    with pytest.raises(ValueError, match="convention"):
        script08.serie_lignes(np.ones(3), np.ones(3, bool), "autre")
    with pytest.raises(ValueError, match="longueur"):
        script08.serie_lignes(np.ones(3), np.ones(4, bool), "blackout")


def test_defaut_historique(script08, run):
    defaut, toutes = _analyser(script08, run), _analyser(script08, run, "--lignes", "toutes")
    assert defaut[:2] == toutes[:2]
    assert defaut[2]["parametres"]["lignes"] == "toutes"


def test_option_ne_touche_que_les_lignes(script08, run):
    cas_t, h_t, _ = _analyser(script08, run)
    cas_b, h_b, meta = _analyser(script08, run, "--lignes", "blackout")
    assert meta["parametres"]["lignes"] == "blackout"
    def serie(h, nom):
        return [l for l in h if l["serie"] == nom]
    assert serie(h_t, "fraction_delestee") == serie(h_b, "fraction_delestee")
    assert serie(h_t, "n_lignes_tombees") != serie(h_b, "n_lignes_tombees")
    differents = {c for c in cas_t if cas_t[c] != cas_b[c]}
    assert differents <= {"periode_lignes_mesuree", "part_puissance_cycle_lignes"}


def test_cycle_retrouve_sous_les_bouffees(script08, run):
    """Les bouffées sans délestage masquent le cycle ; l'option le fait ressortir."""
    toutes, blackout = _analyser(script08, run)[0], _analyser(script08, run, "--lignes", "blackout")[0]
    assert float(toutes["periode_lignes_mesuree"]) != pytest.approx(998, rel=0.2)
    assert float(blackout["periode_lignes_mesuree"]) == pytest.approx(998, rel=0.05)


def test_convention_inconnue(script08, run):
    with pytest.raises(SystemExit):
        script08.main(["--run", "essai", "--lignes", "autre"])
