"""Script `24_figures_so2.py` : figures TikZ de SO2, sur des tableaux synthétiques."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script24():
    spec = importlib.util.spec_from_file_location(
        "script24", RACINE / "scripts" / "24_figures_so2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ecrire(dossier: Path, H_lignes: float, convention: str, periode: float = 1000.0) -> None:
    dossier.mkdir(parents=True)
    hurst, cas = [], []
    for n in (46, 94, 190):
        for G in (0.1, 2.0):
            for serie, H in (("fraction_delestee", 0.4), ("n_lignes_tombees", H_lignes)):
                for plage in ("court", "long"):
                    hurst.append({"n_noeuds": n, "G": G, "serie": serie, "plage": plage,
                                  "H": H if plage == "long" else 0.55,
                                  "H_melange_bas": 0.5 - n / 10_000, "H_melange_haut": 0.58})
            cas.append({"n_noeuds": n, "G": G, "periode_lignes_mesuree": periode,
                        "periode_lignes_predite": 998.2, "intervalle_mises_a_niveau_mesure": 20,
                        "intervalle_mises_a_niveau_predit": 20.4})
    for nom, lignes in (("hurst.csv", hurst), ("cas.csv", cas)):
        with (dossier / nom).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lignes[0]))
            w.writeheader()
            w.writerows(lignes)
    (dossier / "metadata.json").write_text(json.dumps({"parametres": {"lignes": convention}}), "utf-8")


@pytest.fixture
def dossiers(script24, tmp_path, monkeypatch):
    monkeypatch.setattr(script24, "DOSSIER_08", tmp_path)
    _ecrire(tmp_path / "bl", 0.25, "blackout")
    _ecrire(tmp_path / "tt", 0.9, "toutes")
    return tmp_path


def _lancer(script24, dossiers, principal="bl", sortie="figs"):
    return script24.main(["--principal", principal, "--temoin", "tt",
                          "--sortie", str(dossiers / sortie)])


def test_sorties(script24, dossiers):
    assert _lancer(script24, dossiers) == 0
    for nom in ("fig_so2_hurst.tex", "fig_so2_cycle.tex"):
        texte = (dossiers / "figs" / nom).read_text("utf-8")
        assert texte.count("\\begin{") == texte.count("\\end{")
        assert "nan" not in texte
    with (dossiers / "figs" / "sensibilite_hurst_lignes.csv").open(encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    assert len(lignes) == 6
    assert {(l["H_blackout"], l["H_toutes"]) for l in lignes} == {("0.25", "0.9")}


def test_seules_les_echelles_longues(script24, dossiers):
    cas = script24.hurst_long(script24.lire(dossiers / "bl", "hurst.csv"), "n_lignes_tombees")
    assert {H for v in cas.values() for _, H, _, _ in v} == {0.25}
    G, bas, haut = script24.bande(cas)[0]
    assert (G, bas, haut) == (0.1, pytest.approx(0.481), 0.58)


def test_convention_verifiee(script24, dossiers):
    with pytest.raises(SystemExit, match="blackout"):
        _lancer(script24, dossiers, principal="tt")


def test_pas_d_ecrasement(script24, dossiers):
    _lancer(script24, dossiers)
    with pytest.raises(FileExistsError):
        _lancer(script24, dossiers)


def test_valeur_hors_cadre(script24, dossiers):
    _ecrire(dossiers / "loin", 0.25, "blackout", periode=20_000.0)
    with pytest.raises(SystemExit, match="hors du cadre"):
        _lancer(script24, dossiers, principal="loin")


def test_dossier_absent(script24, dossiers):
    with pytest.raises(SystemExit, match="introuvable"):
        _lancer(script24, dossiers, principal="rien")
