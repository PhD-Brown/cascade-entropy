"""Option `--regimes` de `24_figures_so2.py`, sur un tableau synthétique."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script24():
    spec = importlib.util.spec_from_file_location(
        "script24_regimes", RACINE / "scripts" / "24_figures_so2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cas(frequence=100.0, lignes=5.0):
    return [{"n_noeuds": str(n), "G": str(G), "blackouts_par_300j": str(frequence),
             "lignes_par_blackout": str(lignes)} for n in (46, 94, 190) for G in (0.1, 1.0, 2.0)]


def test_positions(script24):
    """100 par 300 jours tombe sur la graduation 100 ; 5 lignes, à mi-hauteur."""
    texte = script24.tikz_regimes(_cas())
    y = math.log10(100) / math.log10(300) * script24.HAUTEUR
    assert f"({script24._x(0.1):.3f},{y:.3f}) -- ({script24._x(1.0):.3f},{y:.3f})" in texte
    y = script24.HAUTEUR / 2
    assert f"({script24._x(0.1):.3f},{y:.3f}) -- ({script24._x(1.0):.3f},{y:.3f})" in texte
    assert texte.count("\\begin{") == texte.count("\\end{") == 3


def test_repere_G_egal_1(script24):
    assert script24.tikz_regimes(_cas()).count(f"dashed,black!55] ({script24._x(1):.3f},0)") == 2


@pytest.mark.parametrize("cas", [_cas(frequence=400.0), _cas(frequence=0.5), _cas(lignes=12.0)])
def test_hors_cadre(script24, cas):
    with pytest.raises(SystemExit, match="hors du cadre"):
        script24.tikz_regimes(cas)


def test_colonnes_absentes(script24):
    with pytest.raises(SystemExit, match="Colonnes absentes"):
        script24.tikz_regimes([{"n_noeuds": "46", "G": "1"}])
