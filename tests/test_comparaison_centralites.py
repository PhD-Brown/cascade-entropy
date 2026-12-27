"""
Lot 4 : degré, vecteur propre, top-k et script 19.

Ces tests ne dépendent d'aucun autre test et n'en modifient aucun. Les valeurs
attendues viennent de solutions analytiques (étoile, chemin, cycle, deux nœuds
fortement couplés) ou d'une énumération complète des départages.

Le dernier groupe relit les données du lot 3 ; il est sauté si elles manquent.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.centralites_noeuds import fusionner_branches, rangs
from cascade_entropy.classements_centralites import (
    centralite_degre,
    centralite_vecteur_propre,
    correlation_rangs,
    localisation,
    probabilite_top,
    rang_normalise,
    rangs_decroissants,
    recouvrement_top,
    taille_top,
)

RACINE = Path(__file__).resolve().parents[1]


def graphe(n, aretes, x=None):
    """Graphe électrique d'essai ; réactances de 1 pu par défaut."""
    return fusionner_branches(n, np.array(aretes), np.ones(len(aretes)) if x is None else np.array(x, float))


def charger_script(nom):
    spec = importlib.util.spec_from_file_location("essai_" + nom[:2], RACINE / "scripts" / nom)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- 1. Degré ---------------------------------------------------------------


def test_degre_etoile_et_branches_paralleles():
    g = graphe(4, [(0, 1), (0, 2), (0, 3), (0, 1)], [0.5, 0.25, 1.0, 0.5])
    assert centralite_degre(g).tolist() == [3, 1, 1, 1]              # parallèles comptées une fois
    assert centralite_degre(g, pondere=True) == pytest.approx([9, 4, 4, 1])      # b = 2 + 2 ; 4 ; 1


# --- 2. Vecteur propre ------------------------------------------------------


def test_vecteur_propre_etoile_bipartie():
    # lambda_1 = racine(n - 1), centre 1/racine(2), feuilles 1/racine(2(n - 1)).
    n = 6
    x, info = centralite_vecteur_propre(graphe(n, [(0, i) for i in range(1, n)]))
    assert info["lambda_1"] == pytest.approx(math.sqrt(n - 1), rel=1e-12)
    assert x == pytest.approx([1 / math.sqrt(2)] + [1 / math.sqrt(2 * (n - 1))] * (n - 1), rel=1e-11)


def test_vecteur_propre_chemin():
    # x_i proportionnel à sin(i pi/(n + 1)), lambda_1 = 2 cos(pi/(n + 1)).
    n = 9
    x, info = centralite_vecteur_propre(graphe(n, [(i, i + 1) for i in range(n - 1)]))
    attendu = np.sin(np.arange(1, n + 1) * math.pi / (n + 1))
    assert info["lambda_1"] == pytest.approx(2 * math.cos(math.pi / (n + 1)), rel=1e-12)
    assert x == pytest.approx(attendu / np.linalg.norm(attendu), rel=1e-10)


def test_vecteur_propre_cycle_uniforme_et_tous_ex_aequo():
    x, _ = centralite_vecteur_propre(graphe(7, [(i, (i + 1) % 7) for i in range(7)]))
    assert x == pytest.approx(np.full(7, 1 / math.sqrt(7)))
    assert rangs_decroissants(x, 0.0).tolist() == [4.0] * 7


def test_vecteur_propre_precision_relative_des_petites_composantes():
    """
    Deux nœuds très couplés au bout d'une longue chaîne : loin d'eux, la
    composante décroît d'un facteur constant à chaque nœud, jusque sous 1e-16.
    La relation x_{i-1} + x_{i+1} = lambda_1 x_i doit tenir partout en relatif.
    """
    n = 24
    g = graphe(n, [(i, i + 1) for i in range(n - 1)], [0.05] + [1.0] * (n - 2))
    x, info = centralite_vecteur_propre(g, pondere=True)
    assert x.min() / x.max() < 1e-20
    assert info["residu_relatif_max"] < 1e-11
    i = np.arange(2, n - 1)
    assert x[i - 1] + x[i + 1] == pytest.approx(info["lambda_1"] * x[i], rel=1e-10)
    # Le nœud 1 a un voisin de plus que le nœud 0, puis tout décroît, sans faux ex æquo.
    assert rangs_decroissants(x, 0.0).tolist() == [2, 1, *range(3, n + 1)]


def test_vecteur_propre_invariant_par_echelle_et_permutation():
    aretes, b = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 3), (3, 4)], np.array([0.1, 0.4, 0.2, 0.9, 0.3, 0.6])
    x, _ = centralite_vecteur_propre(graphe(5, aretes, b), True)
    assert centralite_vecteur_propre(graphe(5, aretes, 7 * b), True)[0] == pytest.approx(x, rel=1e-10)
    p = np.array([3, 0, 4, 1, 2])                                   # nœud i renommé p[i]
    y, _ = centralite_vecteur_propre(graphe(5, [(p[u], p[v]) for u, v in aretes], b), True)
    assert y[p] == pytest.approx(x, rel=1e-10)


def test_vecteur_propre_refus():
    g = graphe(3, [(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        centralite_vecteur_propre(g, tolerance=0)
    with pytest.raises(RuntimeError):
        centralite_vecteur_propre(g, iterations_max=2)


def test_localisation_cas_limites():
    assert localisation(np.ones(10)) == pytest.approx({"n_effectif": 10, "fraction_effective": 1, "n_90": 9})
    assert localisation([0, 0, 3.0])["n_effectif"] == pytest.approx(1)
    assert localisation([1, 1, 0, 0])["n_effectif"] == pytest.approx(2)
    with pytest.raises(ValueError):
        localisation([0.0, 0.0])


# --- 3. Rangs et top-k ------------------------------------------------------


def test_rangs_identiques_au_lot_3_et_rang_normalise():
    v = np.array([5.0, 1e-17, 2.0, 2.0, 0.0])
    r = rangs_decroissants(v)
    assert r.tolist() == rangs(v).tolist() == [1, 4.5, 2.5, 2.5, 4.5]
    assert rang_normalise(r) == pytest.approx([1, 0.125, 0.625, 0.625, 0.125])
    assert rang_normalise([1, 2, 3]).tolist() == [1, 0.5, 0]        # 1 = le plus central
    with pytest.raises(ValueError):
        rang_normalise([0, 1, 2])


def test_taille_top():
    assert [taille_top(n, 0.05) for n in (14, 39, 57, 118, 2000)] == [1, 2, 3, 6, 100]
    assert taille_top(30, 0.10) == 3 and taille_top(200, 0.05) == 10     # pas de dérive d'arrondi
    with pytest.raises(ValueError):
        taille_top(10, 0)


def test_recouvrement_sans_ex_aequo():
    a, b = [1, 2, 3, 4, 5, 6], [2, 1, 6, 3, 4, 5]
    r = recouvrement_top(a, b, 3)
    assert r == {"recouvrement": pytest.approx(2 / 3), "minimum": pytest.approx(2 / 3),
                 "maximum": pytest.approx(2 / 3), "ex_aequo_limite": 0}
    assert recouvrement_top(a, a, 2)["recouvrement"] == 1
    assert recouvrement_top(a, [6, 5, 4, 3, 2, 1], 3)["recouvrement"] == 0


def _enumeration(valeurs, k):
    """Tous les tops k possibles quand on départage les ex æquo de toutes les façons."""
    n = len(valeurs)
    ordres = [o for o in itertools.permutations(range(n)) if all(valeurs[o[i]] >= valeurs[o[i + 1]]
                                                                 for i in range(n - 1))]
    return [set(o[:k]) for o in ordres]


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_recouvrement_ex_aequo_egal_a_l_enumeration(k):
    a, b = [3, 2, 2, 2, 1, 1], [1, 5, 4, 3, 6, 2]
    ta, tb = _enumeration(a, k), _enumeration(b, k)
    communs = [len(p & q) / k for p in ta for q in tb]
    r = recouvrement_top(rangs(a), rangs(b), k)
    assert r["recouvrement"] == pytest.approx(np.mean(communs))
    assert (r["minimum"], r["maximum"]) == (pytest.approx(min(communs)), pytest.approx(max(communs)))
    b2 = [2, 2, 2, 1, 1, 1]                                         # ex æquo dans les deux classements
    attendu = np.mean([len(p & q) / k for p in ta for q in _enumeration(b2, k)])
    assert recouvrement_top(rangs(a), rangs(b2), k)["recouvrement"] == pytest.approx(attendu)


def test_probabilites_somme_k_et_classement_constant_egale_le_hasard():
    r = rangs([1, 1, 1, 1, 0])
    for k in range(1, 6):
        assert probabilite_top(r, k).sum() == pytest.approx(k)
    assert recouvrement_top(np.full(8, 4.5), np.arange(1, 9), 2)["recouvrement"] == pytest.approx(2 / 8)
    with pytest.raises(ValueError):
        probabilite_top(r, 0)


def test_correlation_rangs():
    assert correlation_rangs([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert math.isnan(correlation_rangs([2, 2, 2], [1, 2, 3]))


# --- 4. Script 19 sur les données du lot 3 ----------------------------------

LOT1 = RACINE / "data/13_reseaux_matpower/runs/lot3"
NOMINAL = RACINE / "data/14_centralites_noeuds/runs/lot3-nominal"
donnees = pytest.mark.skipif(not (LOT1.is_dir() and (NOMINAL / "metadata.json").is_file()),
                             reason="données du lot 3 absentes")


@donnees
def test_script_coherent_avec_le_lot_3():
    s19 = charger_script("19_comparaison_centralites.py")
    for cas in ("case14", "case39"):
        t, _ = s19.table_noeuds(cas, LOT1, NOMINAL)
        publies = {(l["famille"], l["ensemble"]): l for l in s19.lire_csv(NOMINAL / "correlations.csv")
                   if l["cas"] == cas}
        for ligne in s19.comparer(cas, t):
            famille, modele = ligne["indicateur"].rsplit("_", 1)
            if ligne["reference"] == f"{famille}_K":
                assert ligne["rho"] == pytest.approx(float(publies[famille, "tous"][f"rho_{modele}K"]), abs=1e-12)


@donnees
def test_script_chaine_complete_et_refus(tmp_path):
    s19 = charger_script("19_comparaison_centralites.py")
    data, figures = tmp_path / "data", tmp_path / "figures"
    lot1 = data / "13_reseaux_matpower/runs/mini"
    run = data / "14_centralites_noeuds/runs/nominal"
    lot1.mkdir(parents=True)
    run.mkdir(parents=True)
    entrees = []
    for cas in ("case14", "case57"):
        for f in (f"{cas}_noeuds.csv", f"{cas}_branches.csv"):
            (lot1 / f).write_bytes((LOT1 / f).read_bytes())
            entrees.append({"fichier": "C:\\ailleurs\\mini\\" + f, "sha256": s19.sha256(lot1 / f)})
        (run / f"{cas}_centralites.csv").write_bytes((NOMINAL / f"{cas}_centralites.csv").read_bytes())
    meta = {"lot1": "C:\\ailleurs\\mini", "entrees": entrees, "cas": ["case14", "case57"], "conventions": {}}
    (run / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    rendu = s19.analyser("essai", "mini", ["nominal"], None, data, figures)
    sortie = data / "19_comparaison_centralites/runs/essai"
    assert rendu["ensembles"] == {"tous": ["case14", "case57"], "grands": ["case57"]}
    assert len(s19.lire_csv(sortie / "comparaisons.csv")) == 2 * 2 * 8
    assert all((figures / "19_comparaison_centralites/runs/essai" / f).is_file() for f in rendu["sorties_figures"])
    noeuds = s19.lire_csv(sortie / "noeuds/case14.csv")
    premier = min(noeuds, key=lambda l: float(l["rang_proximite_K"]))
    assert float(premier["rang_normalise_proximite_K"]) == 1

    with pytest.raises(FileExistsError):
        s19.analyser("essai", "mini", ["nominal"], None, data, figures)
    with pytest.raises(ValueError):
        s19.analyser("../sortie", "mini", ["nominal"], None, data, figures)
    (lot1 / "case14_branches.csv").write_text("modifié", encoding="utf-8")
    with pytest.raises(ValueError, match="a changé"):
        s19.analyser("essai2", "mini", ["nominal"], None, data, figures)
