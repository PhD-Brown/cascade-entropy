"""Six centralités nodales T, F, K et comparaison des classements (option B, lot 2).

Contrôles analytiques (triangle, arbre, cycle, étoile), contrôles physiques
(Thomson, identité DC, conservation, invariance au nœud de référence et à
l'orientation, équivalence des branches parallèles) et contrôles numériques
(ex æquo, séries constantes). Les tests ne lisent aucun fichier du dépôt et ne
dépendent d'aucun autre test. Le dernier groupe exécute le script 14 sur de
fausses tables du lot 1 écrites dans un dossier temporaire.
"""

from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.centralites_noeuds import (
    GrapheElectrique,
    calculer_centralites,
    comparaison,
    distances,
    flux_transfert,
    fusionner_branches,
    incidence,
    intermediarite_courant,
    laplacien_pondere,
    pseudo_inverse_laplacien,
    rangs,
    resistance_effective,
    spearman,
    valeurs_nettoyees,
)

RACINE = Path(__file__).resolve().parents[1]


def triangle(x_ac: float) -> GrapheElectrique:
    """A = 0, B = 1, C = 2 ; x(AB) = x(BC) = 1, x(AC) = x_ac."""
    return fusionner_branches(3, [[0, 1], [1, 2], [0, 2]], [1.0, 1.0, x_ac])


def graphe_aleatoire(n: int, m_extra: int, graine: int) -> GrapheElectrique:
    """Arbre aléatoire plus m_extra arêtes : connexe, avec des boucles."""
    rng = np.random.default_rng(graine)
    aretes = {(int(rng.integers(0, i)), i) for i in range(1, n)}
    while len(aretes) < n - 1 + m_extra:
        u, v = sorted(rng.choice(n, 2, replace=False).tolist())
        aretes.add((u, v))
    aretes = sorted(aretes)
    return fusionner_branches(n, aretes, rng.uniform(0.05, 1.0, len(aretes)))


# --------------------------------------------------------------------------
# Contrôles analytiques
# --------------------------------------------------------------------------


def test_triangle_exemple_du_projet():
    g = triangle(3.0)
    c = calculer_centralites(g)
    # Participation de B au transfert A -> C : T = 0, F = 1, K = 0,6.
    np.testing.assert_allclose(c.intermediarite_T, [0, 0, 0])
    np.testing.assert_allclose(c.intermediarite_F, [0, 1, 0])
    np.testing.assert_allclose(c.intermediarite_K, [0.2, 0.6, 0.2], atol=1e-12)
    r = resistance_effective(g)
    assert r[0, 2] == pytest.approx(1.2)              # (1/3 + 1/2)^-1
    assert r[0, 1] == pytest.approx(0.8)              # 1 // (1 + 3)
    # Arêtes triées après fusion : AB, AC, BC. 60 % passe par B, 40 % en direct.
    np.testing.assert_allclose(flux_transfert(g, 0, 2), [0.6, 0.4, 0.6], atol=1e-12)
    d = distances(g)
    assert d["T"][0, 2] == 1 and d["F"][0, 2] == pytest.approx(2.0)
    # Proximité : (N - 1) / somme des distances.
    np.testing.assert_allclose(c.proximite_F, [2 / 3, 1, 2 / 3])
    np.testing.assert_allclose(c.proximite_K, [2 / 2.0, 2 / 1.6, 2 / 2.0])


def test_triangle_chemins_ex_aequo_partages():
    c = calculer_centralites(triangle(2.0))
    # Les deux chemins A-C (direct, x = 2) et A-B-C (x = 1 + 1) sont égaux.
    np.testing.assert_allclose(c.intermediarite_F, [0, 0.5, 0])
    np.testing.assert_allclose(c.intermediarite_K, [0.25, 0.5, 0.25], atol=1e-12)


def test_cycle_de_quatre_partage_les_paires_opposees():
    g = fusionner_branches(4, [[0, 1], [1, 2], [2, 3], [3, 0]], [1, 1, 1, 1])
    c = calculer_centralites(g)
    # Chaque nœud reçoit la moitié d'une paire opposée, divisée par 3 paires.
    np.testing.assert_allclose(c.intermediarite_T, [1 / 6] * 4)
    np.testing.assert_allclose(c.intermediarite_F, [1 / 6] * 4)


def test_etoile():
    g = fusionner_branches(4, [[0, 1], [0, 2], [0, 3]], [1.0, 2.0, 3.0])
    c = calculer_centralites(g)
    for b in (c.intermediarite_T, c.intermediarite_F, c.intermediarite_K):
        np.testing.assert_allclose(b, [1, 0, 0, 0], atol=1e-12)


def test_arbre_pondere_F_egale_K():
    rng = np.random.default_rng(3)
    n = 12
    aretes = [(int(rng.integers(0, i)), i) for i in range(1, n)]
    g = fusionner_branches(n, aretes, rng.uniform(0.1, 2.0, n - 1))
    d = distances(g)
    np.testing.assert_allclose(d["K"], d["F"], rtol=1e-10, atol=1e-12)
    c = calculer_centralites(g)
    np.testing.assert_allclose(c.proximite_K, c.proximite_F, rtol=1e-10)
    # Chemin unique : les trois intermédiarités coïncident.
    np.testing.assert_allclose(c.intermediarite_F, c.intermediarite_T, atol=1e-12)
    np.testing.assert_allclose(c.intermediarite_K, c.intermediarite_T, atol=1e-10)


# --------------------------------------------------------------------------
# Contrôles physiques
# --------------------------------------------------------------------------


@pytest.mark.parametrize("graine", [0, 1, 2])
def test_thomson_et_identite_dc(graine):
    g = graphe_aleatoire(15, 10, graine)
    d = distances(g)
    assert np.all(d["K"] <= d["F"] + 1e-12)           # R_ij <= d^F_ij
    plus = pseudo_inverse_laplacien(g)
    a = incidence(g)
    for s, t in [(0, 7), (3, 14), (5, 9)]:
        f = flux_transfert(g, s, t, plus)
        injection = np.zeros(g.n_noeuds)
        injection[s], injection[t] = 1, -1
        np.testing.assert_allclose(a.T @ f, injection, atol=1e-12)          # conservation
        theta = plus[:, s] - plus[:, t]
        assert theta[s] - theta[t] == pytest.approx(d["K"][s, t])          # identité DC
        assert np.sum(g.reactances * f ** 2) == pytest.approx(d["K"][s, t])  # énergie = R


def test_pseudo_inverse_moore_penrose():
    g = graphe_aleatoire(10, 6, 4)
    lap, plus = laplacien_pondere(g), pseudo_inverse_laplacien(g)
    np.testing.assert_allclose(lap @ plus @ lap, lap, atol=1e-10)
    np.testing.assert_allclose(plus @ lap @ plus, plus, atol=1e-10)
    np.testing.assert_allclose(plus.sum(axis=1), 0, atol=1e-10)   # solution de moyenne nulle


def test_invariance_au_noeud_de_reference():
    """Les flux obtenus avec L+ égalent ceux d'un calcul avec un nœud de référence."""
    g = graphe_aleatoire(12, 8, 5)
    lap = laplacien_pondere(g)
    for reference in (0, 6, 11):
        garde = np.arange(g.n_noeuds) != reference
        injection = np.zeros(g.n_noeuds)
        injection[2], injection[9] = 1, -1
        theta = np.zeros(g.n_noeuds)
        theta[garde] = np.linalg.solve(lap[np.ix_(garde, garde)], injection[garde])
        f_reference = g.susceptances * (incidence(g) @ theta)
        np.testing.assert_allclose(f_reference, flux_transfert(g, 2, 9), atol=1e-12)


def test_invariance_a_l_orientation():
    g = graphe_aleatoire(12, 8, 6)
    inverse = fusionner_branches(g.n_noeuds, g.aretes[:, ::-1], g.reactances)
    a, b = calculer_centralites(g).comme_dict(), calculer_centralites(inverse).comme_dict()
    for cle in a:
        np.testing.assert_allclose(a[cle], b[cle], atol=1e-12)


def test_branches_paralleles_equivalentes():
    # Deux branches 0-1 (x = 0,3 et 0,6) équivalent à une seule de x = 0,2.
    double = fusionner_branches(4, [[0, 1], [1, 0], [1, 2], [2, 3], [3, 0]], [0.3, 0.6, 0.5, 0.4, 0.7])
    simple = fusionner_branches(4, [[0, 1], [1, 2], [2, 3], [3, 0]], [0.2, 0.5, 0.4, 0.7])
    np.testing.assert_allclose(double.reactances, simple.reactances)
    a, b = calculer_centralites(double).comme_dict(), calculer_centralites(simple).comme_dict()
    for cle in a:
        np.testing.assert_allclose(a[cle], b[cle], atol=1e-12)


def test_intermediarite_courant_par_paires():
    """La version vectorisée égale la somme directe paire par paire."""
    g = graphe_aleatoire(9, 5, 7)
    a = np.abs(incidence(g)).T
    attendu = np.zeros(g.n_noeuds)
    for s, t in itertools.combinations(range(g.n_noeuds), 2):
        passage = 0.5 * a @ np.abs(flux_transfert(g, s, t))
        passage[[s, t]] = 0
        attendu += passage
    np.testing.assert_allclose(intermediarite_courant(g), attendu, rtol=1e-10)


# --------------------------------------------------------------------------
# Validations et contrôles numériques
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n, aretes, x, message", [
    (2, [[0, 1]], [1.0], "au moins 3"),
    (3, [[0, 1]], [1.0], "connexe"),
    (3, [[0, 1], [1, 2], [0, 0]], [1.0, 1.0, 1.0], "boucle"),
    (3, [[0, 1], [1, 2]], [1.0, -1.0], "strictement positive"),
])
def test_graphe_invalide(n, aretes, x, message):
    with pytest.raises(ValueError, match=message):
        GrapheElectrique(n, np.array(aretes), np.array(x))


def test_arete_en_double_refusee_sans_fusion():
    with pytest.raises(ValueError, match="double"):
        GrapheElectrique(3, np.array([[0, 1], [1, 0], [1, 2]]), np.array([1.0, 1.0, 1.0]))


def test_fusion_refuse_reactance_nulle():
    with pytest.raises(ValueError, match="strictement positive"):
        fusionner_branches(3, [[0, 1], [1, 2]], [0.0, 1.0])


def test_bruit_numerique_ne_cree_pas_de_rang():
    v = np.array([0.5, 1e-17, -2e-18, 0.5 * (1 + 1e-14), 0.2])
    np.testing.assert_array_equal(valeurs_nettoyees(v), [0.5, 0, 0, 0.5, 0.2])
    # Décroissant, rang moyen : 0,5 et 0,5 -> 1,5 ; 0,2 -> 3 ; les deux zéros -> 4,5.
    np.testing.assert_array_equal(rangs(v), [1.5, 4.5, 4.5, 1.5, 3])


def test_spearman_serie_constante_et_g_non_defini():
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    resultat = comparaison([1, 2, 3, 4], [4, 3, 2, 1], [1, 2, 3, 4])
    assert resultat["rho_TK"] == pytest.approx(1.0)
    assert resultat["rho_FK"] == pytest.approx(-1.0)
    assert resultat["delta_rho"] == pytest.approx(-2.0)
    assert np.isnan(resultat["g"])                     # rien à combler si rho(T,K) = 1


def test_comparaison_g():
    t, f, k = [1, 2, 3, 4, 5], [1, 2, 3, 5, 4], [1, 2, 4, 3, 5]
    r = comparaison(t, f, k)
    assert r["delta_rho"] == pytest.approx(r["rho_FK"] - r["rho_TK"])
    assert r["g"] == pytest.approx(r["delta_rho"] / (1 - r["rho_TK"]))


# --------------------------------------------------------------------------
# Script 14 sur de fausses tables du lot 1
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def script14():
    sys.path.insert(0, str(RACINE))
    nom = "script14_centralites_noeuds"
    spec = importlib.util.spec_from_file_location(nom, RACINE / "scripts" / "14_centralites_noeuds.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[nom] = module
    spec.loader.exec_module(module)
    return module


def _ecrire(chemin: Path, lignes: list[dict]) -> None:
    with chemin.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)


def faux_lot1(dossier: Path, nom: str = "jouet", dephasage: float = 0.0) -> Path:
    """Deux triangles reliés par un pont, une feuille, une paire parallèle et un transformateur."""
    dossier.mkdir(parents=True, exist_ok=True)
    branches = [(0, 1, 0.1, 0), (1, 2, 0.2, 0), (0, 2, 0.3, 0), (2, 3, 0.1, 0.95),
                (3, 4, 0.2, 0), (4, 5, 0.2, 0), (3, 5, 0.4, 0), (5, 6, 0.3, 0), (5, 6, 0.6, 0),
                (4, 7, 0.5, 0)]
    _ecrire(dossier / f"{nom}_noeuds.csv",
            [{"indice": i, "noeud": 10 * (i + 1), "type": 1, "tension_base_kv": 138,
              "degre_simple": 0, "degre_multigraphe": 0} for i in range(8)])
    _ecrire(dossier / f"{nom}_branches.csv",
            [{"branche": k, "indice_a": u, "indice_b": v, "noeud_a": 10 * (u + 1), "noeud_b": 10 * (v + 1),
              "x_pu": x, "rapport": tau, "dephasage_deg": dephasage if k == 0 else 0.0,
              "en_service": 1, "groupe_parallele": -1} for k, (u, v, x, tau) in enumerate(branches)]
           + [{"branche": 10, "indice_a": 0, "indice_b": 7, "noeud_a": 10, "noeud_b": 80, "x_pu": 0.1,
               "rapport": 0, "dephasage_deg": 0.0, "en_service": 0, "groupe_parallele": -1}])
    return dossier


def test_graphe_depuis_tables_applique_les_conventions(script14, tmp_path):
    lot1 = faux_lot1(tmp_path / "lot1")
    g, numeros = script14.graphe_depuis_tables(script14.lire_csv(lot1 / "jouet_noeuds.csv"),
                                               script14.lire_csv(lot1 / "jouet_branches.csv"))
    np.testing.assert_array_equal(numeros, 10 * np.arange(1, 9))
    x = dict(zip(map(tuple, g.aretes.tolist()), g.reactances))
    assert x[(2, 3)] == pytest.approx(0.1 * 0.95)       # x * tau
    assert x[(5, 6)] == pytest.approx(0.2)              # 0,3 // 0,6
    assert (0, 7) not in x                              # branche hors service ignorée
    assert len(g.aretes) == 9


def test_dephasage_refuse(script14, tmp_path):
    lot1 = faux_lot1(tmp_path / "lot1", dephasage=5.0)
    with pytest.raises(ValueError, match="Déphasage"):
        script14.graphe_depuis_tables(script14.lire_csv(lot1 / "jouet_noeuds.csv"),
                                      script14.lire_csv(lot1 / "jouet_branches.csv"))


def test_script_ecrit_les_sorties(script14, tmp_path):
    lot1 = faux_lot1(tmp_path / "lot1")
    data, figures = tmp_path / "data", tmp_path / "figures"
    metadata = script14.analyser(["jouet"], lot1, "essai", data, figures, perturbations=3)
    run = data / "14_centralites_noeuds" / "runs" / "essai"
    for nom in ("jouet_centralites.csv", "correlations.csv", "top_ecarts.csv", "ecarts_cycles.csv",
                "controles.json", "robustesse.csv", "metadata.json"):
        assert (run / nom).is_file(), nom
    for nom in ("correlations", "rangs_F_K_proximite", "rangs_F_K_intermediarite", "ecarts_cycles"):
        assert (figures / "14_centralites_noeuds" / "runs" / "essai" / f"{nom}.png").is_file(), nom
    table = script14.lire_csv(run / "jouet_centralites.csv")
    assert [int(l["dans_un_cycle"]) for l in table] == [1, 1, 1, 1, 1, 1, 0, 0]
    assert [int(l["degre"]) for l in table] == [2, 2, 3, 3, 3, 3, 1, 1]
    controles = json.loads((run / "controles.json").read_text(encoding="utf-8"))["jouet"]
    assert controles["thomson_respecte"] and controles["conservation_residu_max"] < 1e-12
    correlations = script14.lire_csv(run / "correlations.csv")
    assert {(l["famille"], l["ensemble"]) for l in correlations} == {
        (f, e) for f in ("proximite", "intermediarite") for e in ("tous", "sans_degre_1")}
    assert metadata["perturbations"]["tirages"] == 3


def test_script_n_ecrase_pas_un_run(script14, tmp_path):
    lot1 = faux_lot1(tmp_path / "lot1")
    script14.analyser(["jouet"], lot1, "essai", tmp_path / "d", tmp_path / "f")
    with pytest.raises(FileExistsError):
        script14.analyser(["jouet"], lot1, "essai", tmp_path / "d", tmp_path / "f")


def test_robustesse_reproductible(script14, tmp_path):
    lot1 = faux_lot1(tmp_path / "lot1")
    a = script14.robustesse("jouet", lot1, 4, 0.1, 7)
    b = script14.robustesse("jouet", lot1, 4, 0.1, 7)
    assert a == b
    with pytest.raises(ValueError):
        script14.robustesse("jouet", lot1, 0, 0.1, 7)


def test_script_signale_le_lot1_manquant(script14, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(script14, "DOSSIER_DATA", tmp_path)
    assert script14.main(["--run-id", "x", "--lot1", "absent"]) == 1
    assert "introuvables" in capsys.readouterr().err
