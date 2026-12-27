"""Lecture des cas MATPOWER et diagnostic structurel (option B, lot 1).

Les tests construisent de petits cas au format MATPOWER dans un dossier
temporaire, dont toutes les grandeurs se comptent à la main. Ils ne dépendent
d'aucun autre test et ne lisent aucun fichier du dépôt ni de data/.

Un dernier groupe de tests porte sur les vrais cas IEEE 39, IEEE 118 et
ACTIVSg200 : il ne s'exécute que si ces fichiers ont été téléchargés dans
data/matpower/, et il est sauté sinon.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.reseaux_matpower import (
    CasMatpower,
    diagnostic_structurel,
    lire_cas_matpower,
    lire_texte_matpower,
    table_branches,
    table_noeuds,
)

RACINE = Path(__file__).resolve().parents[1]

# Cas jouet : 5 nœuds numérotés 10, 20, 30, 40, 50 (non consécutifs).
#   10 ─ 20 ─ 30 ─ 10   triangle
#   20 ═ 40             deux branches parallèles (dont un transformateur)
#   30 ─ 50             branche hors service : le nœud 50 devient isolé
#   40 ─ 30             ferme une deuxième boucle
CAS_JOUET = """function mpc = jouet
%JOUET  Cas de test, commentaires ignorés ; même avec [ ] et ; dedans
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
	10	3	0	0	0	0	1	1	0	345	1	1.1	0.9;
	20	1	50	0	0	0	1	1	0	345	1	1.1	0.9;
	30	2	0	0	0	0	1	1	0	138	1	1.1	0.9;
	40	1	20	0	0	0	1	1	0	138	1	1.1	0.9;
	50	1	0	0	0	0	1	1	0	138	1	1.1	0.9;
];
mpc.branch = [
	10	20	0	0.10	0	0	0	0	0	0	1	-360	360;
	20	30	0	0.20	0	0	0	0	0	0	1	-360	360;
	30	10	0	0.30	0	0	0	0	0	0	1	-360	360;
	20	40	0	0.05	0	0	0	0	0.98	0	1	-360	360;
	40	20	0	0.06	0	0	0	0	0	0	1	-360	360;
	40	30	0	0.40	0	0	0	0	1	5	1	-360	360;
	30	50	0	0.50	0	0	0	0	0	0	0	-360	360;
];
mpc.bus_name = {
	'A; B';
};
"""


@pytest.fixture()
def cas_jouet(tmp_path) -> Path:
    chemin = tmp_path / "jouet.m"
    chemin.write_text(CAS_JOUET, encoding="utf-8")
    return chemin


def _remplacer(texte: str, ancien: str, nouveau: str) -> str:
    assert ancien in texte
    return texte.replace(ancien, nouveau)


# --------------------------------------------------------------------------
# Lecture
# --------------------------------------------------------------------------


def test_lecture_garde_l_ordre_et_la_numerotation(cas_jouet):
    cas = lire_cas_matpower(cas_jouet)
    assert cas.nom == "jouet"
    assert cas.base_mva == 100
    np.testing.assert_array_equal(cas.noeuds, [10, 20, 30, 40, 50])
    np.testing.assert_array_equal(cas.types_noeuds, [3, 1, 2, 1, 1])
    np.testing.assert_array_equal(cas.tensions_base_kv, [345, 345, 138, 138, 138])
    # Indices internes dans l'ordre de mpc.bus ; branches dans l'ordre du fichier.
    np.testing.assert_array_equal(cas.branches, [[0, 1], [1, 2], [2, 0], [1, 3], [3, 1], [3, 2], [2, 4]])
    np.testing.assert_allclose(cas.reactances, [0.10, 0.20, 0.30, 0.05, 0.06, 0.40, 0.50])
    np.testing.assert_array_equal(cas.rapports, [0, 0, 0, 0.98, 0, 1, 0])
    np.testing.assert_array_equal(cas.dephasages_deg, [0, 0, 0, 0, 0, 5, 0])
    np.testing.assert_array_equal(cas.en_service, [True] * 6 + [False])


def test_tableaux_proteges_en_ecriture(cas_jouet):
    cas = lire_cas_matpower(cas_jouet)
    with pytest.raises(ValueError):
        cas.reactances[0] = 1.0


def test_virgules_et_rangees_sur_une_ligne():
    texte = _remplacer(CAS_JOUET, "\t10\t20\t0\t0.10\t0\t0\t0\t0\t0\t0\t1\t-360\t360;\n",
                       "10, 20, 0, 0.10, 0, 0, 0, 0, 0, 0, 1, -360, 360; ")
    cas = lire_texte_matpower(texte, "virgules")
    assert cas.n_branches == 7
    np.testing.assert_array_equal(cas.branches[0], [0, 1])


@pytest.mark.parametrize("ancien, nouveau, message", [
    ("mpc.version = '2';", "mpc.version = '1';", "version 2"),
    ("mpc.version = '2';", "", "version 2"),
    ("mpc.baseMVA = 100;", "", "baseMVA"),
    ("mpc.branch = [", "mpc.branches = [", "mpc.branch"),
    ("\t30\t50\t0\t0.50", "\t30\t99\t0\t0.50", "absent"),
    ("\t40\t1\t20\t0", "\t40.5\t1\t20\t0", "entiers"),
    ("\t20\t30\t0\t0.20", "\t20\t30\t0\tabc", "non numérique"),
    ("\t30\t10\t0\t0.30\t0\t0\t0\t0\t0\t0\t1\t-360\t360;", "\t30\t10\t0\t0.30;", "longueur"),
    ("\t50\t1\t0", "\t40\t1\t0", "uniques"),
    ("\t30\t10\t0\t0.30", "\t30\t30\t0\t0.30", "lui-même"),
])
def test_cas_invalides_refuses(ancien, nouveau, message):
    with pytest.raises(ValueError, match=message):
        lire_texte_matpower(_remplacer(CAS_JOUET, ancien, nouveau), "invalide")


def test_reactance_non_finie_refusee():
    texte = _remplacer(CAS_JOUET, "\t20\t30\t0\t0.20", "\t20\t30\t0\tInf")
    with pytest.raises(ValueError, match="non finie"):
        lire_texte_matpower(texte, "infini")


def test_fichier_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        lire_cas_matpower(tmp_path / "absent.m")


def test_construction_directe_validee():
    base = dict(nom="direct", base_mva=100.0, noeuds=np.array([1, 2]),
                types_noeuds=np.array([3, 1]), tensions_base_kv=np.array([1.0, 1.0]),
                branches=np.array([[0, 1]]), reactances=np.array([0.1]),
                rapports=np.array([0.0]), dephasages_deg=np.array([0.0]),
                en_service=np.array([True]))
    assert CasMatpower(**base).n_noeuds == 2
    with pytest.raises(ValueError, match="booléen"):
        CasMatpower(**{**base, "en_service": np.array([1])})
    with pytest.raises(ValueError, match="hors du cas"):
        CasMatpower(**{**base, "branches": np.array([[0, 2]])})
    with pytest.raises(ValueError, match="baseMVA"):
        CasMatpower(**{**base, "base_mva": 0.0})


# --------------------------------------------------------------------------
# Diagnostic : chaque valeur se compte sur le dessin du cas jouet
# --------------------------------------------------------------------------


def test_diagnostic_compte_a_la_main(cas_jouet):
    d = diagnostic_structurel(lire_cas_matpower(cas_jouet))
    # 7 branches, 6 en service, dont 2 parallèles entre 20 et 40 : 5 arêtes simples.
    assert (d["n_noeuds"], d["n_branches_total"], d["n_branches_en_service"]) == (5, 7, 6)
    assert d["n_branches_hors_service"] == 1
    assert d["n_aretes_simples"] == 5
    # Le nœud 50 n'est relié que par la branche hors service : deux composantes.
    assert d["n_composantes"] == 2 and not d["connexe"]
    assert d["taille_plus_grande_composante"] == 4
    assert d["n_noeuds_degre_nul"] == 1
    # Degrés simples : 10→2, 20→3, 30→3, 40→2, 50→0 ; multigraphe : 20 et 40 gagnent 1.
    assert d["distribution_degre_simple"] == {0: 1, 2: 2, 3: 2}
    assert d["degre_simple"]["moyenne"] == pytest.approx(2.0)
    assert d["degre_multigraphe"]["moyenne"] == pytest.approx(12 / 5)
    assert d["n_noeuds_feuilles"] == 0
    assert d["paires_paralleles"] == [{"noeud_a": 20, "noeud_b": 40, "branches": 2}]
    assert d["n_branches_dans_paires_paralleles"] == 2
    # Transformateurs : rapports 0.98 et 1 (non nuls), dont un hors {0, 1} ; un déphasage.
    assert (d["n_rapport_non_nul"], d["n_rapport_hors_0_1"], d["n_dephasage_non_nul"]) == (2, 1, 1)
    # Tensions de base différentes : 20–30, 30–10, et 20–40 deux fois (345 contre 138 kV).
    assert d["n_tensions_base_differentes"] == 4
    assert d["reactance_min_pu"] == pytest.approx(0.05)
    assert d["reactance_max_pu"] == pytest.approx(0.40)   # 0.50 est hors service
    # mu = m - n + c : multigraphe 6 - 5 + 2 = 3, graphe simple 5 - 5 + 2 = 2.
    assert d["rang_cyclomatique_multigraphe"] == 3
    assert d["rang_cyclomatique_simple"] == 2
    assert d["maillage_buhl_simple"] == pytest.approx(2 / 5)
    assert d["rapport_cyclomatique_aretes_simple"] == pytest.approx(2 / 5)
    # Aucun pont parmi les 5 arêtes simples (deux triangles partageant 20–30) ;
    # 4 nœuds sur 5 sont dans un cycle, le nœud 50 est isolé.
    assert d["fraction_aretes_dans_un_cycle"] == pytest.approx(1.0)
    assert d["fraction_noeuds_dans_un_cycle"] == pytest.approx(4 / 5)
    assert d["niveaux_tension_kv"] == {"138": 3, "345": 2}
    json.dumps(d)  # sérialisable tel quel


def test_arbre_a_rang_cyclomatique_nul():
    texte = """mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
1 3 0 0 0 0 1 1 0 1;
2 1 0 0 0 0 1 1 0 1;
3 1 0 0 0 0 1 1 0 1;
4 1 0 0 0 0 1 1 0 1;
];
mpc.branch = [
1 2 0 1 0 0 0 0 0 0 1;
2 3 0 1 0 0 0 0 0 0 1;
2 4 0 1 0 0 0 0 0 0 1;
];
"""
    d = diagnostic_structurel(lire_texte_matpower(texte, "etoile"))
    assert d["connexe"] and d["rang_cyclomatique_simple"] == 0
    assert d["n_noeuds_feuilles"] == 3
    assert d["distribution_degre_simple"] == {1: 3, 3: 1}
    assert d["fraction_aretes_dans_un_cycle"] == 0.0
    assert d["fraction_noeuds_dans_un_cycle"] == 0.0


def test_ponts_triangle_avec_queue():
    from cascade_entropy.reseaux_matpower import noeuds_dans_un_cycle, ponts_graphe_simple
    # Triangle 0-1-2, puis une queue 2-3-4 : les deux arêtes de la queue sont des ponts.
    aretes = np.array([[0, 1], [1, 2], [0, 2], [2, 3], [3, 4]])
    ponts = ponts_graphe_simple(5, aretes)
    assert ponts == {(2, 3), (3, 4)}
    np.testing.assert_array_equal(noeuds_dans_un_cycle(5, aretes, ponts), [1, 1, 1, 0, 0])
    # Deux triangles reliés par un pont 2-3 : seul ce pont est détecté.
    aretes = np.array([[0, 1], [1, 2], [0, 2], [2, 3], [3, 4], [4, 5], [3, 5]])
    assert ponts_graphe_simple(6, aretes) == {(2, 3)}


def test_reactances_nulles_et_negatives_comptees():
    texte = _remplacer(CAS_JOUET, "\t10\t20\t0\t0.10", "\t10\t20\t0\t-0.10")
    texte = _remplacer(texte, "\t20\t30\t0\t0.20", "\t20\t30\t0\t0")
    d = diagnostic_structurel(lire_texte_matpower(texte, "signes"))
    assert (d["n_reactances_negatives"], d["n_reactances_nulles"]) == (1, 1)
    assert d["reactance_min_pu"] == pytest.approx(-0.10)


def test_diagnostic_independant_de_l_orientation(cas_jouet):
    texte = CAS_JOUET.replace("\t10\t20\t0\t0.10", "\t20\t10\t0\t0.10")
    a = diagnostic_structurel(lire_cas_matpower(cas_jouet))
    b = diagnostic_structurel(lire_texte_matpower(texte, "jouet"))
    assert a == b


def test_tables_noeuds_et_branches(cas_jouet):
    cas = lire_cas_matpower(cas_jouet)
    noeuds = table_noeuds(cas)
    assert [n["degre_simple"] for n in noeuds] == [2, 3, 3, 2, 0]
    assert [n["degre_multigraphe"] for n in noeuds] == [2, 4, 3, 3, 0]
    assert [n["dans_un_cycle"] for n in noeuds] == [1, 1, 1, 1, 0]
    branches = table_branches(cas)
    assert [b["groupe_parallele"] for b in branches] == [-1, -1, -1, 0, 0, -1, -1]
    assert branches[3]["noeud_a"] == 20 and branches[3]["noeud_b"] == 40
    assert branches[6]["en_service"] == 0


# --------------------------------------------------------------------------
# Script 13 : sorties écrites dans un dossier temporaire
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def script13():
    sys.path.insert(0, str(RACINE))
    nom = "script13_reseaux_matpower"
    spec = importlib.util.spec_from_file_location(nom, RACINE / "scripts" / "13_reseaux_matpower.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[nom] = module
    spec.loader.exec_module(module)
    return module


def test_script_ecrit_toutes_les_sorties(script13, cas_jouet, tmp_path):
    data, figures = tmp_path / "data", tmp_path / "figures"
    metadata = script13.analyser([cas_jouet], "essai", data, figures)
    run = data / "13_reseaux_matpower" / "runs" / "essai"
    for nom in ("diagnostic_reseaux.csv", "jouet_diagnostic.json", "jouet_noeuds.csv",
                "jouet_branches.csv", "metadata.json"):
        assert (run / nom).is_file(), nom
    assert (figures / "13_reseaux_matpower" / "runs" / "essai" / "distribution_degres.png").is_file()
    with (run / "diagnostic_reseaux.csv").open(encoding="utf-8") as f:
        ligne = next(csv.DictReader(f))
    assert ligne["cas"] == "jouet" and ligne["rang_cyclomatique_simple"] == "2"
    entree = metadata["entrees"][0]
    assert entree["sha256"] == script13.sha256(cas_jouet)
    assert entree["conforme_matpower_epingle"] is None   # cas hors liste épinglée


def test_script_n_ecrase_pas_un_run(script13, cas_jouet, tmp_path):
    data, figures = tmp_path / "data", tmp_path / "figures"
    script13.analyser([cas_jouet], "essai", data, figures)
    with pytest.raises(FileExistsError):
        script13.analyser([cas_jouet], "essai", data, figures)


def test_script_n_ecrit_rien_si_un_cas_est_invalide(script13, cas_jouet, tmp_path):
    mauvais = tmp_path / "mauvais.m"
    mauvais.write_text("mpc.version = '1';", encoding="utf-8")
    with pytest.raises(ValueError):
        script13.analyser([cas_jouet, mauvais], "essai", tmp_path / "d", tmp_path / "f")
    assert not (tmp_path / "d").exists()


def test_script_signale_les_cas_manquants(script13, tmp_path, capsys):
    code = script13.main(["--run-id", "x", "--dossier-cas", str(tmp_path)])
    assert code == 1
    assert "introuvables" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Vrais cas MATPOWER (sautés s'ils ne sont pas dans data/matpower/)
# --------------------------------------------------------------------------

DOSSIER_MATPOWER = RACINE / "data" / "matpower"
ATTENDU = {
    # nœuds, branches, arêtes simples, rang cyclomatique simple, paires parallèles
    "case39": (39, 46, 46, 8, 0),
    "case118": (118, 186, 179, 62, 7),
    "case_ACTIVSg200": (200, 245, 245, 46, 0),
}


@pytest.mark.parametrize("nom", sorted(ATTENDU))
def test_vrais_cas_matpower(nom):
    chemin = DOSSIER_MATPOWER / f"{nom}.m"
    if not chemin.is_file():
        pytest.skip(f"{chemin} absent (cas non téléchargé)")
    d = diagnostic_structurel(lire_cas_matpower(chemin))
    obtenu = (d["n_noeuds"], d["n_branches_en_service"], d["n_aretes_simples"],
              d["rang_cyclomatique_simple"], d["n_paires_paralleles"])
    assert obtenu == ATTENDU[nom]
    assert d["connexe"] and d["n_reactances_negatives"] == 0 and d["n_reactances_nulles"] == 0
