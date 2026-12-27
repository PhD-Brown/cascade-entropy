"""Lot 3 de l'option B : élargissement aux 12 cas, reprise des perturbations, synthèse.

Ces tests ne dépendent d'aucun autre test et n'en modifient aucun. Ils écrivent
leurs fichiers dans des dossiers temporaires (``tmp_path``). Les seuls tests
qui lisent des données du dépôt sont les tests de non-régression sur les trois
réseaux initiaux : ils sont sautés si ``data/matpower`` ne contient pas les cas.

Groupes :

1. intermédiarité de courant par tri : égalité exacte (à l'arrondi près) avec
   la méthode par paires du lot 2, valeurs analytiques, option invalide ;
2. lecture MATPOWER du lot 3 : résistances, liaisons HVDC, statistiques des
   réactances, particularités du modèle DC ;
3. script 13 : empreintes des 12 cas, option --lot3, nouvelles tables ;
4. script 14 : options --methode-courant et --sans-figures, nouvelles sorties ;
5. script 15 : mêmes tirages que le script 14, interruption et reprise ;
6. disposition des schémas : reproductibilité et cas simples ;
7. script 16 : chaîne complète 13 -> 14 -> 15 -> 16 et refus des runs
   incompatibles.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from cascade_entropy.centralites_noeuds import (
    METHODES_COURANT,
    calculer_centralites,
    centralites_ponderees,
    centralites_topologiques,
    fusionner_branches,
    intermediarite_courant,
    pseudo_inverse_laplacien,
)
from cascade_entropy.disposition_graphes import disposition_reseau, distances_topologiques, stress
from cascade_entropy.reseaux_matpower import (
    CasMatpower,
    lire_texte_matpower,
    particularites_modele_dc,
    statistiques_reactances,
)

RACINE = Path(__file__).resolve().parents[1]
CAS_REELS = RACINE / "data" / "matpower"


def charger_script(nom_fichier: str):
    """Charge un script numéroté comme module (nom unique propre à ce fichier de tests)."""
    nom = "lot3_" + nom_fichier.replace(".py", "")
    if nom in sys.modules:
        return sys.modules[nom]
    spec = importlib.util.spec_from_file_location(nom, RACINE / "scripts" / nom_fichier)
    module = importlib.util.module_from_spec(spec)
    sys.modules[nom] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def s13():
    return charger_script("13_reseaux_matpower.py")


@pytest.fixture(scope="module")
def s14():
    return charger_script("14_centralites_noeuds.py")


@pytest.fixture(scope="module")
def s15():
    return charger_script("15_robustesse_centralites.py")


@pytest.fixture(scope="module")
def s16():
    return charger_script("16_synthese_centralites.py")


def graphe_hasard(n: int, extra: int, graine: int):
    """Arbre aléatoire plus ``extra`` arêtes : connexe, avec des boucles et souvent des feuilles."""
    rng = np.random.default_rng(graine)
    aretes = {(int(rng.integers(0, i)), i) for i in range(1, n)}
    while len(aretes) < n - 1 + extra:
        u, v = sorted(rng.choice(n, 2, replace=False).tolist())
        aretes.add((u, v))
    aretes = sorted(aretes)
    return fusionner_branches(n, aretes, rng.uniform(0.01, 1.0, len(aretes)))


# --------------------------------------------------------------------------
# 1. Intermédiarité de courant par tri
# --------------------------------------------------------------------------


@pytest.mark.parametrize("graine", range(6))
def test_tri_egale_paires(graine):
    g = graphe_hasard(25 + 5 * graine, 3 + 4 * graine, graine)
    plus = pseudo_inverse_laplacien(g)
    a = intermediarite_courant(g, plus, methode="paires")
    b = intermediarite_courant(g, plus, methode="tri")
    np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-10 * a.max())


def test_tri_valeurs_analytiques():
    # Triangle AB = BC = 1, AC = 3 : 60 % du transfert A -> C passe par B.
    g = fusionner_branches(3, [[0, 1], [1, 2], [0, 2]], [1.0, 1.0, 3.0])
    np.testing.assert_allclose(intermediarite_courant(g, methode="tri"), [0.2, 0.6, 0.2], atol=1e-12)
    # Étoile à 4 branches : le centre porte les 6 paires de feuilles, les feuilles rien.
    etoile = fusionner_branches(5, [[0, k] for k in range(1, 5)], [0.3, 0.1, 0.7, 0.2])
    np.testing.assert_allclose(intermediarite_courant(etoile, methode="tri"), [6, 0, 0, 0, 0], atol=1e-12)


def test_centralites_avec_tri_egales_au_defaut():
    g = graphe_hasard(30, 10, 42)
    a = calculer_centralites(g).comme_dict()
    b = calculer_centralites(g, methode_courant="tri").comme_dict()
    for k in a:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-10, atol=1e-12, err_msg=k)


def test_centralites_separees_coherentes():
    g = graphe_hasard(20, 6, 3)
    tout = calculer_centralites(g).comme_dict()
    morceaux = centralites_topologiques(g) | centralites_ponderees(g)
    assert set(morceaux) == set(tout)
    for k in tout:
        np.testing.assert_array_equal(morceaux[k], tout[k])


def test_methode_inconnue_refusee():
    g = graphe_hasard(10, 2, 0)
    assert METHODES_COURANT == ("paires", "tri")
    with pytest.raises(ValueError, match="methode"):
        intermediarite_courant(g, methode="rapide")
    with pytest.raises(ValueError):
        calculer_centralites(g, methode_courant="rapide")


@pytest.mark.skipif(not (CAS_REELS / "case118.m").is_file(), reason="cas MATPOWER absents")
@pytest.mark.parametrize("nom", ["case39", "case118", "case_ACTIVSg200"])
def test_non_regression_reseaux_initiaux(nom, s14, tmp_path):
    """Sur les trois réseaux du lot 2 : rangs identiques et corrélations égales avec les deux méthodes."""
    from cascade_entropy.reseaux_matpower import lire_cas_matpower, table_branches, table_noeuds
    if not (CAS_REELS / f"{nom}.m").is_file():
        pytest.skip(f"{nom} absent")
    cas = lire_cas_matpower(CAS_REELS / f"{nom}.m")
    noeuds = [{k: str(v) for k, v in l.items()} for l in table_noeuds(cas)]
    branches = [{k: str(v) for k, v in l.items()} for l in table_branches(cas)]
    g, _ = s14.graphe_depuis_tables(noeuds, branches)
    a = calculer_centralites(g).comme_dict()
    b = calculer_centralites(g, "tri").comme_dict()
    from cascade_entropy.centralites_noeuds import comparaison, rangs
    for k in a:
        np.testing.assert_array_equal(rangs(a[k]), rangs(b[k]), err_msg=k)
    for fam in ("proximite", "intermediarite"):
        ca = comparaison(a[f"{fam}_T"], a[f"{fam}_F"], a[f"{fam}_K"])
        cb = comparaison(b[f"{fam}_T"], b[f"{fam}_F"], b[f"{fam}_K"])
        assert ca == cb


# --------------------------------------------------------------------------
# 2. Lecture MATPOWER du lot 3
# --------------------------------------------------------------------------


def texte_cas(nom: str = "jouet3", x_ab: float = 0.1, dcline: bool = True, x_neg: bool = False,
              dephasage: float = 0.0) -> str:
    """
    Cas jouet : 5 nœuds (10, 20, 30, 40, 50). Triangle 10-20-30, deux lignes
    parallèles 30-40, une antenne 40-50 (transformateur, rapport 0,5), une
    branche hors service 10-50 et une liaison HVDC 10-50 en service, une hors
    service. Les résistances sont choisies pour que r >= x sur une branche.
    """
    x_ca = -0.2 if x_neg else 0.2
    branches = [
        (10, 20, 0.05, x_ab, 0, dephasage, 1), (20, 30, 0.40, 0.2, 0, 0, 1), (30, 10, 0.02, x_ca, 0, 0, 1),
        (30, 40, 0.01, 0.3, 0, 0, 1), (30, 40, 0.01, 0.6, 0, 0, 1), (40, 50, 0.0, 0.2, 0.5, 0, 1),
        (10, 50, 0.01, 0.1, 0, 0, 0),
    ]
    bus = "\n".join(f"\t{b}\t{1 if b != 10 else 3}\t0\t0\t0\t0\t1\t1\t0\t{230 if b != 50 else 13.8}\t1\t1.1\t0.9;"
                    for b in (10, 20, 30, 40, 50))
    br = "\n".join(f"\t{a}\t{b}\t{r}\t{x}\t0\t0\t0\t0\t{tau}\t{phi}\t{st}\t-360\t360;"
                   for a, b, r, x, tau, phi, st in branches)
    dc = ("mpc.dcline = [\n\t10\t50\t1\t0\t0\t0\t0\t1\t1\t-100\t100\t-Inf\tInf\t-Inf\tInf\t0\t0;\n"
          "\t20\t40\t0\t0\t0\t0\t0\t1\t1\t-100\t100\t-Inf\tInf\t-Inf\tInf\t0\t0;\n];\n") if dcline else ""
    return (f"function mpc = {nom}\n%% commentaire\nmpc.version = '2';\nmpc.baseMVA = 100;\n"
            f"mpc.bus = [\n{bus}\n];\nmpc.branch = [\n{br}\n];\n{dc}")


def test_resistances_et_hvdc_lus():
    cas = lire_texte_matpower(texte_cas(), "jouet3")
    np.testing.assert_allclose(cas.resistances, [0.05, 0.40, 0.02, 0.01, 0.01, 0.0, 0.01])
    assert cas.n_liaisons_hvdc == 1                      # la seconde est hors service
    assert lire_texte_matpower(texte_cas(dcline=False), "j").n_liaisons_hvdc == 0


def test_cas_construit_sans_champs_lot3():
    base = dict(nom="x", base_mva=100.0, noeuds=np.array([1, 2]), types_noeuds=np.array([3, 1]),
                tensions_base_kv=np.array([230.0, 230.0]), branches=np.array([[0, 1]]),
                reactances=np.array([0.1]), rapports=np.array([0.0]), dephasages_deg=np.array([0.0]),
                en_service=np.array([True]))
    cas = CasMatpower(**base)
    assert cas.resistances is None and cas.n_liaisons_hvdc == 0
    assert np.isnan(particularites_modele_dc(cas)["r_sur_x_mediane"])
    with pytest.raises(ValueError):
        CasMatpower(**base, resistances=np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        CasMatpower(**base, n_liaisons_hvdc=-1)


def test_statistiques_reactances_valeurs_a_la_main():
    lignes = {l["grandeur"]: l for l in statistiques_reactances(lire_texte_matpower(texte_cas(), "j"))}
    # Branches en service : x = 0,1 ; 0,2 ; 0,2 ; 0,3 ; 0,6 ; 0,2 (la 10-50 est hors service).
    brute = lignes["x_brute"]
    assert brute["n"] == 6 and brute["moyenne"] == pytest.approx(1.6 / 6)
    assert brute["mediane"] == pytest.approx(0.2) and brute["max"] == pytest.approx(0.6)
    # x * tau : la branche 40-50 a tau = 0,5, donc 0,1.
    assert lignes["x_tau"]["min"] == pytest.approx(0.1) and lignes["x_tau"]["moyenne"] == pytest.approx(1.5 / 6)
    # Équivalentes : 30-40 fusionnées (0,3 // 0,6 = 0,2), donc 5 arêtes : 0,1 ; 0,2 ; 0,2 ; 0,2 ; 0,1.
    eq = lignes["x_equivalente"]
    assert eq["n"] == 5 and eq["moyenne"] == pytest.approx(0.8 / 5)
    assert eq["coefficient_variation"] == pytest.approx(np.std([0.1, 0.2, 0.2, 0.2, 0.1]) / 0.16)


def test_x_equivalente_non_definie_si_x_negative():
    lignes = {l["grandeur"]: l for l in statistiques_reactances(lire_texte_matpower(texte_cas(x_neg=True), "j"))}
    assert lignes["x_equivalente"]["n"] == 0 and np.isnan(lignes["x_equivalente"]["moyenne"])


def test_particularites_modele_dc():
    p = particularites_modele_dc(lire_texte_matpower(texte_cas(dephasage=3.0), "j"))
    assert p["n_liaisons_hvdc_en_service"] == 1
    assert p["n_dephaseurs_en_service"] == 1
    assert p["n_x_tau_non_positif"] == 0
    assert p["n_r_superieur_ou_egal_x"] == 1             # 20-30 : r = 0,4 > x = 0,2
    assert p["r_sur_x_max"] == pytest.approx(2.0)
    assert p["n_resistances_negatives"] == 0


# --------------------------------------------------------------------------
# 3. Script 13
# --------------------------------------------------------------------------


def test_empreintes_et_liste_des_12_cas(s13):
    assert len(s13.CAS_LOT3) == 12 and len(set(s13.CAS_LOT3)) == 12
    assert set(s13.CAS_LOT3) <= set(s13.SHA256_ATTENDUS)
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in s13.SHA256_ATTENDUS.values())
    assert s13.CAS_PAR_DEFAUT == ("case39", "case118", "case_ACTIVSg200")


@pytest.mark.skipif(not CAS_REELS.is_dir(), reason="cas MATPOWER absents")
def test_empreintes_des_fichiers_presents(s13):
    for nom in s13.CAS_LOT3:
        chemin = CAS_REELS / f"{nom}.m"
        if chemin.is_file():
            assert hashlib.sha256(chemin.read_bytes()).hexdigest() == s13.SHA256_ATTENDUS[nom], nom


def test_option_lot3(s13, tmp_path):
    chemins = s13.chemins_cas(None, tmp_path, lot3=True)
    assert [c.stem for c in chemins] == list(s13.CAS_LOT3)
    assert [c.stem for c in s13.chemins_cas(None, tmp_path)] == list(s13.CAS_PAR_DEFAUT)
    with pytest.raises(ValueError):
        s13.chemins_cas(["a.m"], tmp_path, lot3=True)
    assert s13.main(["--run-id", "x", "--lot3", "--cas", "a.m"]) == 2


def ecrire_cas(dossier: Path, nom: str, **kw) -> Path:
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{nom}.m"
    chemin.write_text(texte_cas(nom, **kw), encoding="utf-8")
    return chemin


def test_script13_nouvelles_tables(s13, tmp_path):
    chemin = ecrire_cas(tmp_path / "cas", "jouet3")
    s13.analyser([chemin], "r", tmp_path / "data", tmp_path / "fig")
    run = tmp_path / "data" / "13_reseaux_matpower" / "runs" / "r"
    reactances = list(csv.DictReader((run / "reactances.csv").open(encoding="utf-8")))
    assert [l["grandeur"] for l in reactances] == ["x_brute", "x_tau", "x_equivalente"]
    dc = list(csv.DictReader((run / "particularites_dc.csv").open(encoding="utf-8")))
    assert dc[0]["n_liaisons_hvdc_en_service"] == "1"
    assert (run / "diagnostic_reseaux.csv").is_file() and (run / "jouet3_branches.csv").is_file()


# --------------------------------------------------------------------------
# 4. Script 14
# --------------------------------------------------------------------------


def lot1_jouet(s13, tmp_path: Path, noms=("jouet3",), **kw) -> tuple[Path, Path]:
    """Écrit des cas jouets et lance le script 13 ; rend (dossier data, dossier du run lot 1)."""
    chemins = [ecrire_cas(tmp_path / "cas", nom, dcline=False, **kw) for nom in noms]
    data = tmp_path / "data"
    s13.analyser(chemins, "l1", data, tmp_path / "fig")
    return data, data / "13_reseaux_matpower" / "runs" / "l1"


def test_script14_tri_identique_et_nouvelles_sorties(s13, s14, tmp_path):
    data, lot1 = lot1_jouet(s13, tmp_path)
    figs = tmp_path / "fig"
    s14.analyser(["jouet3"], lot1, "a", data, figs)
    meta = s14.analyser(["jouet3"], lot1, "b", data, figs, methode_courant="tri", figures_lot2=False)
    ra = data / "14_centralites_noeuds" / "runs" / "a"
    rb = data / "14_centralites_noeuds" / "runs" / "b"
    lire = lambda chemin: list(csv.DictReader(chemin.open(encoding="utf-8")))
    assert lire(ra / "correlations.csv") == lire(rb / "correlations.csv")
    ta, tb = lire(ra / "jouet3_centralites.csv"), lire(rb / "jouet3_centralites.csv")
    for la, lb in zip(ta, tb):
        for k in la:
            if k.startswith("rang_"):
                assert la[k] == lb[k]
    for nom in ("nulles.csv", "controles_lot3.json", "durees.json"):
        assert (rb / nom).is_file(), nom
    assert meta["conventions"]["methode_courant"] == "tri"
    assert (figs / "14_centralites_noeuds" / "runs" / "a" / "correlations.png").is_file()
    assert not (figs / "14_centralites_noeuds" / "runs" / "b" / "correlations.png").exists()
    controles = json.loads((rb / "controles_lot3.json").read_text(encoding="utf-8"))["jouet3"]
    assert controles["moore_penrose_residu_relatif"] < 1e-12
    assert controles["reference_ecart_relatif_max"] < 1e-12
    # La feuille 50 : intermédiarité nulle en T, F et K.
    nulles = {l["centralite"]: l for l in lire(rb / "nulles.csv")}
    for m in "TFK":
        assert int(nulles[f"intermediarite_{m}"]["n_nulles"]) >= 1
    assert int(nulles["intermediarite_K"]["n_nulles_hors_feuilles"]) == 0


def test_script14_refus(s13, s14, tmp_path):
    data, lot1 = lot1_jouet(s13, tmp_path)
    with pytest.raises(ValueError):
        s14.analyser(["jouet3"], lot1, "x", data, tmp_path / "f", methode_courant="rapide")
    with pytest.raises(ValueError):
        s14.analyser(["jouet3", "jouet3"], lot1, "y", data, tmp_path / "f")


# --------------------------------------------------------------------------
# 5. Script 15
# --------------------------------------------------------------------------


def test_script15_reproduit_le_script14(s13, s14, s15, tmp_path):
    data, lot1 = lot1_jouet(s13, tmp_path)
    attendu = s14.robustesse("jouet3", lot1, 7, 0.1, 3)
    s15.executer(["jouet3"], lot1, "p", data, tirages=7, graine=3)
    run = data / "15_robustesse_centralites" / "runs" / "p"
    obtenu = [l for l in s15.lire_csv(run / "robustesse.csv") if l["ensemble"] == "tous"]
    for a, b in zip(attendu, obtenu):
        assert a["famille"] == b["famille"]
        for k in ("fraction_delta_positif", "fraction_delta_negatif", "delta_median", "delta_p2_5", "delta_p97_5"):
            assert float(b[k]) == pytest.approx(a[k], abs=1e-15), k


def test_script15_interruption_et_reprise(s13, s15, tmp_path):
    data, lot1 = lot1_jouet(s13, tmp_path, noms=("jouet3", "jouet4"))
    noms = ["jouet3", "jouet4"]
    s15.executer(noms, lot1, "complet", data, tirages=5, graine=1)
    meta = s15.executer(noms, lot1, "coupe", data, tirages=5, graine=1, limite_nouveaux=3)
    assert meta["statut"] == "interrompu" and meta["tirages_faits"] == {"jouet3": 3, "jouet4": 0}
    meta = s15.executer(noms, lot1, "coupe", data, tirages=5, graine=1, reprendre=True, limite_nouveaux=4)
    assert meta["tirages_faits"] == {"jouet3": 5, "jouet4": 2}
    meta = s15.executer(noms, lot1, "coupe", data, tirages=5, graine=1, reprendre=True)
    assert meta["statut"] == "termine"
    base = data / "15_robustesse_centralites" / "runs"
    for nom in noms:
        assert (base / "complet" / f"{nom}_tirages.csv").read_text() == (base / "coupe" / f"{nom}_tirages.csv").read_text()
    assert (base / "complet" / "robustesse.csv").read_text() == (base / "coupe" / "robustesse.csv").read_text()


def test_script15_ligne_tronquee_retiree(s13, s15, tmp_path):
    data, lot1 = lot1_jouet(s13, tmp_path)
    s15.executer(["jouet3"], lot1, "t", data, tirages=4, limite_nouveaux=2)
    chemin = data / "15_robustesse_centralites" / "runs" / "t" / "jouet3_tirages.csv"
    with chemin.open("a", encoding="utf-8") as f:
        f.write("2,1.23")                                 # écriture interrompue
    meta = s15.executer(["jouet3"], lot1, "t", data, tirages=4, reprendre=True)
    assert meta["statut"] == "termine" and meta["tirages_faits"] == {"jouet3": 4}


def test_script15_refus(s13, s15, tmp_path):
    data, lot1 = lot1_jouet(s13, tmp_path)
    s15.executer(["jouet3"], lot1, "r", data, tirages=3, limite_nouveaux=1)
    with pytest.raises(FileExistsError):
        s15.executer(["jouet3"], lot1, "r", data, tirages=3)
    with pytest.raises(ValueError, match="Paramètres"):
        s15.executer(["jouet3"], lot1, "r", data, tirages=3, amplitude=0.2, reprendre=True)
    with pytest.raises(FileNotFoundError):
        s15.executer(["jouet3"], lot1, "absent", data, tirages=3, reprendre=True)
    with pytest.raises(ValueError):
        s15.executer(["jouet3"], lot1, "z", data, tirages=0)
    # Un tirage modifié à la main ne correspond plus au générateur.
    chemin = data / "15_robustesse_centralites" / "runs" / "r" / "jouet3_tirages.csv"
    lignes = chemin.read_text(encoding="utf-8").splitlines()
    morceaux = lignes[1].split(",")
    morceaux[1] = "9.999999999999e+00"
    chemin.write_text("\n".join([lignes[0], ",".join(morceaux)]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="générateur"):
        s15.executer(["jouet3"], lot1, "r", data, tirages=3, reprendre=True)


def test_resumer_valeurs_a_la_main(s15):
    r = s15.resumer(np.array([0.1, -0.2, 0.0, 0.3, float("nan")]))
    assert r["tirages"] == 5 and r["n_non_definis"] == 1
    assert r["fraction_delta_positif"] == pytest.approx(0.5)
    assert r["fraction_delta_negatif"] == pytest.approx(0.25)
    assert r["fraction_delta_nul"] == pytest.approx(0.25)
    assert r["delta_median"] == pytest.approx(0.05)


# --------------------------------------------------------------------------
# 6. Disposition des schémas
# --------------------------------------------------------------------------


def test_disposition_reproductible():
    g = graphe_hasard(40, 12, 5)
    a = disposition_reseau(40, g.aretes, graine=3)
    b = disposition_reseau(40, g.aretes, graine=3)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (40, 2) and a.min() >= 0 and a.max() <= 1 + 1e-12
    assert not np.allclose(a, disposition_reseau(40, g.aretes, graine=4))


def test_disposition_d_un_chemin_est_rectiligne():
    aretes = np.array([[k, k + 1] for k in range(5)])
    p = disposition_reseau(6, aretes)
    ordre = np.argsort(p[:, 0])
    assert list(ordre) in ([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0])
    assert np.ptp(p[:, 1]) < 0.1                         # presque droit (SMACOF converge lentement)
    d = distances_topologiques(6, aretes)
    s_defaut = stress(p * 5, d)
    s_long = stress(disposition_reseau(6, aretes, iterations=5000, tolerance=1e-12) * 5, d)
    assert s_defaut < 1e-2 and s_long < s_defaut         # plus d'itérations : contrainte plus basse


def test_disposition_refuse_un_graphe_non_connexe():
    with pytest.raises(ValueError, match="connexe"):
        disposition_reseau(4, np.array([[0, 1], [2, 3]]))


# --------------------------------------------------------------------------
# 7. Script 16 : chaîne complète
# --------------------------------------------------------------------------


@pytest.fixture
def chaine(s13, s14, s15, tmp_path):
    """Deux variantes jouets (mêmes arêtes, x différents), runs 13, 14 (deux runs), 15."""
    data, lot1 = lot1_jouet(s13, tmp_path, noms=("jouet3",))
    ecrire_cas(tmp_path / "cas", "jouet3b", dcline=False, x_ab=0.25)
    s13_chemins = [tmp_path / "cas" / "jouet3.m", tmp_path / "cas" / "jouet3b.m"]
    # Refaire le lot 1 avec les deux variantes, sous un autre nom.
    s13.analyser(s13_chemins, "l1b", data, tmp_path / "fig")
    lot1 = data / "13_reseaux_matpower" / "runs" / "l1b"
    s14.analyser(["jouet3"], lot1, "n1", data, tmp_path / "fig", figures_lot2=False)
    s14.analyser(["jouet3b"], lot1, "n2", data, tmp_path / "fig", methode_courant="tri", figures_lot2=False)
    s15.executer(["jouet3"], lot1, "p1", data, tirages=4)
    return data, tmp_path / "fig"


def test_script16_ecrit_tableaux_et_figures(s16, chaine):
    data, figs = chaine
    meta = s16.analyser("s", "l1b", ["n1", "n2"], ["p1"], data, figs,
                        schema_local_spec="jouet3:10,20,30:10:30", variantes="jouet3:jouet3b")
    run = data / "16_synthese_centralites" / "runs" / "s"
    for nom in ("synthese_structure.csv", "synthese_correlations.csv", "synthese_ecarts.csv",
                "synthese_nulles.csv", "synthese_top_ecarts.csv", "synthese_robustesse.csv",
                "synthese_controles.csv", "synthese_durees.csv", "variantes.csv", "metadata.json",
                "positions/jouet3.csv", "schema_local_jouet3_10_30.csv"):
        assert (run / nom).is_file(), nom
    lire = lambda nom: list(csv.DictReader((run / nom).open(encoding="utf-8")))
    variantes = lire("variantes.csv")[0]
    assert variantes["memes_aretes_simples"] == "True" and variantes["n_x_differents"] == "1"
    robustesse = {(l["cas"], l["famille"], l["ensemble"]): l for l in lire("synthese_robustesse.csv")}
    assert robustesse[("jouet3", "proximite", "tous")]["statut"] == "complet"
    assert robustesse[("jouet3b", "proximite", "tous")]["statut"] == "non réalisé"
    structure = lire("synthese_structure.csv")
    assert [l["cas"] for l in structure] == ["jouet3", "jouet3b"]
    assert structure[0]["x_equivalente_moyenne"] != ""
    assert meta["runs_nominaux"] == {"jouet3": "n1", "jouet3b": "n2"}
    dossier_figs = figs / "16_synthese_centralites" / "runs" / "s"
    for nom in ("fig01_distribution_degres", "fig02_structure", "fig03_correlations_proximite",
                "fig04_correlations_intermediarite", "fig05_delta_rho", "fig06_g", "fig07_rangs_jouet3",
                "fig08_ecarts_proximite", "fig09_intermediarite_delta_rho", "fig10_robustesse",
                "fig11_intermediarites_nulles", "schema_local_jouet3_10_30"):
        assert (dossier_figs / f"{nom}.png").is_file(), nom
        assert (dossier_figs / f"{nom}.pdf").is_file(), nom
    for nom in ("topologie", "cycles", "proximite_TFK", "intermediarite_ecarts_FK"):
        assert (dossier_figs / "schemas" / f"jouet3_{nom}.png").is_file(), nom
    # Le schéma local : flux sur le triangle, 1 pu au total de 10 vers 30.
    local = lire("schema_local_jouet3_10_30.csv")
    flux = {(l["de"], l["vers"]): float(l["flux_pu"]) for l in local if l["vers"]}
    assert flux[("10", "30")] + flux[("10", "20")] == pytest.approx(1.0)


def test_script16_ne_s_ecrase_pas(s16, chaine):
    data, figs = chaine
    s16.analyser("s", "l1b", ["n1"], [], data, figs, schemas=False)
    with pytest.raises(FileExistsError):
        s16.analyser("s", "l1b", ["n1"], [], data, figs, schemas=False)


def test_script16_refuse_les_runs_incompatibles(s14, s15, s16, chaine):
    data, figs = chaine
    lot1 = data / "13_reseaux_matpower" / "runs" / "l1b"
    # Un même cas dans deux runs nominaux.
    s14.analyser(["jouet3"], lot1, "n3", data, figs, figures_lot2=False)
    with pytest.raises(ValueError, match="deux runs"):
        s16.analyser("x1", "l1b", ["n1", "n3"], [], data, figs, schemas=False)
    # Des perturbations avec une autre amplitude.
    s15.executer(["jouet3b"], lot1, "p2", data, tirages=2, amplitude=0.2)
    with pytest.raises(ValueError, match="amplitude"):
        s16.analyser("x2", "l1b", ["n1", "n2"], ["p1", "p2"], data, figs, schemas=False)
    # Un run nominal calculé sur un autre lot 1.
    with pytest.raises(ValueError, match="lot 1"):
        s16.analyser("x3", "l1", ["n1"], [], data, figs, schemas=False)
    # Une table du lot 1 modifiée après le calcul.
    table = lot1 / "jouet3b_branches.csv"
    table.write_text(table.read_text(encoding="utf-8").replace("0.25", "0.26"), encoding="utf-8")
    with pytest.raises(ValueError, match="a changé"):
        s16.analyser("x4", "l1b", ["n2"], [], data, figs, schemas=False)
    assert not (data / "16_synthese_centralites" / "runs" / "x4").exists()


def test_script16_sans_robustesse_et_cas_absent(s16, chaine):
    data, figs = chaine
    with pytest.raises(ValueError, match="absents"):
        s16.analyser("y", "l1b", ["n1"], [], data, figs, cas=["inconnu"], schemas=False)
    assert s16.main(["--run-id", "z", "--lot1", "inexistant", "--nominal", "n1"]) == 1


def test_regroupement_des_etiquettes(s16):
    x = np.array([0.0, 0.1, 5.0, 0.05])
    y = np.array([0.0, 0.0, 5.0, 0.1])
    groupes = s16.grouper_etiquettes(x, y, [(0, "a"), (1, "b"), (2, "c"), (3, "d")], rayon=0.2)
    assert [g[2] for g in groupes] == ["a, b, d", "c"]
