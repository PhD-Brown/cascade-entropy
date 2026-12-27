"""Script 17 : chronométrage séparé de T, F et K.

Tests indépendants des autres fichiers de tests : ils fabriquent leurs propres
petits cas MATPOWER, lancent les scripts 13 et 14 dans un dossier temporaire,
puis le script 17. Aucun temps n'est vérifié (il dépend de la machine) : on
vérifie le protocole, les sorties et le contrôle d'exactitude.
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

from cascade_entropy.centralites_noeuds import centralites_ponderees, centralites_topologiques, fusionner_branches

RACINE = Path(__file__).resolve().parents[1]


def charger(nom_fichier: str):
    nom = "chrono_" + nom_fichier.replace(".py", "")
    if nom not in sys.modules:
        spec = importlib.util.spec_from_file_location(nom, RACINE / "scripts" / nom_fichier)
        module = importlib.util.module_from_spec(spec)
        sys.modules[nom] = module
        spec.loader.exec_module(module)
    return sys.modules[nom]


@pytest.fixture(scope="module")
def s17():
    return charger("17_chronometrage_centralites.py")


def graphe_hasard(n: int, extra: int, graine: int):
    rng = np.random.default_rng(graine)
    aretes = {(int(rng.integers(0, i)), i) for i in range(1, n)}
    while len(aretes) < n - 1 + extra:
        u, v = sorted(rng.choice(n, 2, replace=False).tolist())
        aretes.add((u, v))
    aretes = sorted(aretes)
    return fusionner_branches(n, aretes, rng.uniform(0.01, 1.0, len(aretes)))


def test_blocs_identiques_aux_fonctions_du_module(s17):
    g = graphe_hasard(30, 9, 4)
    t = centralites_topologiques(g)
    fk = centralites_ponderees(g, "tri")
    for cle, v in (s17.bloc_T(g) | s17.bloc_F(g) | s17.bloc_K(g)).items():
        ref = t[cle] if cle.endswith("_T") else fk[cle]
        np.testing.assert_array_equal(v, ref, err_msg=cle)


def test_ordres_parcourent_les_six_permutations(s17):
    tous = set(itertools.permutations("TFK"))
    assert set(s17.ordres(6)) == tous and len(s17.ordres(6)) == 6
    o = s17.ordres(12)
    assert all(o.count(p) == 2 for p in tous)
    for mauvais in (0, 5, 7):
        with pytest.raises(ValueError):
            s17.ordres(mauvais)


def test_resume_valeurs_a_la_main(s17):
    r = s17.resume([1.0, 2.0, 3.0, 4.0])
    assert r["n_mesures"] == 4 and r["mediane_s"] == 2.5
    assert r["q1_s"] == pytest.approx(1.75) and r["q3_s"] == pytest.approx(3.25)
    assert (r["min_s"], r["max_s"]) == (1.0, 4.0)


def table_reference(numeros, vecteurs, s17):
    from cascade_entropy.centralites_noeuds import rangs
    lignes = []
    for i, k in enumerate(numeros):
        l = {"noeud": str(k)}
        for m in s17.MESURES:
            l[m] = repr(float(vecteurs[m][i]))
            l[f"rang_{m}"] = repr(float(rangs(vecteurs[m])[i]))
        lignes.append(l)
    return lignes


def test_controle_valide_divergent_sans_reference(s17):
    g = graphe_hasard(20, 6, 1)
    v = s17.bloc_T(g) | s17.bloc_F(g) | s17.bloc_K(g)
    numeros = np.arange(100, 120)
    table = table_reference(numeros, v, s17)
    # Ordre des lignes mélangé : l'alignement se fait par numéro.
    melange = table[::-1]
    assert {l["statut"] for l in s17.comparer_au_nominal("x", numeros, v, melange)} == {"validé"}
    faux = [dict(l) for l in table]
    faux[3]["proximite_F"] = repr(float(faux[3]["proximite_F"]) * 1.01)
    statuts = {l["mesure"]: l["statut"] for l in s17.comparer_au_nominal("x", numeros, v, faux)}
    assert statuts["proximite_F"] == "divergent" and statuts["proximite_K"] == "validé"
    assert {l["statut"] for l in s17.comparer_au_nominal("x", numeros, v, None)} == {"sans référence"}
    assert {l["statut"] for l in s17.comparer_au_nominal("x", numeros + 1, v, table)} == {"divergent (nœuds différents)"}


def texte_cas(nom: str) -> str:
    """Petit réseau maillé : 6 nœuds, deux boucles, une antenne, une paire parallèle, un transformateur."""
    branches = [(1, 2, 0.1, 0), (2, 3, 0.2, 0), (3, 1, 0.15, 0), (3, 4, 0.3, 0), (3, 4, 0.6, 0),
                (4, 5, 0.25, 0.95), (5, 3, 0.1, 0), (5, 6, 0.4, 0)]
    bus = "\n".join(f"\t{b}\t{3 if b == 1 else 1}\t0\t0\t0\t0\t1\t1\t0\t230\t1\t1.1\t0.9;" for b in range(1, 7))
    br = "\n".join(f"\t{a}\t{b}\t0.01\t{x}\t0\t0\t0\t0\t{tau}\t0\t1\t-360\t360;" for a, b, x, tau in branches)
    return (f"function mpc = {nom}\nmpc.version = '2';\nmpc.baseMVA = 100;\n"
            f"mpc.bus = [\n{bus}\n];\nmpc.branch = [\n{br}\n];\n")


@pytest.fixture
def donnees(tmp_path):
    s13 = charger("13_reseaux_matpower.py")
    s14 = charger("14_centralites_noeuds.py")
    (tmp_path / "cas").mkdir()
    chemins = []
    for nom in ("petit_a", "petit_b"):
        chemin = tmp_path / "cas" / f"{nom}.m"
        chemin.write_text(texte_cas(nom), encoding="utf-8")
        chemins.append(chemin)
    data = tmp_path / "data"
    s13.analyser(chemins, "l1", data, tmp_path / "fig")
    lot1 = data / "13_reseaux_matpower" / "runs" / "l1"
    s14.analyser(["petit_a"], lot1, "nominal", data, tmp_path / "fig", figures_lot2=False)  # méthode « paires »
    return data, lot1


def test_executer_ecrit_les_sorties(s17, donnees):
    data, lot1 = donnees
    runs = [data / "14_centralites_noeuds" / "runs" / "nominal"]
    meta = s17.executer(["petit_a", "petit_b"], lot1, runs, "c", data, repetitions=6)
    sortie = data / "17_chronometrage_centralites" / "runs" / "c"
    lire = lambda nom: list(csv.DictReader((sortie / nom).open(encoding="utf-8")))
    bruts = lire("temps_bruts.csv")
    assert len(bruts) == 2 * (3 + 18)                       # 2 cas, 3 échauffements + 6 x 3 mesures
    mesures = [b for b in bruts if b["echauffement"] == "0" and b["cas"] == "petit_a"]
    assert sorted({b["ordre"] for b in mesures}) == sorted("".join(p) for p in itertools.permutations("TFK"))
    assert all(float(b["secondes"]) >= 0 for b in bruts)
    assert len(lire("resume_temps.csv")) == 6 and len(lire("rapports.csv")) == 2
    statuts = {(v["cas"], v["mesure"]): v["statut"] for v in lire("verification.csv")}
    # petit_a : nominal calculé par « paires », vérifié identique avec « tri » ; petit_b : sans référence.
    assert all(statuts[("petit_a", m)] == "validé" for m in s17.MESURES)
    assert all(statuts[("petit_b", m)] == "sans référence" for m in s17.MESURES)
    m = json.loads((sortie / "metadata.json").read_text(encoding="utf-8"))
    assert m["protocole"]["repetitions"] == 6 and "K" in m["algorithmes"]
    assert m["machine"]["nombre_coeurs_logiques"] >= 1 and "numpy" in m["machine"]
    assert meta["statuts_controle"] == {"sans référence": 6, "validé": 6}


def test_executer_refus(s17, donnees):
    data, lot1 = donnees
    s17.executer(["petit_a"], lot1, [], "r", data)
    with pytest.raises(FileExistsError):
        s17.executer(["petit_a"], lot1, [], "r", data)
    with pytest.raises(FileNotFoundError):
        s17.executer(["absent"], lot1, [], "r2", data)
    with pytest.raises(ValueError):
        s17.executer(["petit_a", "petit_a"], lot1, [], "r3", data)
    with pytest.raises(ValueError):
        s17.executer(["petit_a"], lot1, [], "r4", data, repetitions=4)


def test_liste_des_douze_cas_identique_au_script_13(s17):
    assert s17.CAS_LOT3 == charger("13_reseaux_matpower.py").CAS_LOT3
    assert set(s17.CAS_COURTS) <= set(s17.CAS_LOT3)
