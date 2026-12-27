"""
Chronométrage séparé des trois modèles de centralité T, F et K (lot 3).

Question : combien de temps faut-il à chaque modèle pour fournir ENSEMBLE la
proximité et l'intermédiarité normalisées de tous les nœuds d'un réseau ?
Le script 14 ne mesure que T d'une part et « F et K » ensemble d'autre part ;
ce script sépare F et K, sans rien changer aux scripts existants.

Trois blocs indépendants, chronométrés avec ``time.perf_counter`` :

- T : ``centralites_topologiques`` (parcours en largeur et Brandes) ;
- F : ``_geodesiques(g, pondere=True)`` (Dijkstra et Brandes), proximité et
  intermédiarité normalisées comme dans ``centralites_ponderees`` ;
- K : laplacien et pseudo-inverse L+ construits à CHAQUE mesure (aucune
  réutilisation de L+ entre répétitions), résistance effective, proximité,
  intermédiarité de courant avec ``methode="tri"`` pour tous les cas.

Hors chronomètre : lecture des tables, construction du graphe (commune aux
trois blocs, faite une seule fois par cas), contrôles, rangs, écriture.

Protocole : pour chaque cas, un échauffement par modèle (non compté), puis
6 répétitions par défaut dont l'ordre parcourt les six permutations de
(T, F, K), pour qu'aucun modèle ne profite toujours de la même position
(mémoire cache, fréquence du processeur). ``--repetitions`` doit être un
multiple de 6.

Ce que le temps mesure : une IMPLÉMENTATION (Python pur pour T et F, algèbre
linéaire NumPy/LAPACK pour K) sur une machine, pas la complexité des
algorithmes. Le temps conjoint d'un modèle ne dit rien de la proximité seule.

Contrôle d'exactitude (hors chronomètre) : les six vecteurs calculés pendant
l'échauffement sont comparés, nœud par nœud (alignés par numéro MATPOWER),
aux CSV nominaux du script 14, valeurs et rangs (conventions d'ex æquo du
lot 3). Un cas divergent ou sans référence n'est pas validé. Comme les runs
nominaux du lot 3 utilisaient la méthode « paires » pour K (sauf ACTIVSg2000),
ce contrôle vérifie aussi le passage à « tri ».

Sorties (nouveau dossier, jamais d'écrasement) :

    data/17_chronometrage_centralites/runs/<run-id>/
        temps_bruts.csv       chaque mesure : cas, répétition, ordre, modèle, secondes
        resume_temps.csv      médiane, quartiles, min, max par cas et modèle
        rapports.csv          médiane(K)/médiane(F), médiane(F)/médiane(T), médiane(K)/médiane(T)
        verification.csv      écarts de valeurs et de rangs face au nominal, statut
        metadata.json         machine, versions, parallélisme, paramètres, algorithmes

Usage (PowerShell), depuis la racine du dépôt :

    python scripts\\17_chronometrage_centralites.py --run-id chrono-court
    python scripts\\17_chronometrage_centralites.py --run-id chrono-12 --tous
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from cascade_entropy.centralites_noeuds import (
    GrapheElectrique,
    _geodesiques,
    _proximite,
    centralites_topologiques,
    fusionner_branches,
    intermediarite_courant,
    pseudo_inverse_laplacien,
    rangs,
    resistance_effective,
    valeurs_nettoyees,
)
from cascade_entropy.chemins import DOSSIER_DATA

SCRIPT_VERSION = "1.0.0"
MODELES = ("T", "F", "K")
MESURES = ("proximite_T", "intermediarite_T", "proximite_F", "intermediarite_F",
           "proximite_K", "intermediarite_K")
CAS_COURTS = ("case39", "case118", "case_ACTIVSg200", "case_ACTIVSg500")
# Les 12 cas du lot 3 (même liste que CAS_LOT3 du script 13).
CAS_LOT3 = ("case14", "case24_ieee_rts", "case30", "case_ieee30", "case39", "case57", "case59",
            "case_RTS_GMLC", "case118", "case_ACTIVSg200", "case_ACTIVSg500", "case_ACTIVSg2000")
NOMINAUX_DEFAUT = ("lot3-nominal", "lot3-activsg2000")
TOLERANCE_RELATIVE = 1e-9
VARIABLES_PARALLELISME = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
ALGORITHMES = {
    "T": "centralites_topologiques : parcours en largeur + Brandes (Python pur)",
    "F": "_geodesiques(pondere=True) : Dijkstra (tas binaire) + Brandes (Python pur)",
    "K": "pseudo-inverse dense (L + J/n)^-1 - J/n (NumPy/LAPACK), résistance effective, "
         "intermédiarité de courant methode='tri' (Brandes et Fleischer 2005)",
}


# --------------------------------------------------------------------------
# Les trois blocs chronométrés
# --------------------------------------------------------------------------


def bloc_T(g: GrapheElectrique) -> dict[str, np.ndarray]:
    """Proximité et intermédiarité topologiques normalisées."""
    return centralites_topologiques(g)


def bloc_F(g: GrapheElectrique) -> dict[str, np.ndarray]:
    """Proximité et intermédiarité géodésiques pondérées, normalisées comme centralites_ponderees."""
    n = g.n_noeuds
    d_f, b_f = _geodesiques(g, pondere=True)
    return {"proximite_F": _proximite(d_f), "intermediarite_F": b_f / ((n - 1) * (n - 2) / 2.0)}


def bloc_K(g: GrapheElectrique) -> dict[str, np.ndarray]:
    """
    Proximité et intermédiarité électriques normalisées. Le laplacien et L+
    sont reconstruits à chaque appel : rien n'est gardé d'une mesure à l'autre.
    """
    n = g.n_noeuds
    plus = pseudo_inverse_laplacien(g)
    r = resistance_effective(g, plus)
    b_k = intermediarite_courant(g, plus, methode="tri")
    return {"proximite_K": _proximite(r), "intermediarite_K": b_k / ((n - 1) * (n - 2) / 2.0)}


BLOCS = {"T": bloc_T, "F": bloc_F, "K": bloc_K}


def ordres(repetitions: int) -> list[tuple[str, ...]]:
    """Ordre des modèles à chaque répétition : les six permutations, parcourues en boucle."""
    if repetitions < 6 or repetitions % 6:
        raise ValueError("--repetitions doit être un multiple de 6 (au moins 6).")
    permutations = list(itertools.permutations(MODELES))
    return [permutations[k % 6] for k in range(repetitions)]


def chronometrer(bloc, g: GrapheElectrique) -> tuple[float, dict]:
    """Un appel chronométré ; le ramasse-miettes passe avant, hors chronomètre."""
    gc.collect()
    debut = time.perf_counter()
    resultat = bloc(g)
    return time.perf_counter() - debut, resultat


# --------------------------------------------------------------------------
# Données, statistiques et contrôle
# --------------------------------------------------------------------------


def lire_csv(chemin: Path) -> list[dict]:
    """Lit un CSV en liste de dictionnaires."""
    with chemin.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ecrire_csv(chemin: Path, lignes: list[dict]) -> None:
    """Écrit une liste de dictionnaires en CSV."""
    with chemin.open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


def graphe_depuis_tables(noeuds: list[dict], branches: list[dict]) -> tuple[GrapheElectrique, np.ndarray]:
    """
    Graphe électrique et numéros MATPOWER des nœuds, mêmes conventions que le
    script 14 : branches en service, longueur x * tau (tau = 1 si le rapport
    vaut 0), parallèles fusionnées, déphasage refusé.
    """
    n = len(noeuds)
    if [int(r["indice"]) for r in noeuds] != list(range(n)):
        raise ValueError("La table des nœuds doit lister les indices 0..n-1 dans l'ordre.")
    actives = [r for r in branches if int(r["en_service"]) == 1]
    if any(float(r["dephasage_deg"]) != 0 for r in actives):
        raise ValueError("Déphasage non nul : hors des conventions de ce lot.")
    g = fusionner_branches(n, [[int(r["indice_a"]), int(r["indice_b"])] for r in actives],
                           [float(r["x_pu"]) * (float(r["rapport"]) or 1.0) for r in actives])
    return g, np.array([int(r["noeud"]) for r in noeuds])


def resume(valeurs) -> dict:
    """Nombre de mesures, médiane, quartiles (interpolation linéaire), min et max."""
    v = np.asarray(valeurs, dtype=float)
    return {"n_mesures": int(v.size), "mediane_s": float(np.median(v)), "q1_s": float(np.percentile(v, 25)),
            "q3_s": float(np.percentile(v, 75)), "min_s": float(v.min()), "max_s": float(v.max())}


def comparer_au_nominal(nom: str, numeros: np.ndarray, vecteurs: dict, table: list[dict] | None) -> list[dict]:
    """
    Compare les six vecteurs à la table nominale du script 14, nœuds alignés
    par numéro MATPOWER. Écart relatif calculé sur les valeurs que le
    nettoyage des rangs ne met pas à zéro ; rangs recalculés avec la même
    convention (rangs moyens des ex æquo après nettoyage). Statut « validé »
    seulement si les rangs sont identiques et l'écart relatif <= 1e-9.
    """
    if table is None:
        return [{"cas": nom, "mesure": m, "ecart_abs_max": float("nan"), "ecart_rel_max": float("nan"),
                 "n_rangs_differents": -1, "statut": "sans référence"} for m in MESURES]
    par_numero = {int(l["noeud"]): l for l in table}
    if sorted(par_numero) != sorted(numeros.tolist()):
        return [{"cas": nom, "mesure": m, "ecart_abs_max": float("nan"), "ecart_rel_max": float("nan"),
                 "n_rangs_differents": -1, "statut": "divergent (nœuds différents)"} for m in MESURES]
    lignes = []
    for m in MESURES:
        ref = np.array([float(par_numero[int(k)][m]) for k in numeros])
        ref_rang = np.array([float(par_numero[int(k)][f"rang_{m}"]) for k in numeros])
        v = vecteurs[m]
        ecart = np.abs(v - ref)
        significatif = valeurs_nettoyees(ref) != 0
        rel = float(np.max(ecart[significatif] / np.abs(ref[significatif]))) if significatif.any() else 0.0
        n_diff = int(np.sum(rangs(v) != ref_rang))
        valide = n_diff == 0 and rel <= TOLERANCE_RELATIVE
        lignes.append({"cas": nom, "mesure": m, "ecart_abs_max": float(ecart.max()), "ecart_rel_max": rel,
                       "n_rangs_differents": n_diff, "statut": "validé" if valide else "divergent"})
    return lignes


def informations_machine() -> dict:
    """Machine, versions et paramètres de parallélisme disponibles sans nouvelle dépendance."""
    info = {"plateforme": platform.platform(), "processeur": platform.processor(), "machine": platform.machine(),
            "nombre_coeurs_logiques": os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "variables_parallelisme": {v: os.environ.get(v) for v in VARIABLES_PARALLELISME}}
    try:                                              # NumPy >= 1.25
        config = np.show_config(mode="dicts")
        info["numpy_blas_lapack"] = config.get("Build Dependencies", {})
    except Exception as erreur:  # noqa: BLE001 - simple information, jamais bloquant
        info["numpy_blas_lapack"] = f"indisponible ({type(erreur).__name__})"
    try:
        import threadpoolctl  # facultatif : pas une dépendance du projet
        info["threadpoolctl"] = threadpoolctl.threadpool_info()
    except ImportError:
        info["threadpoolctl"] = "non installé"
    return info


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------


def executer(noms: list[str], dossier_lot1: Path, runs_nominaux: list[Path], run_id: str, dossier_data: Path,
             repetitions: int = 6, bavard: bool = False) -> dict:
    """Chronomètre tous les cas, contrôle, puis écrit les sorties. Rend metadata."""
    sequence = ordres(repetitions)
    if not noms or len(set(noms)) != len(noms):
        raise ValueError("Liste de cas vide ou avec doublons.")
    sortie = dossier_data / "17_chronometrage_centralites" / "runs" / run_id
    if sortie.exists():
        raise FileExistsError(f"Le run '{run_id}' existe déjà ; choisir un autre --run-id.")
    manquants = [n for n in noms for s in ("noeuds", "branches") if not (dossier_lot1 / f"{n}_{s}.csv").is_file()]
    if manquants:
        raise FileNotFoundError(f"Tables du lot 1 introuvables pour : {sorted(set(manquants))}")

    bruts, resumes, rapports, verifications, entrees = [], [], [], [], {}
    for nom in noms:
        chemins = [dossier_lot1 / f"{nom}_{s}.csv" for s in ("noeuds", "branches")]
        entrees.update({c.name: hashlib.sha256(c.read_bytes()).hexdigest() for c in chemins})
        g, numeros = graphe_depuis_tables(lire_csv(chemins[0]), lire_csv(chemins[1]))
        if bavard:
            print(f"{nom} : {g.n_noeuds} nœuds, {len(g.aretes)} arêtes", flush=True)
        vecteurs = {}
        for modele in MODELES:                                     # échauffement
            secondes, res = chronometrer(BLOCS[modele], g)
            vecteurs.update(res)
            bruts.append({"cas": nom, "n_noeuds": g.n_noeuds, "n_aretes": len(g.aretes), "repetition": 0,
                          "echauffement": 1, "ordre": "TFK", "position": MODELES.index(modele) + 1,
                          "modele": modele, "secondes": secondes})
        temps = {m: [] for m in MODELES}
        for k, ordre in enumerate(sequence, start=1):
            for position, modele in enumerate(ordre, start=1):
                secondes, _ = chronometrer(BLOCS[modele], g)
                temps[modele].append(secondes)
                bruts.append({"cas": nom, "n_noeuds": g.n_noeuds, "n_aretes": len(g.aretes), "repetition": k,
                              "echauffement": 0, "ordre": "".join(ordre), "position": position,
                              "modele": modele, "secondes": secondes})
        medianes = {}
        for modele in MODELES:
            r = resume(temps[modele])
            medianes[modele] = r["mediane_s"]
            resumes.append({"cas": nom, "n_noeuds": g.n_noeuds, "modele": modele, **r})
        rapports.append({"cas": nom, "n_noeuds": g.n_noeuds,
                         "mediane_K_sur_F": medianes["K"] / medianes["F"],
                         "mediane_F_sur_T": medianes["F"] / medianes["T"],
                         "mediane_K_sur_T": medianes["K"] / medianes["T"]})
        if bavard:
            print("   médianes : " + ", ".join(f"{m} {medianes[m]:.4f} s" for m in MODELES)
                  + f"  |  K/F = {medianes['K'] / medianes['F']:.3g}", flush=True)
        table = None
        for run in runs_nominaux:
            if (run / f"{nom}_centralites.csv").is_file():
                table = lire_csv(run / f"{nom}_centralites.csv")
                break
        verifications += comparer_au_nominal(nom, numeros, vecteurs, table)

    sortie.mkdir(parents=True)
    ecrire_csv(sortie / "temps_bruts.csv", bruts)
    ecrire_csv(sortie / "resume_temps.csv", resumes)
    ecrire_csv(sortie / "rapports.csv", rapports)
    ecrire_csv(sortie / "verification.csv", verifications)
    metadata = {
        "script": "17_chronometrage_centralites.py", "version_script": SCRIPT_VERSION, "run_id": run_id,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cas": list(noms), "lot1": str(dossier_lot1), "entrees_sha256": entrees,
        "runs_nominaux": [str(r) for r in runs_nominaux],
        "protocole": {"horloge": "time.perf_counter", "echauffement_par_modele": 1, "repetitions": repetitions,
                      "ordres": ["".join(o) for o in sequence],
                      "ramasse_miettes": "gc.collect() avant chaque mesure, hors chronomètre",
                      "hors_chronometre": "lecture, construction du graphe (une fois par cas), contrôles, "
                                          "rangs, écriture",
                      "reutilisation_Lplus": "aucune : L et L+ reconstruits à chaque mesure de K"},
        "algorithmes": ALGORITHMES,
        "tolerance_relative_controle": TOLERANCE_RELATIVE,
        "statuts_controle": {s: sum(1 for v in verifications if v["statut"] == s)
                             for s in sorted({v["statut"] for v in verifications})},
        "machine": informations_machine(),
        "avertissement": "Temps d'une implémentation sur une machine, pas une complexité algorithmique ; "
                         "le temps conjoint d'un modèle ne dit rien de la proximité seule.",
    }
    (sortie / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--run-id", required=True, help="nom du run (dossier de sortie)")
    parser.add_argument("--lot1", default="lot3", help="run-id du lot 1 (défaut : lot3)")
    parser.add_argument("--nominal", nargs="+", default=list(NOMINAUX_DEFAUT),
                        help="run(s) du script 14 servant de référence (défaut : %(default)s)")
    groupe = parser.add_mutually_exclusive_group()
    groupe.add_argument("--cas", nargs="+", help="cas à chronométrer (défaut : 39, 118, ACTIVSg200, ACTIVSg500)")
    groupe.add_argument("--tous", action="store_true", help="les 12 cas du lot 3, ACTIVSg2000 compris")
    parser.add_argument("--repetitions", type=int, default=6, help="multiple de 6 (défaut 6)")
    args = parser.parse_args(argv)
    noms = list(CAS_LOT3 if args.tous else (args.cas or CAS_COURTS))
    dossier_lot1 = DOSSIER_DATA / "13_reseaux_matpower" / "runs" / args.lot1
    runs = [DOSSIER_DATA / "14_centralites_noeuds" / "runs" / r for r in args.nominal]
    try:
        meta = executer(noms, dossier_lot1, runs, args.run_id, DOSSIER_DATA, args.repetitions, bavard=True)
    except (FileExistsError, FileNotFoundError, ValueError) as erreur:
        print(erreur, file=sys.stderr)
        return 1
    sortie = DOSSIER_DATA / "17_chronometrage_centralites" / "runs" / args.run_id
    print(f"\n{'cas':<18}{'n':>6}{'T (s)':>10}{'F (s)':>10}{'K (s)':>10}{'K/F':>8}")
    med = {(l["cas"], l["modele"]): float(l["mediane_s"]) for l in lire_csv(sortie / "resume_temps.csv")}
    for r in lire_csv(sortie / "rapports.csv"):
        print(f"{r['cas']:<18}{r['n_noeuds']:>6}" + "".join(f"{med[(r['cas'], m)]:>10.4f}" for m in MODELES)
              + f"{float(r['mediane_K_sur_F']):>8.3g}")
    print(f"\nContrôle face au nominal : {meta['statuts_controle']}")
    print(f"Sorties : {sortie}")
    return 0 if set(meta["statuts_controle"]) == {"validé"} else 2


if __name__ == "__main__":
    sys.exit(main())
