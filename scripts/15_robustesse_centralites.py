"""
Lot 3 de l'option B : solidité de Delta rho sous perturbation des réactances,
avec sauvegarde à chaque tirage et reprise d'une campagne interrompue.

Même expérience que l'option ``--perturbations`` du script 14 (lot 2), dont
elle reproduit EXACTEMENT les tirages : pour chaque cas, un générateur
``numpy.random.default_rng(graine)`` tire, tirage après tirage, un facteur
uniforme dans [1 - a, 1 + a] par branche en service ; chaque réactance
élémentaire x * tau est multipliée par son facteur AVANT la fusion des
branches parallèles ; on recalcule les quatre centralités qui dépendent des
réactances (F et K) et l'on compare les classements aux centralités T, qui ne
changent pas (calculées une seule fois). Les conventions sont celles du lot 2.

Ce script ne calcule pas le cas nominal (non perturbé) : c'est le rôle du
script 14. Le script 16 réunit les deux.

Différences avec le script 14, toutes au service des longues campagnes :

- chaque tirage est écrit sur disque dès qu'il est fini (``<cas>_tirages.csv``),
  avec une somme de contrôle de ses facteurs ;
- ``--resume`` reprend un run interrompu (Ctrl+C, panne) là où il s'est
  arrêté : les tirages déjà faits sont relus, leurs facteurs sont retirés du
  même générateur et vérifiés, puis la campagne continue. Les paramètres
  (cas, tirages, amplitude, graine, méthode, tables du lot 1) doivent être
  identiques, sinon le script refuse ;
- les résultats individuels des tirages sont conservés, pour les deux
  ensembles de nœuds (tous, et sans les nœuds de degré 1 dans le classement) ;
- ``--methode-courant tri`` accélère l'intermédiarité K (même résultat).

Sorties (un run n'en écrase jamais un autre ; ``--resume`` complète le sien) :

    data/15_robustesse_centralites/runs/<run-id>/
        <cas>_tirages.csv    un tirage par ligne : rho(T,K), rho(F,K), Delta rho, g
        robustesse.csv       par cas, famille et ensemble : fractions de Delta rho
                             positifs, négatifs, nuls, moyenne, médiane,
                             écart-type, percentiles 2,5 % et 97,5 %
        metadata.json        paramètres, graine, empreintes du lot 1, état, durées

Usage (PowerShell), depuis la racine du dépôt :

    python scripts\\15_robustesse_centralites.py --run-id pert-petits --lot1 lot3 --cas case14 case39
    python scripts\\15_robustesse_centralites.py --run-id pert-petits --lot1 lot3 --cas case14 case39 --resume

Le nombre de tirages n'est jamais réduit automatiquement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from cascade_entropy.centralites_noeuds import (
    METHODES_COURANT,
    GrapheElectrique,
    centralites_ponderees,
    centralites_topologiques,
    comparaison,
    fusionner_branches,
)
from cascade_entropy.chemins import DOSSIER_DATA

SCRIPT_VERSION = "1.0.0"
FAMILLES = ("proximite", "intermediarite")
ENSEMBLES = ("tous", "sans_degre_1")
GRANDEURS = ("rho_TK", "rho_FK", "delta_rho", "g")


def sha256(chemin: Path) -> str:
    """Empreinte SHA-256 d'un fichier."""
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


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


def colonnes_tirage() -> list[str]:
    """Colonnes de ``<cas>_tirages.csv``, dans l'ordre."""
    return ["tirage", "controle_facteurs"] + [f"{q}_{fam}_{ens}" for fam in FAMILLES
                                              for ens in ENSEMBLES for q in GRANDEURS]


def preparer_cas(noeuds: list[dict], branches: list[dict]) -> dict:
    """
    Données fixes d'un cas : extrémités et réactances élémentaires des branches
    en service (x * tau, tau = 1 si le rapport vaut 0), mêmes conventions et
    même ordre que ``graphe_depuis_tables`` du script 14.
    """
    n = len(noeuds)
    if [int(r["indice"]) for r in noeuds] != list(range(n)):
        raise ValueError("La table des nœuds doit lister les indices 0..n-1 dans l'ordre.")
    actives = [r for r in branches if int(r["en_service"]) == 1]
    if any(float(r["dephasage_deg"]) != 0 for r in actives):
        raise ValueError("Déphasage non nul : hors des conventions de ce lot.")
    extremites = np.array([[int(r["indice_a"]), int(r["indice_b"])] for r in actives], dtype=int)
    x = np.array([float(r["x_pu"]) * (float(r["rapport"]) or 1.0) for r in actives])
    return {"n": n, "extremites": extremites, "x": x}


def graphe_perturbe(donnees: dict, facteurs: np.ndarray) -> GrapheElectrique:
    """Graphe électrique après multiplication des réactances élémentaires par ``facteurs``."""
    if facteurs.shape != donnees["x"].shape:
        raise ValueError("Un facteur par branche en service est requis.")
    return fusionner_branches(donnees["n"], donnees["extremites"], donnees["x"] * facteurs)


def controle_facteurs(facteurs: np.ndarray) -> str:
    """Somme de contrôle lisible d'un tirage (somme des facteurs, 12 chiffres)."""
    return f"{float(np.sum(facteurs)):.12e}"


def comparer_tirage(t: dict, fk: dict, degre: np.ndarray) -> dict:
    """Corrélations et Delta rho d'un tirage, pour chaque famille et chaque ensemble."""
    ligne = {}
    masques = {"tous": np.ones(len(degre), dtype=bool), "sans_degre_1": degre > 1}
    for fam in FAMILLES:
        for ens in ENSEMBLES:
            m = masques[ens]
            comp = comparaison(t[f"{fam}_T"][m], fk[f"{fam}_F"][m], fk[f"{fam}_K"][m])
            for q in GRANDEURS:
                ligne[f"{q}_{fam}_{ens}"] = comp[q]
    return ligne


def resumer(valeurs: np.ndarray) -> dict:
    """
    Résumé d'une série de Delta rho : fractions positives, négatives, nulles
    (sur les tirages où Delta rho est défini), moyenne, médiane, écart-type
    (ddof = 0), percentiles 2,5 % et 97,5 % ; n_non_definis compte les NaN.
    """
    v = np.asarray(valeurs, dtype=float)
    ok = v[np.isfinite(v)]
    base = {"tirages": int(v.size), "n_non_definis": int(v.size - ok.size)}
    if ok.size == 0:
        return base | {k: float("nan") for k in ("fraction_delta_positif", "fraction_delta_negatif",
                                                 "fraction_delta_nul", "delta_moyenne", "delta_median",
                                                 "delta_ecart_type", "delta_p2_5", "delta_p97_5")}
    return base | {"fraction_delta_positif": float(np.mean(ok > 0)),
                   "fraction_delta_negatif": float(np.mean(ok < 0)),
                   "fraction_delta_nul": float(np.mean(ok == 0)),
                   "delta_moyenne": float(np.mean(ok)), "delta_median": float(np.median(ok)),
                   "delta_ecart_type": float(np.std(ok)),
                   "delta_p2_5": float(np.percentile(ok, 2.5)), "delta_p97_5": float(np.percentile(ok, 97.5))}


def lire_tirages(chemin: Path) -> list[dict]:
    """
    Relit les tirages déjà écrits. Une dernière ligne incomplète (arrêt en
    pleine écriture) est retirée du fichier, puis la lecture recommence.
    """
    if not chemin.is_file():
        return []
    brut = chemin.read_text(encoding="utf-8")
    if brut and not brut.endswith("\n"):
        brut = brut[: brut.rfind("\n") + 1]
        chemin.write_text(brut, encoding="utf-8")
    with chemin.open(encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    attendu = colonnes_tirage()
    for k, l in enumerate(lignes):
        if list(l) != attendu or int(l["tirage"]) != k:
            raise ValueError(f"{chemin.name} : ligne {k} inattendue ; fichier modifié à la main ?")
    return lignes


def parametres_run(noms, dossier_lot1: Path, tirages: int, amplitude: float, graine: int,
                   methode_courant: str) -> dict:
    """Paramètres qui doivent être identiques pour reprendre un run."""
    entrees = {f"{nom}_{s}.csv": sha256(dossier_lot1 / f"{nom}_{s}.csv")
               for nom in noms for s in ("noeuds", "branches")}
    return {"cas": list(noms), "tirages": tirages, "amplitude": amplitude, "graine": graine,
            "methode_courant": methode_courant, "lot1": str(dossier_lot1), "entrees_sha256": entrees}


def executer(noms: list[str], dossier_lot1: Path, run_id: str, dossier_data: Path, tirages: int = 200,
             amplitude: float = 0.1, graine: int = 0, methode_courant: str = "paires",
             reprendre: bool = False, limite_nouveaux: int | None = None, bavard: bool = False) -> dict:
    """
    Lance (ou reprend) la campagne. Rend le contenu final de metadata.json.

    ``limite_nouveaux`` arrête la campagne après ce nombre de NOUVEAUX tirages
    (tous cas confondus) : il sert aux tests de reprise, comme une interruption.
    """
    if tirages < 1 or not 0 < amplitude < 1:
        raise ValueError("Il faut au moins un tirage et une amplitude dans ]0, 1[.")
    if methode_courant not in METHODES_COURANT:
        raise ValueError(f"methode_courant doit valoir l'une de {METHODES_COURANT}.")
    if not noms or len(set(noms)) != len(noms):
        raise ValueError("Liste de cas vide ou avec doublons.")
    sortie = dossier_data / "15_robustesse_centralites" / "runs" / run_id
    params = parametres_run(noms, dossier_lot1, tirages, amplitude, graine, methode_courant)
    chemin_meta = sortie / "metadata.json"
    if sortie.exists():
        if not reprendre:
            raise FileExistsError(f"Le run '{run_id}' existe déjà : --resume pour le reprendre, "
                                  "ou un autre --run-id.")
        if not chemin_meta.is_file():
            raise FileNotFoundError(f"{chemin_meta} manquant : ce run ne peut pas être repris.")
        meta = json.loads(chemin_meta.read_text(encoding="utf-8"))
        if meta["parametres"] != params:
            differents = sorted(k for k in params if meta["parametres"].get(k) != params[k])
            raise ValueError(f"Paramètres différents du run à reprendre : {differents}.")
    elif reprendre:
        raise FileNotFoundError(f"Le run '{run_id}' n'existe pas : rien à reprendre.")
    else:
        sortie.mkdir(parents=True)
        meta = {"script": "15_robustesse_centralites.py", "version_script": SCRIPT_VERSION,
                "run_id": run_id, "date_debut_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "parametres": params, "statut": "en_cours", "durees_secondes": {},
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scipy": scipy.__version__},
                "conventions": "identiques au lot 2 (script 14) ; T calculé une fois, F et K à chaque tirage"}
        chemin_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    nouveaux = 0
    interrompu = False
    try:
        for nom in noms:
            donnees = preparer_cas(lire_csv(dossier_lot1 / f"{nom}_noeuds.csv"),
                                   lire_csv(dossier_lot1 / f"{nom}_branches.csv"))
            chemin = sortie / f"{nom}_tirages.csv"
            faits = lire_tirages(chemin)
            if len(faits) > tirages:
                raise ValueError(f"{chemin.name} contient plus de tirages que demandé.")
            rng = np.random.default_rng(graine)
            m = len(donnees["x"])
            for k in range(len(faits)):                    # rejouer le générateur
                f = rng.uniform(1 - amplitude, 1 + amplitude, m)
                if faits[k]["controle_facteurs"] != controle_facteurs(f):
                    raise ValueError(f"{nom} : le tirage {k} ne correspond pas au générateur.")
            if len(faits) == tirages:
                if bavard:
                    print(f"{nom} : {tirages} tirages déjà faits.", flush=True)
                continue
            g0 = graphe_perturbe(donnees, np.ones(m))
            t = centralites_topologiques(g0)
            degre = np.bincount(g0.aretes.ravel(), minlength=g0.n_noeuds)
            nouveau_fichier = not chemin.is_file()
            debut = time.perf_counter()
            with chemin.open("a", newline="", encoding="utf-8") as fichier:
                ecrivain = csv.DictWriter(fichier, fieldnames=colonnes_tirage())
                if nouveau_fichier:
                    ecrivain.writeheader()
                for k in range(len(faits), tirages):
                    if limite_nouveaux is not None and nouveaux >= limite_nouveaux:
                        interrompu = True
                        break
                    f = rng.uniform(1 - amplitude, 1 + amplitude, m)
                    fk = centralites_ponderees(graphe_perturbe(donnees, f), methode_courant)
                    ecrivain.writerow({"tirage": k, "controle_facteurs": controle_facteurs(f),
                                       **comparer_tirage(t, fk, degre)})
                    fichier.flush()
                    nouveaux += 1
                    if bavard:
                        ecoule = time.perf_counter() - debut
                        faits_ici = k + 1 - len(faits)
                        reste = ecoule / faits_ici * (tirages - k - 1)
                        print(f"\r{nom} : tirage {k + 1}/{tirages}  "
                              f"({ecoule / faits_ici:.1f} s/tirage, reste ~{reste / 60:.1f} min)   ",
                              end="", flush=True)
            meta["durees_secondes"][nom] = meta["durees_secondes"].get(nom, 0.0) + time.perf_counter() - debut
            if bavard:
                print(flush=True)
            if interrompu:
                break
    except KeyboardInterrupt:
        interrompu = True
        print("\nInterruption : les tirages finis sont sauvegardés ; relancer avec --resume.", flush=True)

    complets = {nom: len(lire_tirages(sortie / f"{nom}_tirages.csv")) for nom in noms}
    resume = []
    for nom, k in complets.items():
        if k == 0:
            continue
        lignes = lire_tirages(sortie / f"{nom}_tirages.csv")
        for fam in FAMILLES:
            for ens in ENSEMBLES:
                d = np.array([float(l[f"delta_rho_{fam}_{ens}"]) for l in lignes])
                resume.append({"cas": nom, "famille": fam, "ensemble": ens, "amplitude": amplitude,
                               "graine": graine, "tirages_demandes": tirages, **resumer(d)})
    if resume:
        ecrire_csv(sortie / "robustesse.csv", resume)
    meta["tirages_faits"] = complets
    meta["statut"] = "termine" if all(k == tirages for k in complets.values()) else "interrompu"
    meta["date_maj_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    chemin_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--run-id", required=True, help="nom du run (dossier de sortie)")
    parser.add_argument("--lot1", required=True, help="run-id du lot 1 (13_reseaux_matpower)")
    parser.add_argument("--cas", nargs="+", required=True, help="noms des cas")
    parser.add_argument("--tirages", type=int, default=200, help="nombre de tirages par cas (défaut 200)")
    parser.add_argument("--amplitude", type=float, default=0.1, help="perturbation relative (défaut 0,1)")
    parser.add_argument("--graine", type=int, default=0, help="graine du générateur (défaut 0)")
    parser.add_argument("--methode-courant", choices=METHODES_COURANT, default="paires",
                        help="algorithme de l'intermédiarité K (défaut : paires, celui du lot 2)")
    parser.add_argument("--resume", action="store_true", help="reprendre un run interrompu")
    args = parser.parse_args(argv)
    dossier_lot1 = DOSSIER_DATA / "13_reseaux_matpower" / "runs" / args.lot1
    manquants = [n for n in args.cas for s in ("noeuds", "branches")
                 if not (dossier_lot1 / f"{n}_{s}.csv").is_file()]
    if manquants:
        print(f"Tables du lot 1 introuvables dans {dossier_lot1} pour : {sorted(set(manquants))}",
              file=sys.stderr)
        return 1
    try:
        meta = executer(args.cas, dossier_lot1, args.run_id, DOSSIER_DATA, args.tirages, args.amplitude,
                        args.graine, args.methode_courant, args.resume, bavard=True)
    except (FileExistsError, FileNotFoundError, ValueError) as erreur:
        print(erreur, file=sys.stderr)
        return 1
    sortie = DOSSIER_DATA / "15_robustesse_centralites" / "runs" / args.run_id
    print(f"\nStatut : {meta['statut']}  ({meta['tirages_faits']})")
    if (sortie / "robustesse.csv").is_file():
        print(f"{'cas':<18}{'famille':<16}{'ensemble':<14}{'n':>5}{'Δρ>0':>7}{'Δρ<0':>7}"
              f"{'médiane':>9}{'2,5 %':>8}{'97,5 %':>8}")
        for r in lire_csv(sortie / "robustesse.csv"):
            print(f"{r['cas']:<18}{r['famille']:<16}{r['ensemble']:<14}{r['tirages']:>5}" + "".join(
                f"{float(r[k]):>{w}.3f}" for k, w in (("fraction_delta_positif", 7), ("fraction_delta_negatif", 7),
                                                     ("delta_median", 9), ("delta_p2_5", 8), ("delta_p97_5", 8))))
    print(f"Sorties : {sortie}")
    return 0 if meta["statut"] == "termine" else 3


if __name__ == "__main__":
    sys.exit(main())
