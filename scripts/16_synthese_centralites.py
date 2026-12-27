"""
Lot 3 de l'option B : consolidation des résultats et figures, sans recalculer
aucune centralité.

Ce script lit des résultats déjà enregistrés :

- un run du lot 1 (``13_reseaux_matpower.py``) : tables des nœuds et des
  branches, diagnostic structurel, statistiques des réactances ;
- un ou plusieurs runs nominaux du script 14 (``14_centralites_noeuds.py``) :
  centralités, rangs, corrélations, contrôles ;
- facultativement, un ou plusieurs runs de perturbations du script 15
  (``15_robustesse_centralites.py``).

Il vérifie que ces runs sont compatibles (même lot 1, mêmes empreintes des
tables, mêmes conventions, aucun cas en double, même amplitude et même graine
pour les perturbations), puis écrit des tableaux consolidés et toutes les
figures du lot 3. On peut donc le relancer autant de fois qu'on veut (nouveau
``--run-id``) pour retoucher les figures : seul le schéma local et la
disposition des schémas demandent un calcul, et ni l'un ni l'autre n'est une
centralité (flux d'un transfert unitaire, positions de dessin).

Sorties :

    data/16_synthese_centralites/runs/<run-id>/
        synthese_structure.csv     une ligne par réseau : taille, degrés, maillage,
                                   cycles, feuilles, transformateurs, réactances, r/x
        synthese_correlations.csv  rho(T,F), rho(T,K), rho(F,K), Delta rho, g, ex æquo
        synthese_ecarts.csv        écarts de rang |T-K| et |F-K|, bruts et / N,
                                   tous les nœuds, dans et hors cycle
        synthese_nulles.csv        centralités nulles, nulles hors feuilles, ex æquo
        synthese_top_ecarts.csv    les 10 plus grands |F-K| par réseau et famille
        synthese_robustesse.csv    Delta rho nominal et sous perturbation
        synthese_controles.csv     erreurs numériques maximales des contrôles
        synthese_durees.csv        durées de calcul enregistrées (indicatives)
        variantes.csv              (si deux variantes demandées) mêmes arêtes ?
                                   réactances différentes ?
        positions/<cas>.csv        positions de dessin des schémas (graine fixe)
        metadata.json              runs lus, empreintes, paramètres, figures
    figures/16_synthese_centralites/runs/<run-id>/
        fig01 ... fig11 (PNG et PDF), schemas/ (PNG), schema_local (PNG et PDF)

Usage (PowerShell), depuis la racine du dépôt :

    python scripts\\16_synthese_centralites.py --run-id synthese --lot1 lot3 `
        --nominal lot3-nominal lot3-activsg2000 --robustesse pert-petits pert-500

Les codes courts des figures 9 (« 30m », « 118 », ...) sont donnés dans
``synthese_structure.csv`` (colonne ``code``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from cascade_entropy.centralites_noeuds import flux_transfert, fusionner_branches, valeurs_nettoyees  # noqa: E402
from cascade_entropy.chemins import DOSSIER_DATA, DOSSIER_FIGURES  # noqa: E402
from cascade_entropy.disposition_graphes import disposition_reseau  # noqa: E402
from cascade_entropy.reseaux_matpower import ponts_graphe_simple  # noqa: E402

SCRIPT_VERSION = "1.0.0"
FAMILLES = ("proximite", "intermediarite")
LIBELLES = {"proximite": "Proximité", "intermediarite": "Intermédiarité"}
ENSEMBLES = ("tous", "sans_degre_1")
MODELES = ("T", "F", "K")
NOMS_COURTS = {"case14": "IEEE 14", "case24_ieee_rts": "RTS 24", "case30": "IEEE 30 mod.",
               "case_ieee30": "IEEE 30", "case39": "IEEE 39", "case57": "IEEE 57", "case59": "Australie 59",
               "case_RTS_GMLC": "RTS-GMLC", "case118": "IEEE 118", "case_ACTIVSg200": "ACTIVSg200",
               "case_ACTIVSg500": "ACTIVSg500", "case_ACTIVSg2000": "ACTIVSg2000"}
CODES = {"case14": "14", "case24_ieee_rts": "24", "case30": "30m", "case_ieee30": "30", "case39": "39",
         "case57": "57", "case59": "59", "case_RTS_GMLC": "73", "case118": "118", "case_ACTIVSg200": "200",
         "case_ACTIVSg500": "500", "case_ACTIVSg2000": "2000"}
# Couleurs sûres pour les daltoniens (Okabe et Ito), une par modèle et par rôle.
COULEURS = {"T": "#6B6B6B", "F": "#0072B2", "K": "#D55E00"}
MARQUEURS = {"T": "o", "F": "s", "K": "D"}
HACHURES = {"T": "", "F": "///", "K": "..."}
CYCLE = {"dans": ("#009E73", "o", "dans un cycle"), "hors": ("#CC79A7", "^", "hors cycle")}
SIGNE = {"positif": "#56B4E9", "negatif": "#E69F00"}
LARGEUR = 6.5        # pouces : largeur du texte d'un rapport (lettre US, marges 1 po)
SCHEMA_LOCAL_DEFAUT = "case118:80,98,99,100:80:100"
VARIANTES_DEFAUT = "case30:case_ieee30"


# --------------------------------------------------------------------------
# Lecture et contrôles de compatibilité
# --------------------------------------------------------------------------


def sha256(chemin: Path) -> str:
    """Empreinte SHA-256 d'un fichier."""
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def lire_csv(chemin: Path) -> list[dict]:
    """Lit un CSV en liste de dictionnaires."""
    with chemin.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ecrire_csv(chemin: Path, lignes: list[dict]) -> None:
    """Écrit une liste de dictionnaires en CSV (colonnes de la première ligne)."""
    with chemin.open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


def nombre(valeur) -> float:
    """Convertit une cellule CSV en flottant ; vide ou absente donne NaN."""
    try:
        return float(valeur)
    except (TypeError, ValueError):
        return float("nan")


def nom_court(cas: str) -> str:
    """Nom lisible d'un cas pour les figures."""
    return NOMS_COURTS.get(cas, cas)


def code(cas: str) -> str:
    """Code court d'un cas pour les nuages de points (figure 9)."""
    return CODES.get(cas, cas)


def charger_nominaux(dossier_lot1: Path, runs: list[Path]) -> dict:
    """
    Lit les runs du script 14 et vérifie leur compatibilité avec le lot 1.

    Refuse : un run sans metadata.json, un run construit sur un autre lot 1,
    des tables du lot 1 modifiées depuis (empreintes différentes), des
    conventions différentes d'un run à l'autre (la méthode de calcul de K, qui
    donne le même résultat, est permise), et un cas présent dans deux runs.
    """
    cas_vers_run: dict[str, Path] = {}
    conventions_ref = None
    for run in runs:
        chemin_meta = run / "metadata.json"
        if not chemin_meta.is_file():
            raise FileNotFoundError(f"{chemin_meta} introuvable.")
        meta = json.loads(chemin_meta.read_text(encoding="utf-8"))
        if Path(meta["lot1"]).name != dossier_lot1.name:
            raise ValueError(f"{run.name} a été calculé sur le lot 1 « {Path(meta['lot1']).name} », "
                             f"pas sur « {dossier_lot1.name} ».")
        for entree in meta["entrees"]:
            local = dossier_lot1 / Path(entree["fichier"]).name
            if not local.is_file() or sha256(local) != entree["sha256"]:
                raise ValueError(f"{run.name} : la table {local.name} du lot 1 a changé depuis le calcul.")
        conventions = {k: v for k, v in meta["conventions"].items() if k != "methode_courant"}
        if conventions_ref is None:
            conventions_ref = conventions
        elif conventions != conventions_ref:
            raise ValueError(f"{run.name} n'utilise pas les mêmes conventions que les autres runs.")
        for nom in meta["cas"]:
            if nom in cas_vers_run:
                raise ValueError(f"Le cas {nom} est présent dans deux runs : "
                                 f"{cas_vers_run[nom].name} et {run.name}.")
            cas_vers_run[nom] = run
    return cas_vers_run


def charger_robustesse(dossier_lot1: Path, runs: list[Path]) -> tuple[list[dict], dict]:
    """
    Lit les runs du script 15 : synthèses par cas (robustesse.csv) et
    paramètres. Refuse un run calculé sur un autre lot 1, des tables du lot 1
    modifiées, une amplitude ou une graine différente d'un run à l'autre, et un
    cas présent dans deux runs. Un run interrompu est accepté : le nombre de
    tirages faits est reporté.
    """
    lignes, vus, params_ref = [], {}, None
    for run in runs:
        meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        p = meta["parametres"]
        if Path(p["lot1"]).name != dossier_lot1.name:
            raise ValueError(f"{run.name} a été calculé sur un autre lot 1.")
        for fichier, empreinte in p["entrees_sha256"].items():
            if sha256(dossier_lot1 / fichier) != empreinte:
                raise ValueError(f"{run.name} : la table {fichier} du lot 1 a changé depuis le calcul.")
        cle = (p["amplitude"], p["graine"])
        if params_ref is None:
            params_ref = cle
        elif cle != params_ref:
            raise ValueError("Les runs de perturbation n'ont pas la même amplitude ou la même graine.")
        if not (run / "robustesse.csv").is_file():
            continue
        for l in lire_csv(run / "robustesse.csv"):
            if l["cas"] in vus and vus[l["cas"]] != run.name:
                raise ValueError(f"Le cas {l['cas']} est présent dans deux runs de perturbation.")
            vus[l["cas"]] = run.name
            lignes.append(l | {"run": run.name, "statut_run": meta.get("statut", "")})
    params = {} if params_ref is None else {"amplitude": params_ref[0], "graine": params_ref[1]}
    return lignes, params


def graphe_depuis_tables(noeuds: list[dict], branches: list[dict]):
    """
    Graphe électrique d'un cas, mêmes conventions que le script 14 : branches
    en service, longueur x * tau (tau = 1 si le rapport vaut 0), branches
    parallèles fusionnées par addition des susceptances, déphasage refusé.
    """
    actives = [r for r in branches if int(r["en_service"]) == 1]
    if any(float(r["dephasage_deg"]) != 0 for r in actives):
        raise ValueError("Déphasage non nul : hors des conventions de ce lot.")
    extremites = [[int(r["indice_a"]), int(r["indice_b"])] for r in actives]
    x = [float(r["x_pu"]) * (float(r["rapport"]) or 1.0) for r in actives]
    return fusionner_branches(len(noeuds), extremites, x)


def aretes_simples(branches: list[dict]) -> np.ndarray:
    """Arêtes du graphe simple des branches en service, triées."""
    paires = {tuple(sorted((int(r["indice_a"]), int(r["indice_b"])))) for r in branches
              if int(r["en_service"]) == 1}
    return np.array(sorted(paires), dtype=int).reshape(-1, 2)


# --------------------------------------------------------------------------
# Tableaux consolidés
# --------------------------------------------------------------------------


def ligne_structure(nom: str, dossier_lot1: Path) -> dict:
    """Une ligne de synthese_structure.csv, à partir des sorties du lot 1."""
    diag = json.loads((dossier_lot1 / f"{nom}_diagnostic.json").read_text(encoding="utf-8"))
    ligne = {"cas": nom, "nom": nom_court(nom), "code": code(nom), "n_noeuds": diag["n_noeuds"],
             "n_branches_en_service": diag["n_branches_en_service"], "n_aretes_simples": diag["n_aretes_simples"],
             "n_composantes": diag["n_composantes"], "n_feuilles": diag["n_noeuds_feuilles"],
             "fraction_feuilles": diag["n_noeuds_feuilles"] / diag["n_noeuds"],
             "degre_moyen": diag["degre_simple"]["moyenne"], "degre_max": diag["degre_simple"]["max"],
             "n_paires_paralleles": diag["n_paires_paralleles"],
             "n_transformateurs_rapport_non_nul": diag["n_rapport_non_nul"],
             "n_branches_tensions_differentes": diag["n_tensions_base_differentes"],
             "n_niveaux_tension": len(diag["niveaux_tension_kv"]),
             "x_min_pu": diag["reactance_min_pu"], "x_max_pu": diag["reactance_max_pu"],
             "mu_multigraphe": diag["rang_cyclomatique_multigraphe"], "mu_simple": diag["rang_cyclomatique_simple"],
             "maillage_buhl": diag["maillage_buhl_simple"],
             "fraction_aretes_dans_un_cycle": diag["fraction_aretes_dans_un_cycle"],
             "fraction_noeuds_dans_un_cycle": diag["fraction_noeuds_dans_un_cycle"]}
    stats = {}
    if (dossier_lot1 / "reactances.csv").is_file():
        stats = {l["grandeur"]: l for l in lire_csv(dossier_lot1 / "reactances.csv") if l["cas"] == nom}
    for grandeur in ("x_tau", "x_equivalente"):
        for q in ("moyenne", "mediane", "ecart_type", "coefficient_variation", "q1", "q3"):
            ligne[f"{grandeur}_{q}"] = nombre(stats.get(grandeur, {}).get(q))
    particularites = {}
    if (dossier_lot1 / "particularites_dc.csv").is_file():
        particularites = next((l for l in lire_csv(dossier_lot1 / "particularites_dc.csv") if l["cas"] == nom), {})
    ligne["r_sur_x_mediane"] = nombre(particularites.get("r_sur_x_mediane"))
    ligne["n_r_superieur_ou_egal_x"] = nombre(particularites.get("n_r_superieur_ou_egal_x"))
    ligne["n_liaisons_hvdc"] = nombre(particularites.get("n_liaisons_hvdc_en_service"))
    return ligne


def table_centralites(run: Path, nom: str) -> dict:
    """Colonnes de <cas>_centralites.csv en tableaux NumPy."""
    lignes = lire_csv(run / f"{nom}_centralites.csv")
    return {k: np.array([nombre(l[k]) for l in lignes]) for k in lignes[0]}


def lignes_ecarts(nom: str, t: dict) -> list[dict]:
    """Écarts de rang |T-K| et |F-K|, bruts et divisés par N, par groupe de nœuds."""
    n = len(t["indice"])
    cycle = t["dans_un_cycle"] == 1
    lignes = []
    for fam in FAMILLES:
        for groupe, masque in (("tous", np.ones(n, dtype=bool)), ("dans_un_cycle", cycle), ("hors_cycle", ~cycle)):
            ligne = {"cas": nom, "famille": fam, "groupe": groupe, "n_noeuds": int(masque.sum())}
            for paire in ("TK", "FK"):
                e = np.abs(t[f"ecart_{paire}_{fam}"][masque])
                ligne[f"ecart_{paire}_moyen"] = float(e.mean()) if e.size else float("nan")
                ligne[f"ecart_{paire}_median"] = float(np.median(e)) if e.size else float("nan")
                ligne[f"ecart_{paire}_max"] = float(e.max()) if e.size else float("nan")
                ligne[f"ecart_{paire}_moyen_sur_N"] = ligne[f"ecart_{paire}_moyen"] / n
                ligne[f"ecart_{paire}_max_sur_N"] = ligne[f"ecart_{paire}_max"] / n
            lignes.append(ligne)
    return lignes


def lignes_nulles(nom: str, t: dict) -> list[dict]:
    """Valeurs nulles (après nettoyage de l'arrondi, comme pour les rangs) et ex æquo."""
    feuille = t["degre"] == 1
    lignes = []
    for fam in FAMILLES:
        for m in MODELES:
            propre = valeurs_nettoyees(t[f"{fam}_{m}"])
            nul = propre == 0
            n = len(propre)
            lignes.append({"cas": nom, "famille": fam, "modele": m, "n_noeuds": n,
                           "n_feuilles": int(feuille.sum()), "n_nulles": int(nul.sum()),
                           "n_nulles_hors_feuilles": int((nul & ~feuille).sum()),
                           "fraction_nulles": float(nul.mean()),
                           "fraction_nulles_hors_feuilles": float((nul & ~feuille).sum() / max((~feuille).sum(), 1)),
                           "n_ex_aequo": int(n - len(np.unique(propre)))})
    return lignes


def lignes_top(nom: str, t: dict, n_top: int = 10) -> list[dict]:
    """Les plus grands écarts |rang F - rang K| d'un réseau, par famille."""
    n = len(t["indice"])
    lignes = []
    for fam in FAMILLES:
        e = t[f"ecart_FK_{fam}"]
        for i in np.argsort(-np.abs(e), kind="stable")[:n_top]:
            lignes.append({"cas": nom, "famille": fam, "noeud": int(t["noeud"][i]), "degre": int(t["degre"][i]),
                           "dans_un_cycle": int(t["dans_un_cycle"][i]), "rang_T": t[f"rang_{fam}_T"][i],
                           "rang_F": t[f"rang_{fam}_F"][i], "rang_K": t[f"rang_{fam}_K"][i],
                           "ecart_FK": e[i], "ecart_FK_sur_N": e[i] / n})
    return lignes


def lignes_robustesse(correlations: list[dict], perturbations: list[dict]) -> list[dict]:
    """
    Delta rho nominal à côté de sa distribution sous perturbation. La fraction
    de tirages qui gardent le signe nominal est calculée à partir des fractions
    positives et négatives ; un Delta rho nominal nul n'a pas de signe (NaN).
    Un réseau sans perturbation garde sa ligne, marquée « non réalisé ».
    """
    lignes = []
    for c in correlations:
        p = next((l for l in perturbations if l["cas"] == c["cas"] and l["famille"] == c["famille"]
                  and l["ensemble"] == c["ensemble"]), None)
        nominal = nombre(c["delta_rho"])
        ligne = {"cas": c["cas"], "famille": c["famille"], "ensemble": c["ensemble"], "delta_nominal": nominal}
        if p is None:
            lignes.append(ligne | {"statut": "non réalisé", "tirages": 0} | {
                k: float("nan") for k in ("delta_median", "delta_p2_5", "delta_p97_5", "delta_ecart_type",
                                          "fraction_delta_positif", "fraction_delta_negatif",
                                          "fraction_signe_nominal")})
            continue
        if nominal > 0:
            meme = nombre(p["fraction_delta_positif"])
        elif nominal < 0:
            meme = nombre(p["fraction_delta_negatif"])
        else:
            meme = float("nan")
        statut = "complet" if int(p["tirages"]) == int(p["tirages_demandes"]) else "partiel"
        lignes.append(ligne | {"statut": statut, "tirages": int(p["tirages"])} | {
            k: nombre(p[k]) for k in ("delta_median", "delta_p2_5", "delta_p97_5", "delta_ecart_type",
                                      "fraction_delta_positif", "fraction_delta_negatif")}
            | {"fraction_signe_nominal": meme})
    return lignes


def comparer_variantes(nom_a: str, nom_b: str, dossier_lot1: Path) -> dict:
    """
    Deux variantes d'un même réseau : mêmes arêtes (numéros MATPOWER) ? Combien
    de branches en service ont une réactance ou un rapport différent ? Écart
    relatif maximal des longueurs x * tau.
    """
    def lire(nom):
        b = [r for r in lire_csv(dossier_lot1 / f"{nom}_branches.csv") if int(r["en_service"]) == 1]
        cles = [tuple(sorted((int(r["noeud_a"]), int(r["noeud_b"])))) for r in b]
        return b, cles
    ba, ca = lire(nom_a)
    bb, cb = lire(nom_b)
    memes_aretes = sorted(set(ca)) == sorted(set(cb))
    ligne = {"variante_a": nom_a, "variante_b": nom_b, "memes_aretes_simples": memes_aretes,
             "n_branches_a": len(ba), "n_branches_b": len(bb)}
    if memes_aretes and len(ba) == len(bb) and sorted(ca) == sorted(cb):
        ordre_a = sorted(range(len(ba)), key=lambda k: (ca[k], float(ba[k]["x_pu"])))
        ordre_b = sorted(range(len(bb)), key=lambda k: (cb[k], float(bb[k]["x_pu"])))
        xa = np.array([float(ba[k]["x_pu"]) for k in ordre_a])
        xb = np.array([float(bb[k]["x_pu"]) for k in ordre_b])
        ta = np.array([float(ba[k]["rapport"]) for k in ordre_a])
        tb = np.array([float(bb[k]["rapport"]) for k in ordre_b])
        la, lb = xa * np.where(ta == 0, 1, ta), xb * np.where(tb == 0, 1, tb)
        ligne |= {"n_x_differents": int(np.sum(~np.isclose(xa, xb, rtol=1e-12, atol=0))),
                  "n_rapports_differents": int(np.sum(~np.isclose(ta, tb, rtol=1e-12, atol=0))),
                  "ecart_relatif_max_x_tau": float(np.max(np.abs(la - lb) / np.maximum(np.abs(la), 1e-300)))}
    else:
        ligne |= {"n_x_differents": -1, "n_rapports_differents": -1, "ecart_relatif_max_x_tau": float("nan")}
    return ligne


# --------------------------------------------------------------------------
# Figures : outils communs
# --------------------------------------------------------------------------


def style() -> None:
    """Style commun : polices de 10 à 11 pt à la taille d'insertion, cadre ouvert."""
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight"})


def enregistrer(fig, dossier: Path, nom: str, pdf: bool = True, dpi: int = 300) -> list[str]:
    """Enregistre en PNG (et en PDF si demandé), puis ferme la figure."""
    sorties = []
    for extension in (("png", "pdf") if pdf else ("png",)):
        chemin = dossier / f"{nom}.{extension}"
        fig.savefig(chemin, dpi=dpi)
        sorties.append(str(chemin))
    plt.close(fig)
    return sorties


def etiquettes_reseaux(ax, noms: list[str]) -> None:
    """Noms des réseaux en abscisse, inclinés pour rester lisibles à 10 pt."""
    ax.set_xticks(range(len(noms)), [nom_court(n) for n in noms], rotation=45, ha="right")


def axe_log_lisible(ax, axe: str = "x") -> None:
    """Échelle logarithmique avec des graduations écrites en clair (10, 30, 100, ...), sans exposants."""
    from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
    cible = ax.xaxis if axe == "x" else ax.yaxis
    (ax.set_xscale if axe == "x" else ax.set_yscale)("log")
    cible.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]))
    cible.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    cible.set_minor_formatter(NullFormatter())


def grouper_etiquettes(x: np.ndarray, y: np.ndarray, candidats, rayon: float, max_par_groupe: int = 3) -> list:
    """
    Regroupe les étiquettes de points trop proches (par exemple des ex æquo) :
    rend [(x, y, texte)] où un seul texte liste les numéros voisins, pour
    qu'aucune étiquette n'en recouvre une autre.
    """
    groupes: list[list] = []
    for i, texte in candidats:
        for g in groupes:
            if abs(x[i] - g[0]) <= rayon and abs(y[i] - g[1]) <= rayon:
                g[2].append(texte)
                break
        else:
            groupes.append([x[i], y[i], [texte]])
    return [(gx, gy, ", ".join(t[:max_par_groupe]) + (" …" if len(t) > max_par_groupe else ""))
            for gx, gy, t in groupes]


def correlation(correlations: list[dict], cas: str, fam: str, ens: str, cle: str) -> float:
    """Une valeur de synthese_correlations, NaN si absente."""
    l = next((c for c in correlations if c["cas"] == cas and c["famille"] == fam and c["ensemble"] == ens), None)
    return float("nan") if l is None else nombre(l[cle])


# --------------------------------------------------------------------------
# Figures 1 à 11
# --------------------------------------------------------------------------


def fig01_degres(noms: list[str], dossier_lot1: Path, dossier: Path) -> list[str]:
    """Distribution des degrés, un petit panneau par réseau (axe vertical logarithmique commun)."""
    k = len(noms)
    colonnes = min(4, k)
    rangees = int(np.ceil(k / colonnes))
    fig, axes = plt.subplots(rangees, colonnes, figsize=(LARGEUR, 1.9 * rangees + 0.4), sharey=True,
                             squeeze=False)
    for ax in axes.ravel()[k:]:
        ax.set_visible(False)
    for ax, nom in zip(axes.ravel(), noms):
        diag = json.loads((dossier_lot1 / f"{nom}_diagnostic.json").read_text(encoding="utf-8"))
        dist = {int(d): c for d, c in diag["distribution_degre_simple"].items()}
        degres = np.array(sorted(dist))
        ax.bar(degres, [dist[d] / diag["n_noeuds"] for d in degres], color=COULEURS["T"], width=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-4 if diag["n_noeuds"] > 1000 else 1e-3, 1)
        ax.set_title(f"{nom_court(nom)} (n = {diag['n_noeuds']})", fontsize=10)
        ax.set_xlim(0.3, max(degres.max(), 5) + 0.7)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
    for ax in axes[:, 0]:
        ax.set_ylabel("Fraction des nœuds")
    for ax in axes[-1, :]:
        ax.set_xlabel("Degré")
    fig.tight_layout()
    return enregistrer(fig, dossier, "fig01_distribution_degres")


def fig02_structure(structure: list[dict], dossier: Path) -> list[str]:
    """Six caractéristiques structurelles, une barre horizontale par réseau."""
    noms = [s["cas"] for s in structure]
    panneaux = (("n_noeuds", "Nombre de nœuds", True), ("maillage_buhl", "Maillage de Buhl", False),
                ("fraction_noeuds_dans_un_cycle", "Nœuds dans un cycle", False),
                ("fraction_feuilles", "Feuilles (degré 1)", False), ("degre_moyen", "Degré moyen", False),
                ("x_equivalente_coefficient_variation", "Dispersion des x\n(coefficient de variation)", False))
    fig, axes = plt.subplots(2, 3, figsize=(LARGEUR, 0.32 * len(noms) * 2 + 1.6), sharey=True)
    y = np.arange(len(noms))
    for ax, (cle, titre, log) in zip(axes.ravel(), panneaux):
        valeurs = np.array([nombre(s[cle]) for s in structure])
        if cle == "n_noeuds":
            # Échelle logarithmique : des points, pas des barres (leur longueur n'aurait pas de sens).
            ax.scatter(valeurs, y, marker="o", s=22, color=COULEURS["T"], zorder=3)
            ax.scatter([nombre(s["n_aretes_simples"]) for s in structure], y, marker="s", s=22,
                       facecolors="white", edgecolors="black", zorder=3)
            titre = "Nœuds (●) et arêtes (□)"
        else:
            ax.barh(y, valeurs, color=COULEURS["T"], height=0.7)
        if log:
            axe_log_lisible(ax, "x")
        ax.set_title(titre, fontsize=10)
        ax.set_yticks(y, [nom_court(n) for n in noms])
        ax.invert_yaxis()
        ax.margins(x=0.05)
    fig.tight_layout()
    return enregistrer(fig, dossier, "fig02_structure")


def fig_correlations(noms: list[str], correlations: list[dict], fam: str, dossier: Path, nom_fichier: str) -> list[str]:
    """
    rho(T,K) (cercle gris) et rho(F,K) (carré bleu) par réseau, reliés par une
    flèche qui monte si F rapproche le classement de K. Plein : tous les nœuds ;
    vide : nœuds de degré 1 exclus du classement.
    """
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.4))
    for i, nom in enumerate(noms):
        for decalage, ens, plein in ((-0.15, "tous", True), (0.15, "sans_degre_1", False)):
            tk = correlation(correlations, nom, fam, ens, "rho_TK")
            fk = correlation(correlations, nom, fam, ens, "rho_FK")
            x = i + decalage
            if np.isfinite(tk) and np.isfinite(fk):
                ax.annotate("", xy=(x, fk), xytext=(x, tk), arrowprops={"arrowstyle": "->", "color": "0.35",
                                                                        "lw": 1.0, "shrinkA": 3, "shrinkB": 3})
            ax.plot(x, tk, MARQUEURS["T"], ms=6, mec=COULEURS["T"], mfc=COULEURS["T"] if plein else "white")
            ax.plot(x, fk, MARQUEURS["F"], ms=6, mec=COULEURS["F"], mfc=COULEURS["F"] if plein else "white")
    etiquettes_reseaux(ax, noms)
    ax.set_ylabel("ρ de Spearman avec K")
    ax.set_title(f"{LIBELLES[fam]} : accord des classements T et F avec K", pad=30)
    ax.grid(True, axis="y", alpha=0.3)
    reperes = [plt.Line2D([], [], marker="o", ls="", ms=6, color=COULEURS["T"], label="T contre K"),
               plt.Line2D([], [], marker="s", ls="", ms=6, color=COULEURS["F"], label="F contre K"),
               plt.Line2D([], [], marker="s", ls="", ms=6, mec=COULEURS["F"], mfc="white",
                          label="sans les nœuds de degré 1")]
    ax.legend(handles=reperes, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.margins(x=0.03)
    fig.tight_layout()
    return enregistrer(fig, dossier, nom_fichier)


def fig05_delta_rho(noms: list[str], correlations: list[dict], dossier: Path) -> list[str]:
    """Delta rho = rho(F,K) - rho(T,K) par réseau ; hachures pour les valeurs négatives."""
    fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 5.6), sharex=True)
    x = np.arange(len(noms))
    for ax, fam in zip(axes, FAMILLES):
        for decalage, ens, alpha in ((-0.2, "tous", 1.0), (0.2, "sans_degre_1", 0.45)):
            d = np.array([correlation(correlations, n, fam, ens, "delta_rho") for n in noms])
            couleurs = [SIGNE["positif"] if v >= 0 else SIGNE["negatif"] for v in d]
            barres = ax.bar(x + decalage, np.nan_to_num(d), width=0.38, color=couleurs, alpha=alpha,
                            edgecolor="black", linewidth=0.5)
            for b, v in zip(barres, d):
                if v < 0:
                    b.set_hatch("///")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("Δρ")
        ax.set_title(f"{LIBELLES[fam]} : Δρ = ρ(F,K) − ρ(T,K)")
        ax.grid(True, axis="y", alpha=0.3)
    etiquettes_reseaux(axes[-1], noms)
    reperes = [plt.Rectangle((0, 0), 1, 1, fc=SIGNE["positif"], ec="black", lw=0.5, label="Δρ > 0 (F aide)"),
               plt.Rectangle((0, 0), 1, 1, fc=SIGNE["negatif"], ec="black", lw=0.5, hatch="///",
                             label="Δρ < 0 (F nuit)"),
               plt.Rectangle((0, 0), 1, 1, fc="white", ec="black", lw=0.5, label="pâle : sans degré 1")]
    axes[0].legend(handles=reperes, loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=3)
    fig.tight_layout()
    return enregistrer(fig, dossier, "fig05_delta_rho")


def fig06_g(noms: list[str], correlations: list[dict], dossier: Path) -> list[str]:
    """
    Gain absolu et gain relatif. Barre grise vide : l'écart à combler
    1 - rho(T,K) ; barre pleine : Delta rho ; texte : g = Delta rho / (1 - rho(T,K)),
    « n.d. » quand g n'est pas défini.
    """
    fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 5.8), sharex=True)
    x = np.arange(len(noms))
    for ax, fam in zip(axes, FAMILLES):
        ecart = np.array([1 - correlation(correlations, n, fam, "tous", "rho_TK") for n in noms])
        delta = np.array([correlation(correlations, n, fam, "tous", "delta_rho") for n in noms])
        g = np.array([correlation(correlations, n, fam, "tous", "g") for n in noms])
        ax.bar(x, np.nan_to_num(ecart), width=0.6, fill=False, edgecolor=COULEURS["T"], lw=1.0,
               label="écart à combler 1 − ρ(T,K)")
        ax.bar(x, np.nan_to_num(delta), width=0.36, color=COULEURS["F"], label="gain absolu Δρ")
        haut = np.nanmax(np.concatenate([ecart, delta, [0.05]]))
        for xi, e, d, gi in zip(x, ecart, delta, g):
            texte = "n.d." if not np.isfinite(gi) else f"{100 * gi:.0f} %"
            ax.text(xi, max(np.nan_to_num(e), np.nan_to_num(d), 0) + 0.04 * haut, texte, ha="center",
                    va="bottom", fontsize=10)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylim(min(0, np.nanmin(np.nan_to_num(delta))) * 1.25 - 0.02 * haut, haut * 1.3)
        ax.set_ylabel("Corrélation")
        ax.set_title(f"{LIBELLES[fam]} : part de l'écart comblée par F (g, en %)")
    etiquettes_reseaux(axes[-1], noms)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.4), ncol=2)
    fig.tight_layout()
    return enregistrer(fig, dossier, "fig06_g")


def fig07_rangs(nom: str, t: dict, dossier: Path, n_etiquettes: int = 4) -> list[str]:
    """
    Rangs T et F contre le rang K, pour les deux familles, diagonale d'accord
    parfait. Les nœuds des plus grands écarts |F - K| portent leur numéro.
    """
    fig, axes = plt.subplots(2, 2, figsize=(LARGEUR, LARGEUR), sharex=True, sharey=True)
    n = len(t["indice"])
    cycle = t["dans_un_cycle"] == 1
    for r, fam in enumerate(FAMILLES):
        rk = t[f"rang_{fam}_K"]
        for c, m in enumerate(("T", "F")):
            ax = axes[r, c]
            ry = t[f"rang_{fam}_{m}"]
            ax.plot([1, n], [1, n], color="0.5", lw=0.8, ls="--")
            taille = 14 if n <= 300 else 4
            for groupe, masque in (("dans", cycle), ("hors", ~cycle)):
                couleur, marqueur, libelle = CYCLE[groupe]
                ax.scatter(rk[masque], ry[masque], s=taille, color=couleur, marker=marqueur, label=libelle,
                           alpha=0.8 if n <= 300 else 0.5, linewidths=0)
            if m == "F":
                ecart = np.abs(ry - rk)
                candidats = [(i, str(int(t["noeud"][i]))) for i in np.argsort(-ecart, kind="stable")[:n_etiquettes]]
                for gx, gy, texte in grouper_etiquettes(rk, ry, candidats, rayon=0.06 * n):
                    ax.annotate(texte, (gx, gy), xytext=(4, 4), textcoords="offset points", fontsize=10,
                                bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8})
            ax.set_title(f"{LIBELLES[fam]} : {m} contre K", fontsize=11)
            ax.set_aspect("equal")
            ax.margins(0.03)
        axes[r, 0].set_ylabel("Rang T ou F")
    for ax in axes[-1]:
        ax.set_xlabel("Rang K (1 = le plus central)")
    fig.suptitle(f"{nom_court(nom)} (N = {n})", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    poignees, libelles = axes[0, 0].get_legend_handles_labels()
    fig.legend(poignees, libelles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               markerscale=1.5 if n <= 300 else 3)
    return enregistrer(fig, dossier, f"fig07_rangs_{nom}")


def fig08_ecarts(noms: list[str], tables: dict, fam: str, dossier: Path) -> list[str]:
    """|rang F - rang K| / N par réseau, dans et hors cycle (boîtes ; points si peu de nœuds)."""
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.6))
    rng = np.random.default_rng(0)
    for i, nom in enumerate(noms):
        t = tables[nom]
        n = len(t["indice"])
        e = np.abs(t[f"ecart_FK_{fam}"]) / n
        cycle = t["dans_un_cycle"] == 1
        for decalage, groupe, masque in ((-0.18, "dans", cycle), (0.18, "hors", ~cycle)):
            couleur, marqueur, _ = CYCLE[groupe]
            if not masque.any():
                ax.text(i + decalage, 0, "–", ha="center", va="bottom", fontsize=10)
                continue
            b = ax.boxplot([e[masque]], positions=[i + decalage], widths=0.3, showfliers=False,
                           patch_artist=True, medianprops={"color": "black"})
            b["boxes"][0].set(facecolor="white", edgecolor=couleur)
            if masque.sum() <= 200:
                ax.scatter(i + decalage + rng.uniform(-0.07, 0.07, masque.sum()), e[masque], s=5, color=couleur,
                           marker=marqueur, alpha=0.6, linewidths=0)
    etiquettes_reseaux(ax, noms)
    ax.set_ylabel("|rang F − rang K| / N")
    ax.set_title(f"{LIBELLES[fam]} : écarts de rang entre F et K")
    ax.grid(True, axis="y", alpha=0.3)
    reperes = [plt.Line2D([], [], marker=CYCLE[g][1], ls="", color=CYCLE[g][0], label=CYCLE[g][2])
               for g in ("dans", "hors")]
    ax.legend(handles=reperes, loc="upper left")
    fig.tight_layout()
    return enregistrer(fig, dossier, f"fig08_ecarts_{fam}")


PROPRIETES = (("n_noeuds", "Nombre de nœuds", True), ("maillage_buhl", "Maillage de Buhl", False),
              ("degre_moyen", "Degré moyen", False), ("fraction_feuilles", "Fraction de feuilles", False),
              ("x_equivalente_coefficient_variation", "Coefficient de variation des x", False),
              ("fraction_aretes_dans_un_cycle", "Arêtes dans un cycle", False))


def fig09_proprietes(structure: list[dict], correlations: list[dict], fam: str, metrique: str,
                     dossier: Path) -> list[str]:
    """
    Nuages exploratoires : une grandeur de corrélation en fonction de six
    propriétés structurelles. Chaque point porte le code court de son réseau
    (colonne « code » de synthese_structure.csv). Aucune régression.
    """
    fig, axes = plt.subplots(2, 3, figsize=(LARGEUR, 5.2), sharey=True)
    y = np.array([correlation(correlations, s["cas"], fam, "tous", metrique) for s in structure])
    for ax, (cle, titre, log) in zip(axes.ravel(), PROPRIETES):
        x = np.array([nombre(s[cle]) for s in structure])
        ax.scatter(x, y, s=18, color=COULEURS["F"], zorder=3)
        for xi, yi, s in zip(x, y, structure):
            if np.isfinite(xi) and np.isfinite(yi):
                ax.annotate(s["code"], (xi, yi), xytext=(3, 2), textcoords="offset points", fontsize=10)
        if log:
            axe_log_lisible(ax, "x")
        if metrique == "delta_rho":
            ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel(titre, fontsize=10)
        ax.margins(0.12)
        ax.grid(True, alpha=0.3)
    libelle = "Δρ" if metrique == "delta_rho" else "ρ(F,K)"
    for ax in axes[:, 0]:
        ax.set_ylabel(libelle)
    fig.suptitle(f"{LIBELLES[fam]} : {libelle} selon la structure (exploratoire, sans régression)",
                 x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    return enregistrer(fig, dossier, f"fig09_{fam}_{metrique}")


def fig10_robustesse(noms: list[str], robustesse: list[dict], dossier: Path) -> list[str]:
    """
    Delta rho nominal (losange noir), médiane des perturbations (cercle) et
    intervalle 2,5 %-97,5 % (barre). Le pourcentage indique les tirages qui
    gardent le signe nominal ; « non réalisé » marque un réseau sans perturbation.
    """
    fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 6.0), sharex=True)
    for ax, fam in zip(axes, FAMILLES):
        lignes = {l["cas"]: l for l in robustesse if l["famille"] == fam and l["ensemble"] == "tous"}
        bornes = []
        for i, nom in enumerate(noms):
            l = lignes.get(nom)
            if l is None:
                continue
            nominal = nombre(l["delta_nominal"])
            ax.plot(i, nominal, "D", color="black", ms=5, zorder=4)
            bornes.append(nominal)
            if l["statut"] == "non réalisé":
                ax.annotate("non\nréalisé", (i, nominal), xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=10, color="#6B6B6B")
                continue
            med, bas, haut = (nombre(l[k]) for k in ("delta_median", "delta_p2_5", "delta_p97_5"))
            ax.errorbar(i + 0.15, med, yerr=[[med - bas], [haut - med]], fmt="o", color=COULEURS["F"], ms=5,
                        capsize=3, lw=1.2)
            bornes += [bas, haut]
            pct = nombre(l["fraction_signe_nominal"])
            texte = "n.d." if not np.isfinite(pct) else f"{100 * pct:.0f} %"
            if l["statut"] == "partiel":
                texte += f"\n({l['tirages']} t.)"
            ax.annotate(texte, (i + 0.15, haut), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=10)
        ax.axhline(0, color="black", lw=0.8)
        if bornes:
            b = np.array(bornes)
            etendue = max(np.nanmax(b) - np.nanmin(b), 0.02)
            ax.set_ylim(np.nanmin(b) - 0.15 * etendue, np.nanmax(b) + 0.45 * etendue)
        ax.set_ylabel("Δρ")
        ax.set_title(f"{LIBELLES[fam]} : Δρ sous perturbation des réactances")
        ax.grid(True, axis="y", alpha=0.3)
    etiquettes_reseaux(axes[-1], noms)
    reperes = [plt.Line2D([], [], marker="D", ls="", color="black", label="nominal"),
               plt.Line2D([], [], marker="o", ls="-", color=COULEURS["F"],
                          label="médiane et 2,5 %–97,5 % des tirages"),
               plt.Line2D([], [], ls="", label="% : tirages de même signe")]
    axes[0].legend(handles=reperes, loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=3)
    fig.tight_layout()
    return enregistrer(fig, dossier, "fig10_robustesse")


def fig11_nulles(noms: list[str], nulles: list[dict], dossier: Path) -> list[str]:
    """Fraction des nœuds d'intermédiarité nulle en T, F et K : hors feuilles, puis tous les nœuds."""
    fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 5.8), sharex=True)
    x = np.arange(len(noms))
    for ax, (cle, titre) in zip(axes, (("fraction_nulles_hors_feuilles", "Nœuds de degré > 1"),
                                       ("fraction_nulles", "Tous les nœuds (feuilles comprises)"))):
        for k, m in enumerate(MODELES):
            v = [next((nombre(l[cle]) for l in nulles if l["cas"] == n and l["famille"] == "intermediarite"
                       and l["modele"] == m), float("nan")) for n in noms]
            ax.bar(x + (k - 1) * 0.27, np.nan_to_num(v), width=0.27, color=COULEURS[m], hatch=HACHURES[m],
                   edgecolor="white" if m == "T" else "black", linewidth=0.4, label=m)
        ax.set_ylabel("Fraction nulle")
        ax.set_title(f"Intermédiarité nulle : {titre.lower()}")
        ax.grid(True, axis="y", alpha=0.3)
    etiquettes_reseaux(axes[-1], noms)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.4), ncol=3)
    fig.tight_layout()
    return enregistrer(fig, dossier, "fig11_intermediarites_nulles")


# --------------------------------------------------------------------------
# Schémas topologiques
# --------------------------------------------------------------------------


def _dessiner_aretes(ax, positions, aretes, couleur="0.6", lw=None, ls="solid"):
    lw = lw if lw is not None else (0.8 if len(positions) <= 300 else 0.35)
    segments = positions[aretes]
    ax.add_collection(LineCollection(segments, colors=couleur, linewidths=lw, linestyles=ls, zorder=1))


def _cadre_schema(ax, positions):
    ax.set_aspect("equal")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, positions[:, 1].max() + 0.03)
    ax.set_xticks([])
    ax.set_yticks([])
    for cote in ax.spines.values():
        cote.set_visible(False)


def taille_noeud(n: int) -> float:
    """Taille des marqueurs des schémas selon le nombre de nœuds."""
    return 40 if n <= 60 else 18 if n <= 300 else 5


def schemas_reseau(nom: str, t: dict, aretes: np.ndarray, positions: np.ndarray, dossier: Path,
                   n_etiquettes: int = 8) -> list[str]:
    """
    Les schémas d'un réseau, tous avec les mêmes positions (sans signification
    géographique) : topologie ; feuilles, cycles et ponts ; rangs normalisés T,
    F, K par famille ; écart (rang F - rang K) / N par famille.
    """
    n = len(positions)
    s = taille_noeud(n)
    titre = f"{nom_court(nom)} : schéma topologique (positions sans signification géographique)"
    sorties = []

    fig, ax = plt.subplots(figsize=(LARGEUR, LARGEUR * 0.8))
    _dessiner_aretes(ax, positions, aretes)
    ax.scatter(positions[:, 0], positions[:, 1], s=s, color="0.15", zorder=2, linewidths=0)
    if n <= 40:
        for i in range(n):
            ax.annotate(str(int(t["noeud"][i])), positions[i], xytext=(3, 3), textcoords="offset points",
                        fontsize=10)
    _cadre_schema(ax, positions)
    ax.set_title(f"{titre}\n{n} nœuds, {len(aretes)} arêtes", fontsize=11)
    sorties += enregistrer(fig, dossier, f"{nom}_topologie", pdf=False)

    ponts = ponts_graphe_simple(n, aretes)
    est_pont = np.array([tuple(sorted(map(int, e))) in ponts for e in aretes])
    fig, ax = plt.subplots(figsize=(LARGEUR, LARGEUR * 0.8))
    if (~est_pont).any():
        _dessiner_aretes(ax, positions, aretes[~est_pont], couleur="0.45")
    if est_pont.any():
        _dessiner_aretes(ax, positions, aretes[est_pont], couleur="#E69F00", ls=(0, (3, 2)),
                         lw=1.2 if n <= 300 else 0.6)
    feuille = t["degre"] == 1
    cycle = t["dans_un_cycle"] == 1
    autre = ~feuille & ~cycle
    for masque, couleur, marqueur, libelle in ((cycle, CYCLE["dans"][0], "o", "nœud dans un cycle"),
                                                (feuille, CYCLE["hors"][0], "^", "feuille (degré 1)"),
                                                (autre, "0.3", "s", "autre nœud hors cycle")):
        if masque.any():
            ax.scatter(positions[masque, 0], positions[masque, 1], s=s, color=couleur, marker=marqueur,
                       zorder=2, label=libelle, linewidths=0)
    reperes = ax.get_legend_handles_labels()
    reperes[0].extend([plt.Line2D([], [], color="0.45", label="arête dans un cycle"),
                       plt.Line2D([], [], color="#E69F00", ls="--", label="pont")])
    reperes[1].extend(["arête dans un cycle", "pont"])
    ax.legend(*reperes, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3,
              markerscale=1 if n <= 300 else 2.5)
    _cadre_schema(ax, positions)
    ax.set_title(f"{nom_court(nom)} : feuilles, cycles et ponts\n"
                 f"{int(cycle.sum())} nœuds dans un cycle, {int(feuille.sum())} feuilles, "
                 f"{int(est_pont.sum())} ponts", fontsize=11)
    sorties += enregistrer(fig, dossier, f"{nom}_cycles", pdf=False)

    for fam in FAMILLES:
        hauteur = max(float(np.ptp(positions[:, 1])), 0.3)
        fig = plt.figure(figsize=(LARGEUR, LARGEUR / 3 * hauteur + 0.9))
        haut_panneaux = (LARGEUR / 3 * hauteur) / (LARGEUR / 3 * hauteur + 0.9)
        axes = [fig.add_axes([k / 3 + 0.005, 1 - haut_panneaux, 1 / 3 - 0.01, haut_panneaux * 0.97])
                for k in range(3)]
        for ax, m in zip(axes, MODELES):
            rang = t[f"rang_{fam}_{m}"] / n
            _dessiner_aretes(ax, positions, aretes, lw=0.5 if n <= 300 else 0.2)
            ordre = np.argsort(-rang)                       # les plus centraux par-dessus
            nuage = ax.scatter(positions[ordre, 0], positions[ordre, 1], c=rang[ordre], cmap="viridis",
                               vmin=0, vmax=1, s=s * 0.7, zorder=2, linewidths=0)
            _cadre_schema(ax, positions)
            ax.text(0.0, 1.0, m, transform=ax.transAxes, ha="left", va="top", fontsize=11, fontweight="bold")
        cadre_barre = fig.add_axes([0.2, 0.62 * (1 - haut_panneaux), 0.6, 0.16 * (1 - haut_panneaux)])
        barre = fig.colorbar(nuage, cax=cadre_barre, orientation="horizontal")
        barre.set_label("Rang normalisé (rang / N ; près de 0 = très central)")
        barre.set_ticks([0, 0.25, 0.5, 0.75, 1])
        fig.suptitle(f"{nom_court(nom)} : {LIBELLES[fam].lower()} selon T, F et K", x=0.02, y=1.0,
                     ha="left", va="bottom", fontsize=11)
        sorties += enregistrer(fig, dossier, f"{nom}_{fam}_TFK", pdf=False)

        ecart = t[f"ecart_FK_{fam}"] / n
        borne = max(np.max(np.abs(ecart)), 1e-9)
        fig, ax = plt.subplots(figsize=(LARGEUR, LARGEUR * 0.85))
        _dessiner_aretes(ax, positions, aretes)
        ordre = np.argsort(np.abs(ecart))
        nuage = ax.scatter(positions[ordre, 0], positions[ordre, 1], c=ecart[ordre], cmap="RdBu_r",
                           vmin=-borne, vmax=borne, s=s * 1.2, zorder=2, edgecolors="0.3",
                           linewidths=0.3 if n <= 300 else 0)
        for i in np.argsort(-np.abs(ecart), kind="stable")[:n_etiquettes]:
            if ecart[i] != 0:
                ax.annotate(str(int(t["noeud"][i])), positions[i], xytext=(4, 4), textcoords="offset points",
                            fontsize=10, bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none",
                                               "alpha": 0.8}, zorder=3)
        barre = fig.colorbar(nuage, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, aspect=40)
        barre.set_label("(rang F − rang K) / N ; > 0 : F classe le nœud moins central que K")
        barre.set_ticks([-borne, 0, borne], labels=[f"{-borne:.2f}", "0", f"{borne:.2f}"])
        _cadre_schema(ax, positions)
        ax.set_title(f"{nom_court(nom)} : {LIBELLES[fam].lower()}, désaccord entre F et K\n"
                     f"numéros : les {n_etiquettes} plus grands écarts", fontsize=11)
        sorties += enregistrer(fig, dossier, f"{nom}_{fam}_ecarts_FK", pdf=False)
    return sorties


def schema_local(nom: str, noeuds_choisis: list[int], source: int, puits: int, dossier_lot1: Path,
                 dossier: Path) -> tuple[list[str], list[dict]]:
    """
    Schéma local de quelques nœuds : réactances équivalentes x (pu) des arêtes
    qui les relient et flux DC de chaque arête pour 1 pu injecté en ``source``
    et retiré en ``puits``, calculés sur le réseau COMPLET. Le flux qui quitte la
    source par d'autres arêtes est indiqué à part. Rend aussi une table des
    arêtes et des longueurs des chemins à deux arêtes source -> puits.
    """
    noeuds = lire_csv(dossier_lot1 / f"{nom}_noeuds.csv")
    branches = lire_csv(dossier_lot1 / f"{nom}_branches.csv")
    g = graphe_depuis_tables(noeuds, branches)
    numero_vers_indice = {int(r["noeud"]): int(r["indice"]) for r in noeuds}
    manquants = [k for k in noeuds_choisis if k not in numero_vers_indice]
    if manquants or source not in noeuds_choisis or puits not in noeuds_choisis:
        raise ValueError(f"Schéma local : nœuds absents de {nom} ou source/puits hors de la liste ({manquants}).")
    idx = [numero_vers_indice[k] for k in noeuds_choisis]
    s, t = numero_vers_indice[source], numero_vers_indice[puits]
    f = flux_transfert(g, s, t)
    choisis = set(idx)
    lignes = []
    for e, (u, v) in enumerate(g.aretes.tolist()):
        if u in choisis and v in choisis:
            flux = f[e]
            a, b = (u, v) if flux >= 0 else (v, u)
            lignes.append({"de": int(noeuds[a]["noeud"]), "vers": int(noeuds[b]["noeud"]),
                           "x_equivalente_pu": float(g.reactances[e]), "flux_pu": float(abs(flux))})
    sortant_ailleurs = sum(abs(f[e]) for e, (u, v) in enumerate(g.aretes.tolist())
                           if (u == s) != (v == s) and not ({u, v} <= choisis))
    x_de = {tuple(sorted((l["de"], l["vers"]))): l["x_equivalente_pu"] for l in lignes}
    chemins = []
    for m in noeuds_choisis:
        if m in (source, puits):
            continue
        a, b = tuple(sorted((source, m))), tuple(sorted((m, puits)))
        if a in x_de and b in x_de:
            chemins.append({"chemin": f"{source}-{m}-{puits}", "longueur_F_pu": x_de[a] + x_de[b]})

    # Disposition : source à gauche, puits à droite, intermédiaires répartis entre les deux.
    autres = [k for k in noeuds_choisis if k not in (source, puits)]
    pos = {source: (0.0, 0.0), puits: (1.0, 0.0)}
    for j, k in enumerate(autres):
        pos[k] = (0.5, 0.5 - 1.0 * j / (len(autres) - 1)) if len(autres) > 1 else (0.5, 0.5)
    fig, ax = plt.subplots(figsize=(LARGEUR, 4.6))
    for l in lignes:
        (x0, y0), (x1, y1) = pos[l["de"]], pos[l["vers"]]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": COULEURS["K"], "lw": 1 + 6 * l["flux_pu"],
                                "shrinkA": 14, "shrinkB": 14})
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(xm, ym + (0.17 if ym >= 0 else -0.17), f"x = {l['x_equivalente_pu']:.4f} pu\n"
                f"f = {l['flux_pu']:.3f} pu", ha="center", va="center", fontsize=10,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "0.8"})
    for k, (x, y) in pos.items():
        ax.scatter(x, y, s=500, color="white", edgecolors="black", zorder=3)
        ax.text(x, y, str(k), ha="center", va="center", fontsize=11, zorder=4)
    ax.annotate(f"autres branches de {source} :\nf = {sortant_ailleurs:.3f} pu au total", (0, 0),
                xytext=(-0.12, -0.95), ha="left", va="top", fontsize=10, color="#6B6B6B",
                arrowprops={"arrowstyle": "<-", "color": "#6B6B6B", "ls": "--", "shrinkB": 14})
    texte = "Longueurs F des chemins :\n" + "\n".join(f"{c['chemin']} : {c['longueur_F_pu']:.4f} pu"
                                                       for c in chemins)
    ax.text(1.12, -0.95, texte, ha="right", va="top", fontsize=10)
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-1.35, 0.75)
    ax.axis("off")
    ax.set_title(f"{nom_court(nom)} : transfert unitaire de {source} vers {puits}\n"
                 "(flux DC calculés sur le réseau complet ; épaisseur proportionnelle au flux)", fontsize=11)
    sorties = enregistrer(fig, dossier, f"schema_local_{nom}_{source}_{puits}")
    return sorties, lignes + [{"de": c["chemin"], "vers": "", "x_equivalente_pu": c["longueur_F_pu"],
                               "flux_pu": float("nan")} for c in chemins]


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------


def analyser(run_id: str, lot1: str, nominaux: list[str], perturbations: list[str], dossier_data: Path,
             dossier_figures: Path, cas: list[str] | None = None, schemas: bool = True,
             schema_local_spec: str | None = SCHEMA_LOCAL_DEFAUT, variantes: str | None = VARIANTES_DEFAUT,
             graine_disposition: int = 0, bavard: bool = False) -> dict:
    """Consolide les runs, écrit tableaux et figures ; rend metadata.json."""
    dossier_lot1 = dossier_data / "13_reseaux_matpower" / "runs" / lot1
    if not dossier_lot1.is_dir():
        raise FileNotFoundError(f"Run du lot 1 introuvable : {dossier_lot1}")
    runs_nominaux = [dossier_data / "14_centralites_noeuds" / "runs" / r for r in nominaux]
    runs_pert = [dossier_data / "15_robustesse_centralites" / "runs" / r for r in perturbations]
    for run in runs_nominaux + runs_pert:
        if not run.is_dir():
            raise FileNotFoundError(f"Run introuvable : {run}")
    cas_vers_run = charger_nominaux(dossier_lot1, runs_nominaux)
    if cas is None:
        cas = list(cas_vers_run)
    absents = [c for c in cas if c not in cas_vers_run]
    if absents:
        raise ValueError(f"Cas absents des runs nominaux : {absents}")
    perturbes, params_pert = charger_robustesse(dossier_lot1, runs_pert)

    sortie = dossier_data / "16_synthese_centralites" / "runs" / run_id
    figures = dossier_figures / "16_synthese_centralites" / "runs" / run_id
    if sortie.exists() or figures.exists():
        raise FileExistsError(f"Le run '{run_id}' existe déjà ; choisir un autre --run-id.")

    structure = sorted((ligne_structure(c, dossier_lot1) for c in cas), key=lambda s: (s["n_noeuds"], s["cas"]))
    noms = [s["cas"] for s in structure]
    tables = {nom: table_centralites(cas_vers_run[nom], nom) for nom in noms}
    correlations, controles, durees = [], [], []
    for nom in noms:
        run = cas_vers_run[nom]
        correlations += [l | {"run": run.name} for l in lire_csv(run / "correlations.csv") if l["cas"] == nom]
        c1 = json.loads((run / "controles.json").read_text(encoding="utf-8")).get(nom, {})
        c3 = {}
        if (run / "controles_lot3.json").is_file():
            c3 = json.loads((run / "controles_lot3.json").read_text(encoding="utf-8")).get(nom, {})
        controles.append({"cas": nom, **c1, **{k: c3.get(k, float("nan")) for k in
                                                ("moore_penrose_residu_relatif", "reference_ecart_relatif_max")}})
        d = {}
        if (run / "durees.json").is_file():
            d = json.loads((run / "durees.json").read_text(encoding="utf-8")).get(nom, {})
        meta_run = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        durees.append({"cas": nom, "run": run.name, "n_noeuds": len(tables[nom]["indice"]),
                       "methode_courant": meta_run["conventions"].get("methode_courant", "paires"),
                       **{k: d.get(k, float("nan")) for k in ("secondes_T", "secondes_F_et_K",
                                                               "secondes_controles")}})
    ecarts = [l for nom in noms for l in lignes_ecarts(nom, tables[nom])]
    nulles = [l for nom in noms for l in lignes_nulles(nom, tables[nom])]
    top = [l for nom in noms for l in lignes_top(nom, tables[nom])]
    robustesse = lignes_robustesse(correlations, [l for l in perturbes if l["cas"] in noms])
    ligne_variantes = None
    if variantes:
        a, b = variantes.split(":")
        if a in noms and b in noms:
            ligne_variantes = comparer_variantes(a, b, dossier_lot1)

    # Tout est lu et vérifié : on peut écrire.
    sortie.mkdir(parents=True)
    figures.mkdir(parents=True)
    for nom_fichier, lignes in (("synthese_structure.csv", structure), ("synthese_correlations.csv", correlations),
                                ("synthese_ecarts.csv", ecarts), ("synthese_nulles.csv", nulles),
                                ("synthese_top_ecarts.csv", top), ("synthese_robustesse.csv", robustesse),
                                ("synthese_controles.csv", controles), ("synthese_durees.csv", durees)):
        ecrire_csv(sortie / nom_fichier, lignes)
    if ligne_variantes:
        ecrire_csv(sortie / "variantes.csv", [ligne_variantes])

    style()
    images = []
    images += fig01_degres(noms, dossier_lot1, figures)
    images += fig02_structure(structure, figures)
    images += fig_correlations(noms, correlations, "proximite", figures, "fig03_correlations_proximite")
    images += fig_correlations(noms, correlations, "intermediarite", figures, "fig04_correlations_intermediarite")
    images += fig05_delta_rho(noms, correlations, figures)
    images += fig06_g(noms, correlations, figures)
    for nom in noms:
        images += fig07_rangs(nom, tables[nom], figures)
    for fam in FAMILLES:
        images += fig08_ecarts(noms, tables, fam, figures)
        for metrique in ("delta_rho", "rho_FK"):
            images += fig09_proprietes(structure, correlations, fam, metrique, figures)
    images += fig10_robustesse(noms, robustesse, figures)
    images += fig11_nulles(noms, nulles, figures)

    if schemas:
        (sortie / "positions").mkdir()
        (figures / "schemas").mkdir()
        for nom in noms:
            if bavard:
                print(f"Schémas : {nom} ...", flush=True)
            aretes = aretes_simples(lire_csv(dossier_lot1 / f"{nom}_branches.csv"))
            positions = disposition_reseau(len(tables[nom]["indice"]), aretes, graine=graine_disposition)
            ecrire_csv(sortie / "positions" / f"{nom}.csv",
                       [{"indice": i, "noeud": int(tables[nom]["noeud"][i]), "x": float(p[0]), "y": float(p[1])}
                        for i, p in enumerate(positions)])
            images += schemas_reseau(nom, tables[nom], aretes, positions, figures / "schemas")
    table_locale = None
    if schema_local_spec:
        nom_l, liste, src, dst = schema_local_spec.split(":")
        if nom_l in noms:
            sorties_l, table_locale = schema_local(nom_l, [int(k) for k in liste.split(",")], int(src), int(dst),
                                                   dossier_lot1, figures)
            images += sorties_l
            ecrire_csv(sortie / f"schema_local_{nom_l}_{src}_{dst}.csv", table_locale)

    metadata = {
        "script": "16_synthese_centralites.py", "version_script": SCRIPT_VERSION, "run_id": run_id,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lot1": str(dossier_lot1), "runs_nominaux": {nom: cas_vers_run[nom].name for nom in noms},
        "runs_perturbations": [r.name for r in runs_pert], "parametres_perturbations": params_pert,
        "cas": noms, "codes": {nom: code(nom) for nom in noms},
        "schemas": schemas, "graine_disposition": graine_disposition,
        "disposition": "majorisation de la contrainte (SMACOF), distances topologiques, sans géographie",
        "schema_local": schema_local_spec if table_locale is not None else None,
        "variantes": variantes if ligne_variantes else None,
        "remarques": ["Aucune centralité n'est recalculée : tout vient des runs 14 et 15.",
                      "Figure 9 exploratoire : aucune régression ni valeur p."],
        "sorties_figures": images,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    (sortie / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--run-id", required=True, help="nom du run de synthèse (dossier de sortie)")
    parser.add_argument("--lot1", required=True, help="run-id du lot 1 (13_reseaux_matpower)")
    parser.add_argument("--nominal", nargs="+", required=True, help="run-id du ou des runs du script 14")
    parser.add_argument("--robustesse", nargs="*", default=[], help="run-id du ou des runs du script 15")
    parser.add_argument("--cas", nargs="+", help="sous-ensemble de cas (défaut : tous ceux des runs nominaux)")
    parser.add_argument("--sans-schemas", action="store_true", help="ne pas dessiner les schémas des réseaux")
    parser.add_argument("--schema-local", default=SCHEMA_LOCAL_DEFAUT,
                        help="cas:n1,n2,...:source:puits (défaut : %(default)s ; 'aucun' pour l'omettre)")
    parser.add_argument("--variantes", default=VARIANTES_DEFAUT,
                        help="casA:casB à comparer (défaut : %(default)s ; 'aucun' pour l'omettre)")
    parser.add_argument("--graine-disposition", type=int, default=0, help="graine des schémas (défaut 0)")
    args = parser.parse_args(argv)
    try:
        meta = analyser(args.run_id, args.lot1, args.nominal, args.robustesse, DOSSIER_DATA, DOSSIER_FIGURES,
                        args.cas, not args.sans_schemas,
                        None if args.schema_local == "aucun" else args.schema_local,
                        None if args.variantes == "aucun" else args.variantes,
                        args.graine_disposition, bavard=True)
    except (FileExistsError, FileNotFoundError, ValueError) as erreur:
        print(erreur, file=sys.stderr)
        return 1
    print(f"{len(meta['cas'])} réseaux, {len(meta['sorties_figures'])} fichiers de figures.")
    print(f"Tableaux : {DOSSIER_DATA / '16_synthese_centralites' / 'runs' / args.run_id}")
    print(f"Figures  : {DOSSIER_FIGURES / '16_synthese_centralites' / 'runs' / args.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
