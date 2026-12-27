"""
Lot 2 de l'option B : six centralités nodales et premières comparaisons.

Lit les tables écrites par ``13_reseaux_matpower.py`` (lot 1), construit pour
chaque réseau le graphe électrique avec les conventions fixées le 17 décembre,
calcule les six centralités (proximité et intermédiarité en T, F, K), vérifie
les contrôles physiques, puis compare les classements.

Conventions (fixées AVANT les calculs, voir issue #17) :

- branches en service seulement ; tous les nœuds sont conservés ;
- réactances en pu ; tau = 1 quand le rapport MATPOWER vaut 0 ;
- longueur élémentaire d'une branche x * tau, susceptance b = 1 / (x * tau),
  comme ``makeBdc`` de MATPOWER ; le script refuse un déphasage non nul ;
- T : graphe simple non pondéré ; F et K : branches parallèles fusionnées par
  b_eq = somme(b_e), x_eq = 1 / b_eq. F est donc une adaptation en pu de
  Forsberg et al. (2023), qui utilisent des ohms ;
- proximité (N - 1) / somme des distances ; intermédiarité sur les paires non
  ordonnées, extrémités exclues, ex æquo partagés, divisée par (N-1)(N-2)/2 ;
  en K, demi-somme des |flux| incidents pour chaque transfert unitaire ;
- rangs décroissants, rang moyen des ex æquo ; Spearman ; Delta rho et g.

Option ``--perturbations N`` (désactivée par défaut) : solidité du signe de
Delta rho. On refait N fois le calcul en multipliant chaque réactance
élémentaire par un facteur tiré uniformément dans [1 - a, 1 + a] (a =
``--amplitude``, 0,1 par défaut ; graine ``--graine``). Ces valeurs sont une
PROPOSITION de la feuille de route, pas encore adoptée. Sortie : robustesse.csv.

Analyse de sensibilité : les mêmes corrélations en excluant du CLASSEMENT les
nœuds de degré 1 (ils restent dans le réseau pour tous les calculs). Leur
intermédiarité est nulle dans les trois versions et gonflerait l'accord.

Sorties (un run n'en écrase jamais un autre) :

    data/14_centralites_noeuds/runs/<run-id>/
        <cas>_centralites.csv   six centralités, rangs et écarts de rang par nœud
        correlations.csv        rho(T,F), rho(T,K), rho(F,K), Delta rho, g
        robustesse.csv          (si --perturbations) signe de Delta rho sous bruit
        top_ecarts.csv          les 10 plus grands écarts de rang |F - K|
        ecarts_cycles.csv       écarts |F - K| selon l'appartenance à un cycle
        controles.json          Thomson, identité DC, conservation des flux
        metadata.json           entrées (SHA-256), conventions, versions
    figures/14_centralites_noeuds/runs/<run-id>/
        correlations.png/.pdf, rangs_F_K_proximite.png/.pdf,
        rangs_F_K_intermediarite.png/.pdf, ecarts_cycles.png/.pdf

Usage (PowerShell), depuis la racine du dépôt :

    python scripts\\14_centralites_noeuds.py --run-id lot2 --lot1 lot1

Durée : moins d'une minute pour les trois réseaux.

Lot 3 (version 1.1.0), options qui ne changent rien par défaut :

- ``--methode-courant tri`` : intermédiarité K par la formulation de Brandes
  et Fleischer, mathématiquement équivalente à la méthode par paires (défaut)
  et beaucoup plus rapide sur ACTIVSg500 et ACTIVSg2000 ;
- ``--sans-figures`` : n'écrit pas les quatre figures du lot 2, peu lisibles
  au-delà de trois réseaux (les figures du lot 3 viennent du script 16).

Sorties ajoutées au lot 3 (les sorties du lot 2 sont inchangées) :

        nulles.csv              par cas et par centralité : valeurs nulles,
                                nulles hors feuilles, ex æquo
        controles_lot3.json     pseudo-inverse (Moore-Penrose) et indépendance
                                au nœud de référence, par réseau
        durees.json             durées de calcul par réseau (à titre indicatif)

Les perturbations longues, avec sauvegarde et reprise, passent par le script 15.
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

import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cascade_entropy.centralites_noeuds import (  # noqa: E402
    METHODES_COURANT,
    GrapheElectrique,
    calculer_centralites,
    centralites_ponderees,
    centralites_topologiques,
    comparaison,
    distances,
    flux_transfert,
    fusionner_branches,
    incidence,
    laplacien_pondere,
    pseudo_inverse_laplacien,
    rangs,
    valeurs_nettoyees,
)
from cascade_entropy.chemins import DOSSIER_DATA, DOSSIER_FIGURES  # noqa: E402
from cascade_entropy.reseaux_matpower import noeuds_dans_un_cycle, ponts_graphe_simple  # noqa: E402

SCRIPT_VERSION = "1.1.0"
CAS_PAR_DEFAUT = ("case39", "case118", "case_ACTIVSg200")
NOMS_COURTS = {"case39": "IEEE 39", "case118": "IEEE 118", "case_ACTIVSg200": "ACTIVSg200"}
FAMILLES = ("proximite", "intermediarite")
LIBELLES = {"proximite": "Proximité", "intermediarite": "Intermédiarité"}
N_TOP = 10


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


def graphe_depuis_tables(noeuds: list[dict], branches: list[dict],
                         facteurs: np.ndarray | None = None) -> tuple[GrapheElectrique, np.ndarray]:
    """
    Construit le graphe électrique d'un cas à partir des tables du lot 1.

    Rend aussi les numéros MATPOWER des nœuds, dans l'ordre des indices
    internes. Refuse un déphasage non nul : il exigerait un traitement des
    injections que ce lot ne fait pas. ``facteurs`` (optionnel) multiplie la
    réactance élémentaire de chaque branche en service, AVANT la fusion des
    parallèles : il sert seulement au test de solidité.
    """
    n = len(noeuds)
    if [int(r["indice"]) for r in noeuds] != list(range(n)):
        raise ValueError("La table des nœuds doit lister les indices 0..n-1 dans l'ordre.")
    actives = [r for r in branches if int(r["en_service"]) == 1]
    if any(float(r["dephasage_deg"]) != 0 for r in actives):
        raise ValueError("Déphasage non nul : hors des conventions de ce lot.")
    extremites = [[int(r["indice_a"]), int(r["indice_b"])] for r in actives]
    x_elementaire = np.array([float(r["x_pu"]) * (float(r["rapport"]) or 1.0) for r in actives])
    if facteurs is not None:
        if facteurs.shape != x_elementaire.shape:
            raise ValueError("Un facteur par branche en service est requis.")
        x_elementaire = x_elementaire * facteurs
    g = fusionner_branches(n, extremites, x_elementaire)
    return g, np.array([int(r["noeud"]) for r in noeuds])


def controles(g: GrapheElectrique) -> dict:
    """
    Contrôles physiques sur le réseau réel, rapportés dans controles.json.

    - Thomson : R_ij <= d^F_ij pour toutes les paires (plus grand dépassement) ;
    - identité DC : pour 1 pu de s à t, theta_s - theta_t = R_st, et l'énergie
      somme_e x_e f_e^2 vaut aussi R_st (plus grands écarts sur 200 paires) ;
    - conservation : A^T f = e_s - e_t à chaque nœud (plus grand résidu).
    """
    d = distances(g)
    n = g.n_noeuds
    depassement = float(np.max(d["K"] - d["F"]))
    plus = pseudo_inverse_laplacien(g)
    a = incidence(g)
    rng = np.random.default_rng(0)
    ecart_theta = ecart_energie = residu = 0.0
    for _ in range(200):
        s, t = rng.choice(n, size=2, replace=False)
        f = flux_transfert(g, s, t, plus)
        theta = plus[:, s] - plus[:, t]
        r = d["K"][s, t]
        ecart_theta = max(ecart_theta, abs(theta[s] - theta[t] - r) / r)
        ecart_energie = max(ecart_energie, abs(np.sum(g.reactances * f ** 2) - r) / r)
        injection = np.zeros(n)
        injection[s], injection[t] = 1.0, -1.0
        residu = max(residu, float(np.max(np.abs(a.T @ f - injection))))
    return {"thomson_max_R_moins_dF_pu": depassement, "thomson_respecte": depassement <= 1e-12,
            "identite_dc_ecart_relatif_max": float(ecart_theta),
            "energie_ecart_relatif_max": float(ecart_energie),
            "conservation_residu_max": residu}


def controles_lot3(g: GrapheElectrique, n_paires: int = 50) -> dict:
    """
    Deux contrôles numériques ajoutés au lot 3, rapportés par réseau.

    - Moore-Penrose : résidu relatif max |L L+ L - L| / max |L| ;
    - nœud de référence : on fixe theta_r = 0 au nœud r = 0, on résout le
      système réduit pour un transfert unitaire s -> t, et l'on compare la
      différence d'angles theta_s - theta_t à celle obtenue avec L+ (plus grand
      écart relatif sur ``n_paires`` paires tirées avec la graine 0). Les flux
      ne doivent pas dépendre du choix de la référence.
    """
    lap = laplacien_pondere(g)
    plus = pseudo_inverse_laplacien(g)
    residu = float(np.max(np.abs(lap @ plus @ lap - lap)) / np.max(np.abs(lap)))
    n = g.n_noeuds
    reduit = lap[1:, 1:]
    rng = np.random.default_rng(0)
    ecart = 0.0
    for _ in range(n_paires):
        s, t = rng.choice(n, size=2, replace=False)
        p = np.zeros(n)
        p[s], p[t] = 1.0, -1.0
        theta = np.concatenate([[0.0], np.linalg.solve(reduit, p[1:])])
        attendu = (plus[:, s] - plus[:, t])
        ecart = max(ecart, abs((theta[s] - theta[t]) - (attendu[s] - attendu[t])) / (attendu[s] - attendu[t]))
    return {"moore_penrose_residu_relatif": residu, "reference_ecart_relatif_max": float(ecart)}


def nulles_et_ex_aequo(nom: str, c: dict, degre: np.ndarray) -> list[dict]:
    """
    Pour chaque centralité : nombre de valeurs nulles (après nettoyage de
    l'arrondi, comme pour les rangs), nulles parmi les nœuds de degré > 1, et
    nombre d'ex æquo (nœuds moins valeurs distinctes).
    """
    lignes = []
    feuille = degre == 1
    for k, v in c.items():
        propre = valeurs_nettoyees(v)
        nul = propre == 0
        lignes.append({"cas": nom, "centralite": k, "n_noeuds": len(v), "n_feuilles": int(feuille.sum()),
                       "n_nulles": int(nul.sum()), "n_nulles_hors_feuilles": int((nul & ~feuille).sum()),
                       "n_ex_aequo": int(len(v) - len(np.unique(propre)))})
    return lignes


def analyser_cas(nom: str, dossier_lot1: Path, methode_courant: str = "paires",
                 bavard: bool = False) -> dict:
    """Centralités, rangs, écarts et corrélations d'un cas."""
    noeuds = lire_csv(dossier_lot1 / f"{nom}_noeuds.csv")
    branches = lire_csv(dossier_lot1 / f"{nom}_branches.csv")
    g, numeros = graphe_depuis_tables(noeuds, branches)
    if bavard:
        print(f"{nom} : {g.n_noeuds} nœuds, {len(g.aretes)} arêtes ...", flush=True)
    t0 = time.perf_counter()
    t = centralites_topologiques(g)
    t1 = time.perf_counter()
    fk = centralites_ponderees(g, methode_courant)
    t2 = time.perf_counter()
    # Même ordre de colonnes que calculer_centralites (lot 2).
    c = {k: (t | fk)[k] for k in ("proximite_T", "proximite_F", "proximite_K",
                                   "intermediarite_T", "intermediarite_F", "intermediarite_K")}
    degre = np.bincount(g.aretes.ravel(), minlength=g.n_noeuds)
    cycle = noeuds_dans_un_cycle(g.n_noeuds, g.aretes, ponts_graphe_simple(g.n_noeuds, g.aretes))

    table = []
    rangs_par = {k: rangs(v) for k, v in c.items()}
    for i in range(g.n_noeuds):
        ligne = {"indice": i, "noeud": int(numeros[i]), "degre": int(degre[i]), "dans_un_cycle": int(cycle[i])}
        for k, v in c.items():
            ligne[k] = float(v[i])
        for k in c:
            ligne[f"rang_{k}"] = float(rangs_par[k][i])
        for fam in FAMILLES:
            ligne[f"ecart_TK_{fam}"] = rangs_par[f"{fam}_T"][i] - rangs_par[f"{fam}_K"][i]
            ligne[f"ecart_FK_{fam}"] = rangs_par[f"{fam}_F"][i] - rangs_par[f"{fam}_K"][i]
        table.append(ligne)

    correlations = []
    for fam in FAMILLES:
        for ensemble, masque in (("tous", np.ones(g.n_noeuds, dtype=bool)), ("sans_degre_1", degre > 1)):
            comp = comparaison(c[f"{fam}_T"][masque], c[f"{fam}_F"][masque], c[f"{fam}_K"][masque])
            correlations.append({"cas": nom, "famille": fam, "ensemble": ensemble,
                                 "n_noeuds_classes": int(masque.sum()), **comp})
    t3 = time.perf_counter()
    ctrl = controles(g)
    ctrl3 = controles_lot3(g)
    t4 = time.perf_counter()
    durees = {"n_noeuds": g.n_noeuds, "n_aretes": int(len(g.aretes)), "methode_courant": methode_courant,
              "secondes_T": t1 - t0, "secondes_F_et_K": t2 - t1, "secondes_controles": t4 - t3}
    if bavard:
        print(f"   centralités T {t1 - t0:.1f} s, F et K {t2 - t1:.1f} s, contrôles {t4 - t3:.1f} s", flush=True)
    return {"nom": nom, "graphe": g, "table": table, "correlations": correlations,
            "cycle": cycle, "degre": degre, "controles": ctrl, "controles_lot3": ctrl3,
            "nulles": nulles_et_ex_aequo(nom, c, degre), "durees": durees}


def robustesse(nom: str, dossier_lot1: Path, n_tirages: int, amplitude: float, graine: int,
               methode_courant: str = "paires") -> list[dict]:
    """
    Signe de Delta rho quand chaque réactance est perturbée de +/- amplitude.

    Rend, pour chaque famille : la fraction des tirages où Delta rho > 0 et
    où Delta rho < 0, la médiane et l'intervalle central à 95 % des tirages.
    Une seule graine pour tout le cas : le même tirage sert aux deux familles.
    """
    if n_tirages < 1 or not 0 < amplitude < 1:
        raise ValueError("Il faut au moins un tirage et une amplitude dans ]0, 1[.")
    noeuds = lire_csv(dossier_lot1 / f"{nom}_noeuds.csv")
    branches = lire_csv(dossier_lot1 / f"{nom}_branches.csv")
    m = sum(int(r["en_service"]) == 1 for r in branches)
    rng = np.random.default_rng(graine)
    deltas = {fam: [] for fam in FAMILLES}
    for _ in range(n_tirages):
        g, _ = graphe_depuis_tables(noeuds, branches, rng.uniform(1 - amplitude, 1 + amplitude, m))
        c = calculer_centralites(g, methode_courant).comme_dict()
        for fam in FAMILLES:
            deltas[fam].append(comparaison(c[f"{fam}_T"], c[f"{fam}_F"], c[f"{fam}_K"])["delta_rho"])
    lignes = []
    for fam in FAMILLES:
        d = np.array(deltas[fam])
        lignes.append({"cas": nom, "famille": fam, "tirages": n_tirages, "amplitude": amplitude,
                       "graine": graine, "fraction_delta_positif": float(np.mean(d > 0)),
                       "fraction_delta_negatif": float(np.mean(d < 0)), "delta_median": float(np.median(d)),
                       "delta_p2_5": float(np.percentile(d, 2.5)), "delta_p97_5": float(np.percentile(d, 97.5))})
    return lignes


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _enregistrer(fig, dossier: Path, nom: str) -> list[str]:
    sorties = []
    for extension in ("png", "pdf"):
        chemin = dossier / f"{nom}.{extension}"
        fig.savefig(chemin, dpi=200)
        sorties.append(str(chemin))
    plt.close(fig)
    return sorties


def figure_correlations(resultats: list[dict], dossier: Path) -> list[str]:
    """
    rho(T,K) et rho(F,K) par réseau, pour les deux familles.

    Une flèche va de rho(T,K) à rho(F,K) : elle monte si F rapproche le
    classement de K (Delta rho > 0). Symboles pleins : tous les nœuds ; vides :
    nœuds de degré 1 exclus du classement.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True)
    for ax, fam in zip(axes, FAMILLES):
        for i, res in enumerate(resultats):
            for decalage, ensemble, plein in ((-0.12, "tous", True), (0.12, "sans_degre_1", False)):
                ligne = next(r for r in res["correlations"] if r["famille"] == fam and r["ensemble"] == ensemble)
                x = i + decalage
                face_t = "tab:gray" if plein else "white"
                face_f = "tab:blue" if plein else "white"
                ax.annotate("", xy=(x, ligne["rho_FK"]), xytext=(x, ligne["rho_TK"]),
                            arrowprops={"arrowstyle": "->", "color": "0.4", "lw": 1.2})
                ax.plot(x, ligne["rho_TK"], "o", ms=8, mec="tab:gray", mfc=face_t)
                ax.plot(x, ligne["rho_FK"], "s", ms=8, mec="tab:blue", mfc=face_f)
        ax.set_xticks(range(len(resultats)), [NOMS_COURTS.get(r["nom"], r["nom"]) for r in resultats], fontsize=10)
        ax.set_title(LIBELLES[fam], fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Corrélation de Spearman avec K", fontsize=11)
    reperes = [plt.Line2D([], [], marker="o", ls="", ms=8, mec="tab:gray", mfc="tab:gray", label="T contre K"),
               plt.Line2D([], [], marker="s", ls="", ms=8, mec="tab:blue", mfc="tab:blue", label="F contre K"),
               plt.Line2D([], [], marker="s", ls="", ms=8, mec="tab:blue", mfc="white",
                          label="sans les nœuds de degré 1")]
    axes[1].legend(handles=reperes, fontsize=9, loc="lower right")
    fig.tight_layout()
    return _enregistrer(fig, dossier, "correlations")


def figure_rangs(resultats: list[dict], famille: str, dossier: Path) -> list[str]:
    """Rang F contre rang K, un panneau par réseau, diagonale d'accord parfait."""
    fig, axes = plt.subplots(1, len(resultats), figsize=(4.0 * len(resultats), 4.0))
    for ax, res in zip(np.atleast_1d(axes), resultats):
        rk = np.array([l[f"rang_{famille}_K"] for l in res["table"]])
        rf = np.array([l[f"rang_{famille}_F"] for l in res["table"]])
        n = len(rk)
        cycle = res["cycle"]
        ax.plot([1, n], [1, n], color="0.5", lw=1, ls="--")
        ax.scatter(rk[cycle], rf[cycle], s=14, color="tab:blue", label="dans un cycle")
        ax.scatter(rk[~cycle], rf[~cycle], s=14, color="tab:orange", marker="^", label="hors cycle")
        rho = next(r for r in res["correlations"] if r["famille"] == famille and r["ensemble"] == "tous")["rho_FK"]
        ax.set_title(f"{NOMS_COURTS.get(res['nom'], res['nom'])}  (rho = {rho:.3f})", fontsize=11)
        ax.set_xlabel(f"Rang K ({LIBELLES[famille].lower()})", fontsize=10)
        ax.set_ylabel(f"Rang F ({LIBELLES[famille].lower()})", fontsize=10)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    return _enregistrer(fig, dossier, f"rangs_F_K_{famille}")


def figure_ecarts_cycles(resultats: list[dict], dossier: Path) -> list[str]:
    """
    Écart de rang |F - K| divisé par N, selon l'appartenance à un cycle.

    Une boîte par réseau et par groupe ; les points individuels sont superposés.
    La division par N rend les trois réseaux comparables.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True)
    rng = np.random.default_rng(0)
    for ax, fam in zip(axes, FAMILLES):
        positions, donnees, couleurs = [], [], []
        for i, res in enumerate(resultats):
            ecart = np.abs([l[f"ecart_FK_{fam}"] for l in res["table"]]) / len(res["table"])
            for decalage, masque, couleur in ((-0.18, res["cycle"], "tab:blue"), (0.18, ~res["cycle"], "tab:orange")):
                positions.append(i + decalage)
                donnees.append(ecart[masque])
                couleurs.append(couleur)
        boites = ax.boxplot(donnees, positions=positions, widths=0.3, showfliers=False, patch_artist=True,
                            medianprops={"color": "black"})
        for boite, couleur in zip(boites["boxes"], couleurs):
            boite.set(facecolor="white", edgecolor=couleur)
        for p, d, couleur in zip(positions, donnees, couleurs):
            ax.scatter(p + rng.uniform(-0.08, 0.08, len(d)), d, s=6, color=couleur, alpha=0.6)
        ax.set_xticks(range(len(resultats)), [NOMS_COURTS.get(r["nom"], r["nom"]) for r in resultats], fontsize=10)
        ax.set_title(LIBELLES[fam], fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("|rang F - rang K| / N", fontsize=11)
    reperes = [plt.Line2D([], [], marker="s", ls="", color="tab:blue", label="dans un cycle"),
               plt.Line2D([], [], marker="s", ls="", color="tab:orange", label="hors cycle")]
    axes[1].legend(handles=reperes, fontsize=9)
    fig.tight_layout()
    return _enregistrer(fig, dossier, "ecarts_cycles")


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------


def analyser(noms: list[str], dossier_lot1: Path, run_id: str, dossier_data: Path,
             dossier_figures: Path, perturbations: int = 0, amplitude: float = 0.1,
             graine: int = 0, methode_courant: str = "paires", figures_lot2: bool = True,
             bavard: bool = False) -> dict:
    """Analyse tous les cas, puis écrit tables, figures et métadonnées. Rend metadata."""
    if methode_courant not in METHODES_COURANT:
        raise ValueError(f"methode_courant doit valoir l'une de {METHODES_COURANT}.")
    if len(set(noms)) != len(noms):
        raise ValueError("Un cas est demandé deux fois.")
    sortie = dossier_data / "14_centralites_noeuds" / "runs" / run_id
    figures = dossier_figures / "14_centralites_noeuds" / "runs" / run_id
    if sortie.exists() or figures.exists():
        raise FileExistsError(f"Le run '{run_id}' existe déjà ; choisir un autre --run-id.")
    resultats = [analyser_cas(nom, dossier_lot1, methode_courant, bavard)
                 for nom in noms]   # tout calculer avant d'écrire
    solidite = [l for nom in noms
                for l in robustesse(nom, dossier_lot1, perturbations, amplitude, graine, methode_courant)] \
        if perturbations else []

    sortie.mkdir(parents=True)
    figures.mkdir(parents=True)
    correlations, top, cycles_lignes = [], [], []
    for res in resultats:
        ecrire_csv(sortie / f"{res['nom']}_centralites.csv", res["table"])
        correlations += res["correlations"]
        for fam in FAMILLES:
            tries = sorted(res["table"], key=lambda l: -abs(l[f"ecart_FK_{fam}"]))[:N_TOP]
            for l in tries:
                top.append({"cas": res["nom"], "famille": fam, "noeud": l["noeud"], "degre": l["degre"],
                            "dans_un_cycle": l["dans_un_cycle"], "rang_T": l[f"rang_{fam}_T"],
                            "rang_F": l[f"rang_{fam}_F"], "rang_K": l[f"rang_{fam}_K"],
                            "ecart_FK": l[f"ecart_FK_{fam}"]})
            ecart = np.abs([l[f"ecart_FK_{fam}"] for l in res["table"]])
            for groupe, masque in (("dans_un_cycle", res["cycle"]), ("hors_cycle", ~res["cycle"])):
                cycles_lignes.append({
                    "cas": res["nom"], "famille": fam, "groupe": groupe, "n_noeuds": int(masque.sum()),
                    "ecart_FK_abs_moyen": float(ecart[masque].mean()) if masque.any() else float("nan"),
                    "ecart_FK_abs_median": float(np.median(ecart[masque])) if masque.any() else float("nan"),
                    "fraction_ecart_nul": float(np.mean(ecart[masque] == 0)) if masque.any() else float("nan"),
                })
    ecrire_csv(sortie / "correlations.csv", correlations)
    ecrire_csv(sortie / "top_ecarts.csv", top)
    ecrire_csv(sortie / "ecarts_cycles.csv", cycles_lignes)
    if solidite:
        ecrire_csv(sortie / "robustesse.csv", solidite)
    (sortie / "controles.json").write_text(
        json.dumps({r["nom"]: r["controles"] for r in resultats}, indent=2), encoding="utf-8")
    ecrire_csv(sortie / "nulles.csv", [l for r in resultats for l in r["nulles"]])
    (sortie / "controles_lot3.json").write_text(
        json.dumps({r["nom"]: r["controles_lot3"] for r in resultats}, indent=2), encoding="utf-8")
    (sortie / "durees.json").write_text(
        json.dumps({r["nom"]: r["durees"] for r in resultats}, indent=2), encoding="utf-8")

    images = []
    if figures_lot2:
        images += figure_correlations(resultats, figures)
        for fam in FAMILLES:
            images += figure_rangs(resultats, fam, figures)
        images += figure_ecarts_cycles(resultats, figures)

    entrees = []
    for nom in noms:
        for suffixe in ("noeuds", "branches"):
            chemin = dossier_lot1 / f"{nom}_{suffixe}.csv"
            entrees.append({"fichier": str(chemin), "sha256": sha256(chemin)})
    metadata = {
        "script": "14_centralites_noeuds.py", "version_script": SCRIPT_VERSION, "run_id": run_id,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lot1": str(dossier_lot1), "entrees": entrees, "cas": noms,
        "conventions": {
            "branches": "en service seulement ; tous les nœuds conservés",
            "unites": "pu (F est une adaptation en pu de Forsberg et al., 2023, qui utilisent des ohms)",
            "transformateurs": "longueur x*tau, susceptance 1/(x*tau), tau=1 si rapport=0 (makeBdc)",
            "paralleles": "fusion b_eq = somme(b_e) pour F et K ; graphe simple pour T",
            "proximite": "(N-1)/somme des distances",
            "intermediarite": "paires non ordonnées, extrémités exclues, ex æquo partagés, / (N-1)(N-2)/2",
            "intermediarite_K": "1/2 somme des |flux| incidents, transfert unitaire (Newman 2005)",
            "rangs": "décroissants, rang moyen des ex æquo, valeurs arrondies à 10 chiffres",
            "sensibilite": "nœuds de degré 1 exclus du classement seulement",
            "methode_courant": methode_courant,
        },
        "perturbations": {"tirages": perturbations, "amplitude": amplitude, "graine": graine,
                          "statut": "proposition non adoptée (#17)"} if perturbations else None,
        "sorties_figures": images,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    }
    (sortie / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--run-id", required=True, help="nom du run (dossier de sortie)")
    parser.add_argument("--lot1", required=True, help="run-id du lot 1 (13_reseaux_matpower)")
    parser.add_argument("--cas", nargs="+", default=list(CAS_PAR_DEFAUT), help="noms des cas")
    parser.add_argument("--perturbations", type=int, default=0,
                        help="nombre de tirages du test de solidité (0 = désactivé)")
    parser.add_argument("--amplitude", type=float, default=0.1, help="perturbation relative des réactances")
    parser.add_argument("--graine", type=int, default=0, help="graine du générateur aléatoire")
    parser.add_argument("--methode-courant", choices=METHODES_COURANT, default="paires",
                        help="algorithme de l'intermédiarité K (défaut : paires, celui du lot 2)")
    parser.add_argument("--sans-figures", action="store_true",
                        help="ne pas écrire les figures du lot 2 (lot 3 : script 16)")
    args = parser.parse_args(argv)
    dossier_lot1 = DOSSIER_DATA / "13_reseaux_matpower" / "runs" / args.lot1
    manquants = [n for n in args.cas for s in ("noeuds", "branches")
                 if not (dossier_lot1 / f"{n}_{s}.csv").is_file()]
    if manquants:
        print(f"Tables du lot 1 introuvables dans {dossier_lot1} pour : {sorted(set(manquants))}",
              file=sys.stderr)
        return 1
    analyser(args.cas, dossier_lot1, args.run_id, DOSSIER_DATA, DOSSIER_FIGURES,
             args.perturbations, args.amplitude, args.graine, args.methode_courant,
             not args.sans_figures, bavard=True)
    sortie = DOSSIER_DATA / "14_centralites_noeuds" / "runs" / args.run_id
    print(f"{'cas':<16}{'famille':<16}{'ensemble':<14}{'n':>5}{'rho_TK':>9}{'rho_FK':>9}{'Δrho':>9}{'g':>9}")
    for r in lire_csv(sortie / "correlations.csv"):
        print(f"{r['cas']:<16}{r['famille']:<16}{r['ensemble']:<14}{r['n_noeuds_classes']:>5}"
              + "".join(f"{float(r[k]):>9.3f}" for k in ("rho_TK", "rho_FK", "delta_rho", "g")))
    controles_cas = json.loads((sortie / "controles.json").read_text(encoding="utf-8"))
    for nom, c in controles_cas.items():
        print(f"{nom:<16} Thomson respecté : {c['thomson_respecte']}, "
              f"identité DC : {c['identite_dc_ecart_relatif_max']:.1e}, "
              f"conservation : {c['conservation_residu_max']:.1e}")
    if (sortie / "robustesse.csv").is_file():
        print(f"\n{'cas':<16}{'famille':<16}{'Δρ>0':>8}{'Δρ<0':>8}{'médiane':>10}{'2,5 %':>9}{'97,5 %':>9}")
        for r in lire_csv(sortie / "robustesse.csv"):
            print(f"{r['cas']:<16}{r['famille']:<16}" + "".join(
                f"{float(r[k]):>{w}.3f}" for k, w in (("fraction_delta_positif", 8), ("fraction_delta_negatif", 8),
                                                     ("delta_median", 10), ("delta_p2_5", 9), ("delta_p97_5", 9))))
    print(f"\nSorties : {sortie}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
