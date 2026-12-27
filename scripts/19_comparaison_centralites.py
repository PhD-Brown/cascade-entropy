"""
Lot 4 : huit centralités comparées aux deux références de Kirchhoff.

Question. Une centralité simple retrouve-t-elle le classement des nœuds donné
par la physique DC (K), sur l'ensemble du réseau et en tête de classement ?

Indicateurs : degré, vecteur propre, proximité et intermédiarité, chacun en
version topologique (T) et en version pondérée par les réactances (F).
    degré F         : somme des susceptances 1/x du nœud
    vecteur propre F : vecteur propre principal de la matrice des 1/x
    proximité F, intermédiarité F : plus courts chemins de longueur x (Forsberg)
Références : proximité K (résistance effective) et intermédiarité K (courant).

Mesures, pour chaque couple (indicateur, référence) et chaque réseau :
    rho    : Spearman sur tous les nœuds, rang moyen des ex æquo ;
    top_5, top_10, top_20 : part des k premiers nœuds de K retrouvés dans les k
             premiers de l'indicateur, k = plafond(q N). Les ex æquo sur la
             limite sont départagés au hasard, et l'espérance est exacte.

Le script ne recalcule NI les centralités de proximité et d'intermédiarité, NI
leurs rangs : il relit ceux du script 14 (lot 3). Il ajoute seulement le degré
et le vecteur propre.

Synthèse. Chaque réseau compte pour un. Elle est faite sur tous les réseaux,
puis sur ceux qui ont au moins --n-min nœuds (57 par défaut), parce que le top
5 % d'un réseau de 14 à 39 nœuds ne contient qu'un ou deux nœuds.

Entrées (lecture seule) :
    data/13_reseaux_matpower/runs/<run-lot1>/
    data/14_centralites_noeuds/runs/<run-nominal>/ (un ou plusieurs)
    data/16_synthese_centralites/runs/<run-synthese>/positions/  (schémas)
Sorties :
    data/19_comparaison_centralites/runs/<run-id>/
        noeuds/<cas>.csv         valeurs, rangs d'origine et rangs normalisés
        comparaisons.csv         un réseau, une référence, un indicateur par ligne
        synthese.csv             moyenne, médiane, minimum, maximum
        gain_F_contre_T.csv      nombre de réseaux où F fait mieux que T
        vecteur_propre.csv       localisation et contrôles numériques
        metadata.json            entrées (SHA-256), conventions, versions
    figures/19_comparaison_centralites/runs/<run-id>/   (PDF et PNG)

Exemple :
    python scripts/19_comparaison_centralites.py --run-id lot4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import matplotlib
import numpy as np
import scipy
from scipy.stats import binomtest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from cascade_entropy.chemins import DOSSIER_DATA, DOSSIER_FIGURES  # noqa: E402
from cascade_entropy.classements_centralites import (  # noqa: E402
    centralite_degre,
    centralite_vecteur_propre,
    correlation_rangs,
    localisation,
    rang_normalise,
    rangs_decroissants,
    recouvrement_top,
    taille_top,
)


def _module_script(fichier: str):
    """Charge un script voisin (nom commençant par un chiffre) comme module."""
    spec = importlib.util.spec_from_file_location(fichier[:-3].replace(".", "_"), Path(__file__).parent / fichier)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Mêmes graphes, mêmes conventions et mêmes contrôles de compatibilité que le lot 3.
s14 = _module_script("14_centralites_noeuds.py")
s16 = _module_script("16_synthese_centralites.py")
lire_csv, ecrire_csv, sha256 = s16.lire_csv, s16.ecrire_csv, s16.sha256

SCRIPT_VERSION = "1.0.0"
FAMILLES = {"degre": "Degré", "vecteur_propre": "Vecteur propre", "proximite": "Proximité",
            "intermediarite": "Intermédiarité"}
INDICATEURS = [f"{f}_{m}" for m in ("T", "F") for f in FAMILLES]
REFERENCES = {"proximite_K": "Proximité K", "intermediarite_K": "Intermédiarité K"}
FRACTIONS = {"top_5": 0.05, "top_10": 0.10, "top_20": 0.20}
MESURES = ("rho", *FRACTIONS)
TITRES_MESURES = {"rho": "ρ de Spearman", "top_5": "top 5 %", "top_10": "top 10 %", "top_20": "top 20 %"}
COULEURS = s16.COULEURS
MARQUEURS = s16.MARQUEURS
LARGEUR, COLONNE = 7.09, 3.42     # pouces : largeur du texte et d'une colonne du rapport (A4)


# --------------------------------------------------------------------------
# Calculs
# --------------------------------------------------------------------------


def charger_nominaux(dossier_lot1: Path, runs: list[Path]) -> dict[str, Path]:
    """
    Associe chaque cas à son run du script 14, avec les contrôles du script 16.

    Même rôle que ``s16.charger_nominaux`` (même lot 1, empreintes inchangées,
    mêmes conventions, aucun cas en double), mais les chemins Windows écrits
    dans metadata.json sont aussi compris sous Linux.
    """
    cas_vers_run, conventions_ref = {}, None
    for run in runs:
        meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        if PureWindowsPath(meta["lot1"]).name != dossier_lot1.name:
            raise ValueError(f"{run.name} n'a pas été calculé sur le lot 1 « {dossier_lot1.name} ».")
        for entree in meta["entrees"]:
            local = dossier_lot1 / PureWindowsPath(entree["fichier"]).name
            if not local.is_file() or sha256(local) != entree["sha256"]:
                raise ValueError(f"{run.name} : la table {local.name} du lot 1 a changé depuis le calcul.")
        # La méthode de calcul de K (paires ou tri) donne le même résultat : elle peut différer.
        conventions = {k: v for k, v in meta["conventions"].items() if k != "methode_courant"}
        if conventions_ref is not None and conventions != conventions_ref:
            raise ValueError(f"{run.name} n'utilise pas les mêmes conventions que les autres runs.")
        conventions_ref = conventions
        for cas in meta["cas"]:
            if cas in cas_vers_run:
                raise ValueError(f"Le cas {cas} est présent dans deux runs.")
            cas_vers_run[cas] = run
    return cas_vers_run


def table_noeuds(cas: str, dossier_lot1: Path, run: Path) -> tuple[dict, list[dict]]:
    """
    Valeurs et rangs des 8 indicateurs et des 2 références pour un réseau.

    Rend (table, diagnostics du vecteur propre). La table contient ``noeud`` et,
    pour chaque centralité c, ``c`` et ``rang_c`` (1 = le plus central).
    """
    noeuds = lire_csv(dossier_lot1 / f"{cas}_noeuds.csv")
    graphe, numeros = s14.graphe_depuis_tables(noeuds, lire_csv(dossier_lot1 / f"{cas}_branches.csv"))
    lignes = lire_csv(run / f"{cas}_centralites.csv")
    if [int(l["noeud"]) for l in lignes] != [int(v) for v in numeros]:
        raise ValueError(f"{cas} : les nœuds du run {run.name} ne concordent pas avec ceux du lot 1.")
    t = {"noeud": np.asarray(numeros, dtype=int)}
    diagnostics = []
    for m, pondere in (("T", False), ("F", True)):
        t[f"degre_{m}"] = centralite_degre(graphe, pondere)
        t[f"rang_degre_{m}"] = rangs_decroissants(t[f"degre_{m}"])
        x, info = centralite_vecteur_propre(graphe, pondere)
        t[f"vecteur_propre_{m}"] = x
        t[f"rang_vecteur_propre_{m}"] = rangs_decroissants(x, tolerance_zero=0.0)
        tete = np.argsort(t[f"rang_vecteur_propre_{m}"], kind="stable")[:2]
        u, v = graphe.aretes[int(np.argmax(graphe.susceptances))]
        diagnostics.append({"cas": cas, "n_noeuds": graphe.n_noeuds, "version": m, **localisation(x),
                            "part_des_2_premiers": float(np.sum(x[tete] ** 2)),
                            "premiers_noeuds": " ".join(str(int(numeros[i])) for i in tete),
                            "arete_de_plus_grande_susceptance": f"{int(numeros[u])} {int(numeros[v])}",
                            "premiers_egalent_cette_arete": int({int(i) for i in tete} == {int(u), int(v)}),
                            "rapport_min_max": float(x.min() / x.max()), **info})
    if [int(v) for v in t["degre_T"]] != [int(l["degre"]) for l in lignes]:
        raise ValueError(f"{cas} : le degré recalculé diffère de celui du script 14.")
    for famille in ("proximite", "intermediarite"):
        for m in ("T", "F", "K"):
            for prefixe in ("", "rang_"):
                t[f"{prefixe}{famille}_{m}"] = np.array([float(l[f"{prefixe}{famille}_{m}"]) for l in lignes])
    return t, diagnostics


def comparer(cas: str, t: dict) -> list[dict]:
    """Les 16 comparaisons d'un réseau (8 indicateurs, 2 références)."""
    n = len(t["noeud"])
    lignes = []
    for ref in REFERENCES:
        for ind in INDICATEURS:
            a, b = t[f"rang_{ind}"], t[f"rang_{ref}"]
            ligne = {"cas": cas, "n_noeuds": n, "reference": ref, "indicateur": ind, "rho": correlation_rangs(a, b)}
            for nom, q in FRACTIONS.items():
                k = taille_top(n, q)
                r = recouvrement_top(a, b, k)
                ligne |= {f"k_{nom}": k, nom: r["recouvrement"], f"{nom}_min": r["minimum"],
                          f"{nom}_max": r["maximum"], f"{nom}_ex_aequo": r["ex_aequo_limite"],
                          f"{nom}_hasard": k / n}
            lignes.append(ligne)
    return lignes


def synthetiser(comparaisons: list[dict], ensembles: dict[str, list[str]]) -> list[dict]:
    """Moyenne, médiane et étendue sur les réseaux de chaque ensemble, à poids égal."""
    lignes = []
    for ensemble, cas in ensembles.items():
        for ref in REFERENCES:
            for ind in INDICATEURS:
                sel = [l for l in comparaisons if l["cas"] in cas and l["reference"] == ref and l["indicateur"] == ind]
                for mesure in MESURES:
                    v = np.array([l[mesure] for l in sel])
                    lignes.append({"ensemble": ensemble, "n_reseaux": len(v), "reference": ref, "indicateur": ind,
                                   "mesure": mesure, "moyenne": float(v.mean()), "mediane": float(np.median(v)),
                                   "minimum": float(v.min()), "maximum": float(v.max())})
    return lignes


def gain_f(comparaisons: list[dict], ensembles: dict[str, list[str]], tolerance: float = 1e-9) -> list[dict]:
    """
    Ajouter les réactances aide-t-il ? Compte des réseaux où F bat T, par famille.

    ``p_signe`` : test du signe bilatéral, égalités exclues, SANS correction pour
    les comparaisons multiples. Les 12 réseaux ne sont ni un échantillon au
    hasard ni tout à fait indépendants : cette valeur est descriptive.
    """
    valeur = {(l["cas"], l["reference"], l["indicateur"], m): l[m] for l in comparaisons for m in MESURES}
    lignes = []
    for ensemble, cas in ensembles.items():
        for ref in REFERENCES:
            for f in FAMILLES:
                for m in MESURES:
                    d = np.array([valeur[c, ref, f"{f}_F", m] - valeur[c, ref, f"{f}_T", m] for c in cas])
                    plus, moins = int((d > tolerance).sum()), int((d < -tolerance).sum())
                    lignes.append({"ensemble": ensemble, "n_reseaux": len(d), "reference": ref, "famille": f,
                                   "mesure": m, "F_meilleur": plus, "T_meilleur": moins,
                                   "egalites": len(d) - plus - moins, "gain_moyen": float(d.mean()),
                                   "gain_median": float(np.median(d)),
                                   "p_signe": float(binomtest(plus, plus + moins).pvalue) if plus + moins else 1.0})
    return lignes


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def style() -> None:
    """Texte de 8 à 10 points à la taille finale du rapport."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})


def enregistrer(fig, dossier: Path, nom: str) -> list[str]:
    """Enregistre en PDF et en PNG."""
    for ext in ("pdf", "png"):
        fig.savefig(dossier / f"{nom}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return [f"{nom}.pdf", f"{nom}.png"]


def fig_tete(noms: list[str], comparaisons: list[dict], dossier: Path) -> list[str]:
    """T et F contre K, même famille : un point par réseau, pour rho et les trois tops."""
    valeur = {(l["cas"], l["reference"], l["indicateur"]): l for l in comparaisons}
    y = np.arange(len(noms))[::-1]
    sorties = []
    for famille in ("proximite", "intermediarite"):
        fig, axes = plt.subplots(1, 4, figsize=(LARGEUR, 3.6), sharey=True, layout="constrained")
        for ax, mesure in zip(axes, MESURES):
            v = {m: np.array([valeur[c, f"{famille}_K", f"{famille}_{m}"][mesure] for c in noms]) for m in "TF"}
            ax.hlines(y, np.minimum(v["T"], v["F"]), np.maximum(v["T"], v["F"]), color="0.75", lw=1.5, zorder=1)
            ax.scatter(v["T"], y, s=62, color=COULEURS["T"], marker=MARQUEURS["T"], zorder=2,
                       label="T (topologie seule)")
            ax.scatter(v["F"], y, s=20, color=COULEURS["F"], marker=MARQUEURS["F"], zorder=3,
                       label="F (avec les réactances)")
            ax.set_title(TITRES_MESURES[mesure])
            ax.set_xlim(-0.05, 1.05)
            ax.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
            ax.grid(axis="x", color="0.9", lw=0.6)
            ax.set_axisbelow(True)
        axes[0].set_yticks(y, [s16.nom_court(c) for c in noms])
        fig.supxlabel(f"Accord avec {REFERENCES[famille + '_K'].lower().replace(' k', ' K')} (1 = accord parfait)",
                      fontsize=9)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
        sorties += enregistrer(fig, dossier, f"fig_T_F_contre_K_{famille}")
    return sorties


def fig_resume(synthese: list[dict], ensemble: str, titre: str, dossier: Path) -> list[str]:
    """Tableau coloré : moyenne des 8 indicateurs, pour les 4 mesures et les 2 références."""
    valeur = {(l["reference"], l["indicateur"], l["mesure"]): l["moyenne"] for l in synthese
              if l["ensemble"] == ensemble}
    ordre = [f"{f}_{m}" for f in FAMILLES for m in ("T", "F")]
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 3.5), sharey=True, layout="constrained")
    for ax, (ref, libelle) in zip(axes, REFERENCES.items()):
        z = np.array([[valeur[ref, ind, m] for m in MESURES] for ind in ordre])
        image = ax.imshow(z, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(z):
            meilleur = v >= z[:, j].max() - 1e-12
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=9.5,
                    color="white" if v > 0.62 else "black", fontweight="bold" if meilleur else "normal")
        for i in (1.5, 3.5, 5.5):
            ax.axhline(i, color="white", lw=3)
        ax.set_xticks(range(4), [r"$\rho$", "top 5 %", "top 10 %", "top 20 %"])
        ax.set_yticks(range(len(ordre)), [f"{FAMILLES[i[:-2]]} {i[-1]}" for i in ordre])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"Référence : {libelle[0].lower() + libelle[1:]}")
    barre = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.01)
    barre.set_ticks([0, 0.5, 1], labels=["0", "0,5", "1"])
    barre.set_label(titre)
    return enregistrer(fig, dossier, f"fig_resume_{ensemble}")


def fig_localisation(noms: list[str], diagnostics: list[dict], dossier: Path) -> list[str]:
    """Nombre effectif de nœuds qui portent le vecteur propre, avec et sans réactances."""
    valeur = {(d["cas"], d["version"]): d for d in diagnostics}
    y = np.arange(len(noms))[::-1]
    fig, ax = plt.subplots(figsize=(COLONNE, 3.5), layout="constrained")
    n = np.array([valeur[c, "T"]["n_noeuds"] for c in noms])
    ax.scatter(n, y, marker="|", s=90, color="black", label="N (tous les nœuds)")
    for m, libelle in (("T", "T (topologie seule)"), ("F", "F (avec les réactances)")):
        ax.scatter([valeur[c, m]["n_effectif"] for c in noms], y, s=30, color=COULEURS[m], marker=MARQUEURS[m],
                   label=libelle, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_yticks(y, [s16.nom_court(c) for c in noms])
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Nombre effectif de nœuds")
    fig.legend(loc="outside upper center", ncol=1, frameon=False, borderaxespad=0.1)
    return enregistrer(fig, dossier, "fig_localisation_vecteur_propre")


def fig_schemas(cas: str, t: dict, dossier_lot1: Path, dossier_positions: Path, dossier: Path) -> list[str]:
    """Rangs normalisés corrigés (1 = le plus central) sur le schéma, selon T, F et K."""
    pos = lire_csv(dossier_positions / f"{cas}.csv")
    if [int(p["noeud"]) for p in pos] != t["noeud"].tolist():
        raise ValueError(f"{cas} : les positions ne concordent pas avec les nœuds.")
    x = np.array([[float(p["x"]), float(p["y"])] for p in pos])
    aretes = s16.aretes_simples(lire_csv(dossier_lot1 / f"{cas}_branches.csv"))
    n = len(x)
    taille = 30 if n <= 40 else 16 if n <= 80 else 11 if n <= 200 else 5 if n <= 500 else 1.6
    trait = 0.8 if n <= 80 else 0.5 if n <= 200 else 0.3 if n <= 500 else 0.15
    rapport = float(np.clip(np.ptp(x[:, 1]) / max(np.ptp(x[:, 0]), 1e-9), 0.5, 1.2))
    fig, axes = plt.subplots(2, 3, figsize=(LARGEUR, 2 * LARGEUR * 0.29 * rapport + 0.5), layout="constrained")
    titres = {"T": "T : topologie seule", "F": "F : avec les réactances", "K": "K : référence physique"}
    for i, famille in enumerate(("proximite", "intermediarite")):
        for j, m in enumerate("TFK"):
            ax, s = axes[i, j], rang_normalise(t[f"rang_{famille}_{m}"])
            ax.add_collection(LineCollection(x[aretes], colors="0.7", linewidths=trait, zorder=1))
            ordre = np.argsort(s)                      # les plus centraux par-dessus
            nuage = ax.scatter(*x[ordre].T, c=s[ordre], cmap="viridis_r", vmin=0, vmax=1, s=taille, linewidths=0,
                               zorder=2)
            ax.set_aspect("equal")
            ax.margins(0.03)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(titres[m])
            if j == 0:
                ax.set_ylabel(FAMILLES[famille], fontsize=10)
    barre = fig.colorbar(nuage, ax=axes, shrink=0.8, pad=0.01)
    barre.set_ticks([0, 0.5, 1], labels=["0\nmoins\ncentral", "0,5", "1\nplus\ncentral"])
    barre.set_label("Rang normalisé", labelpad=-14)
    return enregistrer(fig, dossier, f"schema_{cas}")


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------


def analyser(run_id: str, lot1: str, nominaux: list[str], synthese: str | None, dossier_data: Path,
             dossier_figures: Path, n_min: int = 57, bavard: bool = False) -> dict:
    """Calcule, vérifie, puis écrit tables et figures. Rend le contenu de metadata.json."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError("--run-id : lettres, chiffres, point, tiret et soulignement seulement.")
    dossier_lot1 = dossier_data / "13_reseaux_matpower" / "runs" / lot1
    runs = [dossier_data / "14_centralites_noeuds" / "runs" / r for r in nominaux]
    positions = None if synthese is None else (dossier_data / "16_synthese_centralites" / "runs" / synthese
                                               / "positions")
    for d in (dossier_lot1, *runs, *([positions] if positions else [])):
        if not d.is_dir():
            raise FileNotFoundError(f"Dossier introuvable : {d}")
    sortie = dossier_data / "19_comparaison_centralites" / "runs" / run_id
    figures = dossier_figures / "19_comparaison_centralites" / "runs" / run_id
    if sortie.exists() or figures.exists():
        raise FileExistsError(f"Le run '{run_id}' existe déjà ; choisir un autre --run-id.")

    cas_vers_run = charger_nominaux(dossier_lot1, runs)
    tables, comparaisons, diagnostics, entrees = {}, [], [], []
    for cas, run in cas_vers_run.items():
        if bavard:
            print(f"{cas} ...", flush=True)
        tables[cas], d = table_noeuds(cas, dossier_lot1, run)
        diagnostics += d
        for f in (dossier_lot1 / f"{cas}_noeuds.csv", dossier_lot1 / f"{cas}_branches.csv",
                  run / f"{cas}_centralites.csv"):
            entrees.append({"fichier": f.relative_to(dossier_data).as_posix(), "sha256": sha256(f)})
    noms = sorted(tables, key=lambda c: (len(tables[c]["noeud"]), c))
    for cas in noms:
        comparaisons += comparer(cas, tables[cas])
    diagnostics.sort(key=lambda d: (noms.index(d["cas"]), d["version"] == "F"))
    grands = [c for c in noms if len(tables[c]["noeud"]) >= n_min]
    ensembles = {"tous": noms} | ({"grands": grands} if grands and len(grands) < len(noms) else {})
    resume, gains = synthetiser(comparaisons, ensembles), gain_f(comparaisons, ensembles)

    # Tout est lu, calculé et vérifié : on peut écrire.
    (sortie / "noeuds").mkdir(parents=True)
    figures.mkdir(parents=True)
    for cas in noms:
        t, colonnes = tables[cas], [*INDICATEURS, *REFERENCES]
        normalises = {c: rang_normalise(t[f"rang_{c}"]) for c in colonnes}
        ecrire_csv(sortie / "noeuds" / f"{cas}.csv",
                   [{"noeud": int(t["noeud"][i])} | {c: float(t[c][i]) for c in colonnes}
                    | {f"rang_{c}": float(t[f"rang_{c}"][i]) for c in colonnes}
                    | {f"rang_normalise_{c}": float(normalises[c][i]) for c in colonnes}
                    for i in range(len(t["noeud"]))])
    for nom, lignes in (("comparaisons.csv", comparaisons), ("synthese.csv", resume),
                        ("gain_F_contre_T.csv", gains), ("vecteur_propre.csv", diagnostics)):
        ecrire_csv(sortie / nom, lignes)
    style()
    images = fig_tete(noms, comparaisons, figures)
    images += fig_resume(resume, "tous", f"Moyenne sur {len(noms)} réseaux", figures)
    if "grands" in ensembles:
        images += fig_resume(resume, "grands", f"Moyenne sur {len(grands)} réseaux (N ≥ {n_min})", figures)
    images += fig_localisation(noms, diagnostics, figures)
    if positions:
        for cas in noms:
            images += fig_schemas(cas, tables[cas], dossier_lot1, positions, figures)
    metadata = {
        "script": "19_comparaison_centralites.py", "version_script": SCRIPT_VERSION, "run_id": run_id,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lot1": lot1, "runs_nominaux": {c: cas_vers_run[c].name for c in noms}, "run_positions": synthese,
        "ensembles": ensembles, "entrees": entrees, "sorties_figures": images,
        "conventions": {
            "T": "graphe simple, chaque arête compte pour 1",
            "F": "degré et vecteur propre : susceptance b = 1/(x tau), parallèles additionnées ; "
                 "proximité et intermédiarité : plus courts chemins de longueur x tau",
            "K": "modèle DC : résistance effective et intermédiarité de courant (script 14, inchangé)",
            "rangs": "1 = le plus central, rang moyen des ex æquo, valeurs arrondies à 10 chiffres",
            "rang_normalise": "(N - r)/(N - 1) : 1 = le plus central",
            "top_k": "k = plafond(q N) ; ex æquo sur la limite départagés au hasard, espérance exacte",
            "vecteur_propre": "itération de puissance décalée ; variation relative < 1e-13 sur chaque composante",
            "synthese": "moyenne simple, chaque réseau compte pour un"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__}}
    (sortie / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    p = argparse.ArgumentParser(description="Lot 4 : huit centralités comparées aux références de Kirchhoff.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--run-lot1", default="lot3", help="run du script 13")
    p.add_argument("--runs-nominaux", nargs="+", default=["lot3-nominal", "lot3-activsg2000"],
                   help="runs du script 14")
    p.add_argument("--run-synthese", default="lot3-synthese", help="run du script 16 (positions des schémas)")
    p.add_argument("--sans-schemas", action="store_true", help="ne pas dessiner les schémas des réseaux")
    p.add_argument("--n-min", type=int, default=57, help="taille minimale pour l'analyse de sensibilité")
    p.add_argument("--dossier-data", type=Path, default=DOSSIER_DATA)
    p.add_argument("--dossier-figures", type=Path, default=DOSSIER_FIGURES)
    a = p.parse_args(argv)
    meta = analyser(a.run_id, a.run_lot1, a.runs_nominaux, None if a.sans_schemas else a.run_synthese,
                    a.dossier_data, a.dossier_figures, a.n_min, bavard=True)
    print(f"Terminé : {len(meta['runs_nominaux'])} réseaux.")
    print(f"Tables  : {a.dossier_data / '19_comparaison_centralites' / 'runs' / a.run_id}")
    print(f"Figures : {a.dossier_figures / '19_comparaison_centralites' / 'runs' / a.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
