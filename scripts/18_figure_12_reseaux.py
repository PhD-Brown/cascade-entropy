"""
Figure d'ensemble : la topologie des 12 réseaux étudiés, sur une seule planche.

Chaque panneau montre le graphe simple d'un réseau (branches en service, lignes
parallèles fusionnées). On distingue les nœuds qui font partie d'un cycle, les
feuilles (degré 1) et les autres nœuds hors cycle, ainsi que les ponts, c'est-à-
dire les arêtes dont le retrait coupe le réseau en deux.

Le script ne calcule aucune nouvelle position : il relit celles du script 16
(majorisation de la contrainte). Elles n'ont AUCUNE signification géographique,
et l'échelle change d'un panneau à l'autre.

Entrées (lecture seule) :
    data/13_reseaux_matpower/runs/<run-lot1>/<cas>_noeuds.csv, <cas>_branches.csv
    data/16_synthese_centralites/runs/<run-synthese>/positions/<cas>.csv
Sorties :
    figures/18_figure_12_reseaux/runs/<run-id>/reseaux_12_topologie.pdf et .png
    figures/18_figure_12_reseaux/runs/<run-id>/effectifs.csv, metadata.json

Exemple :
    python scripts/18_figure_12_reseaux.py --run-id rapport-final
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from cascade_entropy.chemins import DOSSIER_DATA, DOSSIER_FIGURES  # noqa: E402
from cascade_entropy.reseaux_matpower import noeuds_dans_un_cycle, ponts_graphe_simple  # noqa: E402

CAS = {"case14": "IEEE 14", "case24_ieee_rts": "RTS 24", "case_ieee30": "IEEE 30", "case30": "IEEE 30 modifié",
       "case39": "IEEE 39", "case57": "IEEE 57", "case59": "Australie 59", "case_RTS_GMLC": "RTS-GMLC",
       "case118": "IEEE 118", "case_ACTIVSg200": "ACTIVSg200", "case_ACTIVSg500": "ACTIVSg500",
       "case_ACTIVSg2000": "ACTIVSg2000"}
# Couleurs d'Okabe et Ito, doublées d'une forme (nœuds) ou d'un tireté (ponts).
GROUPES = (("cycle", "#0072B2", "o", "nœud dans un cycle"),
           ("autre", "#222222", "s", "autre nœud hors cycle"),
           ("feuille", "#D55E00", "^", "feuille (degré 1)"))
COULEUR_ARETE, COULEUR_PONT = "0.60", "#E69F00"
RAPPORT_PANNEAU = 1.32           # largeur / hauteur approximative d'un panneau
LARGEUR, HAUTEUR = 7.09, 8.7      # pouces : \textwidth du rapport (A4, marges de 1,5 cm)


def lire_csv(chemin: Path) -> list[dict]:
    """Lit un CSV en liste de dictionnaires."""
    with chemin.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def milliers(n: int) -> str:
    """Entier écrit à la française, avec une espace fine insécable (2 667)."""
    return f"{n:,}".replace(",", "\u202f")


def aretes_simples(branches: list[dict]) -> np.ndarray:
    """Arêtes distinctes (min, max) des branches en service, sans boucle ni doublon."""
    paires = {tuple(sorted((int(b["indice_a"]), int(b["indice_b"])))) for b in branches if b["en_service"] == "1"}
    return np.array(sorted(p for p in paires if p[0] != p[1]), dtype=int).reshape(-1, 2)


def groupes_noeuds(n: int, aretes: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Masques des trois groupes de nœuds (disjoints, ils couvrent tout) et masque des ponts."""
    ponts = ponts_graphe_simple(n, aretes)
    est_pont = np.array([(int(u), int(v)) in ponts for u, v in aretes], dtype=bool)
    cycle = noeuds_dans_un_cycle(n, aretes, ponts)
    feuille = np.bincount(aretes.ravel(), minlength=n) == 1
    return {"cycle": cycle, "feuille": feuille, "autre": ~cycle & ~feuille}, est_pont


def charger(cas: str, lot1: Path, positions: Path) -> dict:
    """Lit un réseau et ses positions, et vérifie que les deux fichiers se correspondent."""
    noeuds, pos = lire_csv(lot1 / f"{cas}_noeuds.csv"), lire_csv(positions / f"{cas}.csv")
    if [r["noeud"] for r in noeuds] != [r["noeud"] for r in pos]:
        raise ValueError(f"{cas} : les nœuds du lot 1 et des positions ne concordent pas.")
    aretes = aretes_simples(lire_csv(lot1 / f"{cas}_branches.csv"))
    groupes, est_pont = groupes_noeuds(len(noeuds), aretes)
    if [int(v) for v in groupes["cycle"]] != [int(r["dans_un_cycle"]) for r in noeuds]:
        raise ValueError(f"{cas} : les cycles recalculés diffèrent de ceux du lot 1.")
    return {"cas": cas, "aretes": aretes, "groupes": groupes, "est_pont": est_pont,
            "positions": np.array([[float(r["x"]), float(r["y"])] for r in pos])}


def dessiner(ax, r: dict) -> None:
    """Dessine un réseau, centré dans son panneau, avec son nom et ses effectifs."""
    x, n = r["positions"], len(r["positions"])
    taille = 20 if n <= 40 else 12 if n <= 80 else 7 if n <= 200 else 2.6 if n <= 500 else 0.9
    trait = 0.9 if n <= 80 else 0.6 if n <= 200 else 0.35 if n <= 500 else 0.18
    ax.add_collection(LineCollection(x[r["aretes"][~r["est_pont"]]], colors=COULEUR_ARETE, linewidths=trait, zorder=1))
    ax.add_collection(LineCollection(x[r["aretes"][r["est_pont"]]], colors=COULEUR_PONT, linewidths=1.5 * trait,
                                     linestyles=(0, (2.5, 1.2)) if n <= 200 else "solid", zorder=1))
    for cle, couleur, marqueur, _ in GROUPES:
        m = r["groupes"][cle]
        ax.scatter(x[m, 0], x[m, 1], s=taille * (1.25 if marqueur == "^" else 1.0), color=couleur,
                   marker=marqueur, linewidths=0, zorder=2)
    # Même échelle en x et en y, la plus grande qui tienne dans le panneau.
    centre, etendue = (x.min(axis=0) + x.max(axis=0)) / 2, np.ptp(x, axis=0)
    rapport = RAPPORT_PANNEAU                              # largeur / hauteur
    demi_y = 0.53 * max(etendue[1], etendue[0] / rapport)
    ax.set_xlim(centre[0] - rapport * demi_y, centre[0] + rapport * demi_y)
    ax.set_ylim(centre[1] - demi_y, centre[1] + demi_y)
    ax.set_aspect("equal")
    ax.axis("off")
    feuilles = int(r["groupes"]["feuille"].sum())
    ax.set_title(CAS[r["cas"]], fontsize=10.5, fontweight="bold", pad=15)
    ax.text(0.5, 1.02, f"{milliers(n)} nœuds, {milliers(len(r['aretes']))} arêtes, "
                       f"{feuilles} feuille{'s' if feuilles > 1 else ''}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color="0.25")


def planche(reseaux: list[dict]):
    """Assemble les panneaux (3 par rangée) et la légende commune."""
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(int(np.ceil(len(reseaux) / 3)), 3, figsize=(LARGEUR, HAUTEUR), squeeze=False)
    for ax in axes.ravel()[len(reseaux):]:
        ax.axis("off")
    for ax, r in zip(axes.ravel(), reseaux):
        dessiner(ax, r)
    reperes = [plt.Line2D([], [], ls="", marker=m, color=c, markersize=6, label=t) for _, c, m, t in GROUPES]
    reperes += [plt.Line2D([], [], color=COULEUR_ARETE, lw=1.4, label="arête dans un cycle"),
                plt.Line2D([], [], color=COULEUR_PONT, lw=2, ls=(0, (2.5, 1.2)), label="pont")]
    fig.legend(handles=reperes, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.955, bottom=0.07, wspace=0.06, hspace=0.27)
    return fig


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    p = argparse.ArgumentParser(description="Planche des 12 topologies.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--run-lot1", default="lot3")
    p.add_argument("--run-synthese", default="lot3-synthese")
    a = p.parse_args(argv)
    for valeur in (a.run_id, a.run_lot1, a.run_synthese):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", valeur) or valeur in (".", ".."):
            p.error("Un identifiant de run ne contient que lettres, chiffres, point, tiret et souligné.")
    lot1 = DOSSIER_DATA / "13_reseaux_matpower" / "runs" / a.run_lot1
    positions = DOSSIER_DATA / "16_synthese_centralites" / "runs" / a.run_synthese / "positions"
    reseaux = [charger(c, lot1, positions) for c in CAS]
    sortie = DOSSIER_FIGURES / "18_figure_12_reseaux" / "runs" / a.run_id
    sortie.mkdir(parents=True, exist_ok=True)
    fig = planche(reseaux)
    fig.savefig(sortie / "reseaux_12_topologie.pdf")
    fig.savefig(sortie / "reseaux_12_topologie.png", dpi=300)
    plt.close(fig)
    lignes = [{"cas": r["cas"], "nom": CAS[r["cas"]], "n_noeuds": len(r["positions"]), "n_aretes": len(r["aretes"]),
               "n_ponts": int(r["est_pont"].sum()), **{f"n_{k}": int(m.sum()) for k, m in r["groupes"].items()}}
              for r in reseaux]
    with (sortie / "effectifs.csv").open("w", newline="", encoding="utf-8") as f:
        e = csv.DictWriter(f, fieldnames=list(lignes[0]))
        e.writeheader()
        e.writerows(lignes)
    (sortie / "metadata.json").write_text(json.dumps(
        {"script": Path(__file__).name, "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "run_id": a.run_id, "run_lot1": a.run_lot1, "run_synthese": a.run_synthese,
         "taille_pouces": [LARGEUR, HAUTEUR], "alea": "aucun (positions relues)"},
        indent=2, ensure_ascii=False), encoding="utf-8")
    for l in lignes:
        print(l)
    print(f"Écrit dans {sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
