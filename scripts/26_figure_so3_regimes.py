"""
SO3 — entropie multiéchelle en fonction de la réserve G, pour la série originale
et ses deux séries de contrôle (figure simplifiée du rapport final).

Lit `entropie.csv` (sortie de `09_analyse_so3.py`) et écrit un fragment TikZ :
une seule taille de réseau, une seule échelle, trois courbes. Les bandes
donnent l'intervalle des substituts enregistré par le script 09. Aucun calcul
d'entropie n'est refait ici.

Exemple
-------
    python scripts/26_figure_so3_regimes.py --run so2-G-scan
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_SO3 = RACINE / "data" / "09_analyse_so3"
SORTIE = RACINE / "figures" / "26_figure_so3_regimes" / "fig_so3_regimes.tex"

LARGEUR, HAUTEUR = 6.4, 3.6             # cm
G_LOG = (math.log10(0.085), math.log10(2.35))
G_TICKS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
BLEU, ORANGE, GRIS = "{rgb,255:red,31;green,119;blue,180}", \
    "{rgb,255:red,217;green,95;blue,2}", "black!55"
COLONNES = ("valeur", "melange_moyenne", "melange_bas", "melange_haut",
            "iaaft_moyenne", "iaaft_bas", "iaaft_haut")


def lire_courbes(chemin: Path, n_noeuds: int, observable: str,
                 echelle: int) -> list[dict[str, float]]:
    """Valeurs de la MSE à une échelle, triées par G."""
    with Path(chemin).open(encoding="utf-8", newline="") as f:
        lignes = [r for r in csv.DictReader(f)
                  if r["mesure"] == "mse" and r["observable"] == observable
                  and int(r["n_noeuds"]) == n_noeuds and int(r["echelle"]) == echelle]
    if not lignes:
        raise ValueError(f"Aucune MSE pour {observable}, {n_noeuds} nœuds, "
                         f"échelle {echelle}.")
    courbes = [{"G": float(r["G"]), **{c: float(r[c]) for c in COLONNES}} for r in lignes]
    if len({c["G"] for c in courbes}) != len(courbes):
        raise ValueError("Une valeur de G apparaît deux fois.")
    if not all(math.isfinite(v) for c in courbes for v in c.values()):
        raise ValueError("Valeur manquante dans les courbes demandées.")
    return sorted(courbes, key=lambda c: c["G"])


def _fr(v: float) -> str:
    return f"{v:g}".replace(".", "{,}")


def _x(G: float) -> float:
    return LARGEUR * (math.log10(G) - G_LOG[0]) / (G_LOG[1] - G_LOG[0])


def _marque(forme: str, x: float, y: float) -> str:
    if forme == "disque":
        return f"\\fill[fill={BLEU}] ({x:.3f},{y:.3f}) circle (0.075);"
    if forme == "carre":
        return (f"\\draw[draw={ORANGE},fill=white,line width=0.7pt] "
                f"({x - 0.085:.3f},{y - 0.085:.3f}) rectangle ({x + 0.085:.3f},{y + 0.085:.3f});")
    return (f"\\fill[fill={GRIS}] ({x - 0.08:.3f},{y - 0.055:.3f}) -- "
            f"({x + 0.08:.3f},{y - 0.055:.3f}) -- ({x:.3f},{y + 0.09:.3f}) -- cycle;")


def tikz(courbes: list[dict[str, float]]) -> str:
    """Fragment TikZ : série originale, mélanges et IAAFT en fonction de G."""
    y_max = 0.1 * math.ceil(10 * max(max(c["valeur"], c["iaaft_haut"], c["melange_haut"])
                                     for c in courbes) + 0.2)

    def y(v: float) -> float:
        return HAUTEUR * v / y_max

    def chemin(cle: str) -> str:
        return " -- ".join(f"({_x(c['G']):.3f},{y(c[cle]):.3f})" for c in courbes)

    def bande(prefixe: str, couleur: str) -> str:
        retour = " -- ".join(f"({_x(c['G']):.3f},{y(c[prefixe + '_haut']):.3f})"
                             for c in reversed(courbes))
        return (f"\\fill[fill={couleur},opacity=0.18] {chemin(prefixe + '_bas')} -- "
                f"{retour} -- cycle;")

    s = ["% Écrit par scripts/26_figure_so3_regimes.py : ne pas modifier à la main.",
         "\\begin{tikzpicture}[x=1cm,y=1cm,font=\\scriptsize]"]
    for k in range(int(round(y_max * 10)) + 1):
        s += [f"\\draw[black!12] (0,{y(k / 10):.3f}) -- +({LARGEUR},0);",
              f"\\node[left,inner sep=2pt] at (0,{y(k / 10):.3f}) {{${_fr(k / 10)}$}};"]
    for G in G_TICKS:
        s += [f"\\draw ({_x(G):.3f},0) -- +(0,0.08);",
              f"\\node[below,inner sep=2pt] at ({_x(G):.3f},0) {{${_fr(G)}$}};"]
    s += [bande("melange", GRIS), bande("iaaft", ORANGE),
          f"\\draw[draw={GRIS},line width=0.8pt,densely dotted] {chemin('melange_moyenne')};",
          f"\\draw[draw={BLEU},line width=1pt] {chemin('valeur')};",
          f"\\draw[draw={ORANGE},line width=0.8pt,dashed] {chemin('iaaft_moyenne')};"]
    for c in courbes:
        s += [_marque("triangle", _x(c["G"]), y(c["melange_moyenne"])),
              _marque("carre", _x(c["G"]), y(c["iaaft_moyenne"])),
              _marque("disque", _x(c["G"]), y(c["valeur"]))]
    s += [f"\\draw (0,0) rectangle ({LARGEUR},{HAUTEUR});",
          f"\\node at ({LARGEUR / 2},-0.55) {{réserve $G$}};",
          f"\\node[rotate=90] at (-0.75,{HAUTEUR / 2}) {{MSE à 200 jours}};"]
    for x0, forme, nom in ((0.1, "disque", "série originale"), (2.6, "carre", "IAAFT"),
                           (4.3, "triangle", "mélanges")):
        s += [_marque(forme, x0, HAUTEUR + 0.3),
              f"\\node[right,inner sep=4pt] at ({x0},{HAUTEUR + 0.3}) {{{nom}}};"]
    return "\n".join(s + ["\\end{tikzpicture}"]) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="so2-G-scan")
    p.add_argument("--so3", type=Path, default=DOSSIER_SO3)
    p.add_argument("--n-noeuds", type=int, default=94)
    p.add_argument("--observable", default="nombre_effectif")
    p.add_argument("--sortie", type=Path, default=SORTIE)
    args = p.parse_args(argv)
    courbes = lire_courbes(args.so3 / args.run / "entropie.csv", args.n_noeuds,
                           args.observable, 200)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(tikz(courbes), encoding="utf-8")
    print(f"Figure : {args.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
