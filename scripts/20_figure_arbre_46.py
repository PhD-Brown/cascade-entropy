"""
Figure 1 du rapport : l'arbre de 46 nœuds, avant et après la perte d'une ligne.

Le script calcule la répartition avec le modèle du projet, puis écrit un fichier
TikZ que le rapport inclut directement (mêmes polices que le texte, virgule
décimale). Il ne modifie aucun module ni aucun résultat.

(a) Taux de charge M = |F|/F_max des lignes, demande uniforme P_D/P_C = 0,80.
(b) Même demande après la perte de la ligne 8 et un recalcul de la répartition.
    Le script vérifie que rien n'est délesté et qu'aucune autre ligne n'est
    saturée : l'exemple ne contient donc pas de défaillance supplémentaire.

Exemple :
    python scripts/20_figure_arbre_46.py --sortie figures/20_figure_arbre_46/fig_arbre_46.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from cascade_entropy.carreras import ConfigurationCarreras, configuration_arbre
from cascade_entropy.cascade import _redispatch
from cascade_entropy.dispatch import DEPARTAGE_EXTERIEUR_DABORD, SEUIL_SATURATION, demande_uniforme

LARGEUR, HAUTEUR = 7.0, 3.9          # cm, un arbre
DECALAGE = 7.7                       # cm, entre les deux arbres
CARTE = matplotlib.colormaps["YlOrRd"]


def repartition(c: ConfigurationCarreras, rapport: float, perdue: int | None = None) -> tuple[np.ndarray, float]:
    """Taux de charge des lignes (NaN pour la ligne perdue) et délestage total, à P_D/P_C = ``rapport``."""
    hors_service = np.zeros(c.reseau.n_lignes, dtype=bool)
    if perdue is not None:
        hors_service[perdue] = True
    s = _redispatch(c.reseau, demande_uniforme(c.reseau, rapport * c.p_c), c.limites, c.puissance_max,
                    hors_service, DEPARTAGE_EXTERIEUR_DABORD)
    m = np.array(s.taux_de_charge, dtype=float)
    m[hors_service] = np.nan
    return m, float(s.delestage_total)


def aval(c: ConfigurationCarreras, ligne: int) -> list[int]:
    """Nœuds situés du côté de ``ligne`` opposé à la racine (l'îlot formé si elle est perdue)."""
    enfants: dict[int, list[int]] = {}
    for u, v in c.reseau.lignes.tolist():
        enfants.setdefault(u, []).append(v)
    pile, trouves = [int(c.reseau.lignes[ligne, 1])], []
    while pile:
        n = pile.pop()
        trouves.append(n)
        pile += enfants.get(n, [])
    return sorted(trouves)


def positions(c: ConfigurationCarreras) -> np.ndarray:
    """Coordonnées (cm) : feuilles régulièrement espacées, chaque parent centré sur ses enfants."""
    niveaux, lignes = c.reseau.niveaux, c.reseau.lignes
    xy = np.zeros((c.n_noeuds, 2))
    xy[:, 1] = -HAUTEUR * niveaux / niveaux.max()
    feuilles = np.flatnonzero(niveaux == niveaux.max())
    xy[feuilles, 0] = np.linspace(0, LARGEUR, feuilles.size)
    for n in range(c.n_noeuds - 1, -1, -1):
        enfants = lignes[lignes[:, 0] == n, 1]
        if enfants.size:
            xy[n, 0] = xy[enfants, 0].mean()
    return xy


def couleur(m: float) -> str:
    """Couleur TikZ d'un taux de charge ; la teinte la plus pâle est évitée, car elle se voit mal."""
    r, v, b, _ = CARTE(0.18 + 0.82 * float(np.clip(m, 0, 1)), bytes=True)
    return f"{{rgb,255:red,{int(r)};green,{int(v)};blue,{int(b)}}}"


def code_tikz(c: ConfigurationCarreras, rapport: float, perdue: int) -> str:
    """Code TikZ complet de la figure. Refuse un exemple avec délestage ou nouvelle ligne saturée."""
    etats = [repartition(c, rapport), repartition(c, rapport, perdue)]
    for m, delestage in etats:
        if abs(delestage) > 1e-6 * c.p_c or np.nanmax(m) >= SEUIL_SATURATION:
            raise ValueError("L'exemple doit rester sans délestage ni ligne saturée.")
    xy, r = positions(c), c.reseau
    generateurs = set(r.generateurs.tolist())
    L = ["% Écrit par scripts/20_figure_arbre_46.py : ne pas modifier à la main.",
         "\\begin{tikzpicture}[x=1cm,y=1cm,font=\\footnotesize]"]
    titres = ("(a) Avant la perte de la ligne %d" % perdue, "(b) Après la perte de la ligne %d" % perdue)
    for k, (m, _) in enumerate(etats):
        p = xy + [k * DECALAGE, 0]
        L.append(f"\\node[font=\\small\\bfseries] at ({k * DECALAGE + LARGEUR / 2:.2f},0.6) {{{titres[k]}}};")
        if k == 1:
            ilot = p[aval(c, perdue)]
            (x0, y0), (x1, y1) = ilot.min(axis=0) - 0.17, ilot.max(axis=0) + 0.17
            L.append(f"\\draw[dashed,blue!50!black,fill=blue!7] ({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});")
        for e, (u, v) in enumerate(r.lignes.tolist()):
            bouts = f"({p[u, 0]:.3f},{p[u, 1]:.3f}) -- ({p[v, 0]:.3f},{p[v, 1]:.3f})"
            if np.isnan(m[e]):
                L.append(f"\\draw[black,dashed,line width=1.2pt] {bouts};")
            else:
                L.append(f"\\draw[draw={couleur(m[e])},line width={0.9 + 1.6 * m[e]:.2f}pt] {bouts};")
        for n in range(c.n_noeuds):
            forme = ("[fill=orange!75!black] ({:.3f},{:.3f}) rectangle +(0.17,0.17);".format(*(p[n] - 0.085))
                     if n in generateurs else "[fill=blue!45!black] ({:.3f},{:.3f}) circle (0.06);".format(*p[n]))
            L.append("\\path" + forme)
        for e in ((0, 1, 2, perdue, r.n_lignes - 1) if k == 0 else (perdue,)):
            u, v = r.lignes[e]
            x, y = (p[u] + p[v]) / 2
            cote = -1 if p[v, 0] < p[u, 0] - 1e-9 else 1
            ancre = "south east" if cote < 0 else "south west"
            texte = f"\\textbf{{{e}}}" if e == perdue else str(e)
            L.append(f"\\node[anchor={ancre},inner sep=1.5pt] at ({x:.3f},{y:.3f}) {{{texte}}};")
    x = DECALAGE + LARGEUR + 0.75                       # échelle de couleurs
    pas = 50
    for i in range(pas):
        L.append(f"\\fill[fill={couleur((i + 0.5) / pas)}] ({x:.2f},{-HAUTEUR + HAUTEUR * i / pas:.3f}) "
                 f"rectangle +(0.25,{HAUTEUR / pas + (0.01 if i < pas - 1 else 0):.3f});")
    L.append(f"\\draw ({x:.2f},{-HAUTEUR}) rectangle +(0.25,{HAUTEUR});")
    for i in range(6):
        y = -HAUTEUR + HAUTEUR * i / 5
        L.append(f"\\draw ({x + 0.25:.2f},{y:.3f}) -- +(0.08,0) node[right,inner sep=2pt] "
                 f"{{${f'{i / 5:.1f}'.replace('.', '{,}') if 0 < i < 5 else i // 5}$}};")
    L.append(f"\\node[rotate=90] at ({x + 1.15:.2f},{-HAUTEUR / 2}) {{taux de charge $M=|F|/F^{{\\max}}$}};")
    y = -HAUTEUR - 0.6                                  # légende
    L += [f"\\path[fill=blue!45!black] (2.6,{y}) circle (0.06);", f"\\node[right] at (2.7,{y}) {{charge}};",
          f"\\path[fill=orange!75!black] (4.6,{y - 0.085}) rectangle +(0.17,0.17);",
          f"\\node[right] at (4.8,{y}) {{générateur}};",
          f"\\draw[black,dashed,line width=1.2pt] (7.3,{y}) -- +(0.6,0);",
          f"\\node[right] at (7.95,{y}) {{ligne perdue}};",
          f"\\draw[dashed,blue!50!black,fill=blue!7] (10.7,{y - 0.12}) rectangle +(0.5,0.24);",
          f"\\node[right] at (11.25,{y}) {{îlot}};", "\\end{tikzpicture}"]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    p = argparse.ArgumentParser(description="Figure 1 du rapport : arbre de 46 nœuds, en TikZ.")
    p.add_argument("--sortie", type=Path, required=True, help="fichier .tex à écrire")
    p.add_argument("--rapport", type=float, default=0.80, help="demande relative P_D/P_C")
    p.add_argument("--ligne", type=int, default=8, help="ligne perdue dans le panneau (b)")
    a = p.parse_args(argv)
    if a.sortie.exists():
        raise FileExistsError(f"{a.sortie} existe déjà.")
    code = code_tikz(configuration_arbre(46), a.rapport, a.ligne)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    a.sortie.write_text(code, encoding="utf-8", newline="\n")
    print(f"Écrit : {a.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
