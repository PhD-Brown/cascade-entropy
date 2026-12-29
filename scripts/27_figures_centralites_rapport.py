"""
Second volet — figures et tableaux du rapport final sur les centralités.

Lit les résultats déjà enregistrés (lots 3 et 4, chronométrage) et écrit des
fragments LaTeX/TikZ. Aucune centralité nouvelle n'est définie et aucun
résultat enregistré n'est modifié.

Sorties (``figures/27_figures_centralites_rapport/``)
    fig_ctr_accord.tex       rho_S(T,K) et rho_S(F,K), douze réseaux, deux familles
    fig_ctr_tetes.tex        premiers nœuds d'IEEE 39 et d'IEEE 57 (intermédiarité)
    fig_ctr_robustesse.tex   Delta rho de l'intermédiarité, réactances perturbées
    fig_ctr_trajet.tex       transfert du nœud 13 au nœud 38 d'IEEE 57 selon T, F et K
    fig_ctr_temps.tex        temps médians de T, F et K selon la taille
    tab_ctr_spearman.tex     lignes du tableau des rho_S par réseau
    tab_ctr_recouvrement.tex lignes du tableau des recouvrements à 10 %
    tab_ctr_temps.tex        lignes du tableau des temps (médiane et quartiles)
    mesures_complementaires.csv
        par réseau : part des paires de nœuds reliées par plusieurs chemins
        minimaux (T et F), nœuds d'intermédiarité nulle hors feuilles, plus
        grand rapport C^K / k^F (la borne C^K <= k^F impose un rapport <= 1)

Exemple
-------
    python scripts/27_figures_centralites_rapport.py
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from cascade_entropy.centralites_noeuds import (
    _depuis_source,
    _voisinages,
    flux_transfert,
    fusionner_branches,
)
from cascade_entropy.classements_centralites import centralite_degre

RACINE = Path(__file__).resolve().parents[1]
DATA = RACINE / "data"
SORTIE = RACINE / "figures" / "27_figures_centralites_rapport"

NOMS = {"case14": "IEEE 14", "case24_ieee_rts": "RTS 24", "case30": "IEEE 30 modifié",
        "case_ieee30": "IEEE 30", "case39": "IEEE 39", "case57": "IEEE 57",
        "case59": "Australie 59", "case_RTS_GMLC": "RTS-GMLC", "case118": "IEEE 118",
        "case_ACTIVSg200": "ACTIVSg200", "case_ACTIVSg500": "ACTIVSg500",
        "case_ACTIVSg2000": "ACTIVSg2000"}
FAMILLES = ("degre", "vecteur_propre", "proximite", "intermediarite")
REFERENCES = ("proximite_K", "intermediarite_K")
BLEU = "{rgb,255:red,31;green,119;blue,180}"
ORANGE = "{rgb,255:red,217;green,95;blue,2}"
VERT = "{rgb,255:red,44;green,130;blue,80}"
GRIS = "black!55"
ENTETE = "% Écrit par scripts/27_figures_centralites_rapport.py : ne pas modifier à la main."


def lire(chemin: Path) -> list[dict[str, str]]:
    """Lignes d'un CSV, refusé s'il est vide."""
    with Path(chemin).open(encoding="utf-8", newline="") as f:
        lignes = list(csv.DictReader(f))
    if not lignes:
        raise ValueError(f"Fichier vide : {chemin}")
    return lignes


def fr(v: float, d: int) -> str:
    """Nombre à d décimales, virgule française, pour le mode mathématique."""
    if not math.isfinite(v):
        raise ValueError("Valeur manquante.")
    s = f"{v:.{d}f}"
    return ("0" + s[2:] if float(s) == 0 and s.startswith("-") else s).replace(".", "{,}")


def marque(forme: str, x: float, y: float, r: float = 0.085) -> str:
    """Marqueur propre à chaque version : T carré, F disque, K triangle."""
    if forme == "F":
        return f"\\fill[fill={BLEU}] ({x:.3f},{y:.3f}) circle ({r:.3f});"
    if forme == "T":
        return (f"\\draw[draw={ORANGE},fill=white,line width=0.8pt] ({x - r:.3f},{y - r:.3f}) "
                f"rectangle ({x + r:.3f},{y + r:.3f});")
    return (f"\\fill[fill={VERT}] ({x - 1.1 * r:.3f},{y - 0.8 * r:.3f}) -- "
            f"({x + 1.1 * r:.3f},{y - 0.8 * r:.3f}) -- ({x:.3f},{y + 1.2 * r:.3f}) -- cycle;")


def _debut(taille: str = "\\scriptsize") -> list[str]:
    return [ENTETE, f"\\begin{{tikzpicture}}[x=1cm,y=1cm,font={taille}]"]


def _fin(s: list[str]) -> str:
    return "\n".join(s + ["\\end{tikzpicture}"]) + "\n"


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def figure_accord(rho: dict[tuple[str, str, str], float], cas: list[str]) -> str:
    """Deux panneaux : pour chaque réseau, rho_S(T,K) relié à rho_S(F,K)."""
    pas, large, x_min, x_max = 0.36, 6.9, 0.45, 1.0
    haut = pas * len(cas)
    s = _debut()
    for i, c in enumerate(cas):
        s.append(f"\\node[left,inner sep=3pt] at (0,{haut - pas * (i + 0.5):.3f}) {{{NOMS[c]}}};")
    for p, (fam, titre) in enumerate((("proximite", "Proximité"), ("intermediarite", "Intermédiarité"))):
        x0 = p * (large + 0.6)

        def x(v: float) -> float:
            if not x_min <= v <= x_max:
                raise ValueError(f"rho = {v} hors de l'axe.")
            return x0 + large * (v - x_min) / (x_max - x_min)

        for i in range(0, len(cas), 2):
            y = haut - pas * (i + 1)
            s.append(f"\\fill[black!4] ({x0:.3f},{y:.3f}) rectangle +({large},{pas});")
        for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            s += [f"\\draw[black!15] ({x(t):.3f},0) -- +(0,{haut:.3f});",
                  f"\\node[below,inner sep=3pt] at ({x(t):.3f},0) {{${fr(t, 1)}$}};"]
        for i, c in enumerate(cas):
            y = haut - pas * (i + 0.5)
            t, f = (rho[c, f"{fam}_K", f"{fam}_{m}"] for m in "TF")
            s += [f"\\draw[draw={BLEU if f > t else ORANGE},line width=1.1pt,opacity=0.55] "
                  f"({x(t):.3f},{y:.3f}) -- ({x(f):.3f},{y:.3f});",
                  marque("T", x(t), y), marque("F", x(f), y, 0.08)]
        s += [f"\\draw ({x0:.3f},0) rectangle +({large},{haut:.3f});",
              f"\\node[above,font=\\small\\bfseries] at ({x0 + large / 2:.3f},{haut:.3f}) {{{titre}}};",
              f"\\node at ({x0 + large / 2:.3f},-0.62) {{corrélation de Spearman avec K}};"]
    y = haut + 0.72
    s += [marque("T", large - 2.2, y), f"\\node[right,inner sep=5pt] at ({large - 2.2:.3f},{y:.3f}) {{T : connexions}};",
          marque("F", large + 0.7, y), f"\\node[right,inner sep=5pt] at ({large + 0.7:.3f},{y:.3f}) {{F : chemins pondérés}};"]
    return _fin(s)


def premiers(noeuds: list[dict[str, str]], colonne: str, k: int) -> set[int]:
    """Indices des k premiers nœuds ; refusé si une égalité chevauche la limite."""
    rangs = np.array([float(r[f"rang_{colonne}"]) for r in noeuds])
    if int(np.sum(rangs <= k)) != k:
        raise ValueError(f"Égalité à la limite pour {colonne} et k = {k}.")
    return set(np.flatnonzero(rangs <= k).tolist())


def figure_tetes(reseaux: list[dict]) -> str:
    """Schémas côte à côte : sélection de T ou de F (plein) et de K (anneau)."""
    cote, saut = 3.95, 0.55
    y_min, y_max = (g(b for r in reseaux for _, b in r["positions"]) for g in (min, max))
    haut = cote * (y_max - y_min)
    s = _debut()
    p = 0
    for r in reseaux:
        for m, couleur in (("T", ORANGE), ("F", BLEU)):
            x0 = p * (cote + saut)
            q = [(x0 + cote * a, cote * (b - y_min)) for a, b in r["positions"]]
            s += [f"\\draw[black!30,line width=0.5pt] ({q[u][0]:.3f},{q[u][1]:.3f}) -- ({q[v][0]:.3f},{q[v][1]:.3f});"
                  for u, v in r["aretes"]]
            choix, ref = r[m], r["K"]
            for i, (a, b) in enumerate(q):
                if i in choix:
                    s.append(f"\\fill[fill={couleur}] ({a:.3f},{b:.3f}) circle (0.095);")
                else:
                    s.append(f"\\fill[fill=black!45] ({a:.3f},{b:.3f}) circle (0.035);")
                if i in ref:
                    s.append(f"\\draw[black,line width=0.9pt] ({a:.3f},{b:.3f}) circle (0.165);")
            s += [f"\\node[font=\\small\\bfseries] at ({x0 + cote / 2:.3f},{haut + 0.32:.3f}) {{{NOMS[r['cas']]}, {m}}};",
                  f"\\node at ({x0 + cote / 2:.3f},-0.42) {{{len(choix & ref)} nœuds retrouvés sur {len(ref)}}};"]
            p += 1
    y, x = -0.95, 2.2
    s += [f"\\draw[black,line width=0.9pt] ({x},{y}) circle (0.165);",
          f"\\node[right,inner sep=7pt] at ({x},{y}) {{premiers nœuds de K}};",
          f"\\fill[fill={ORANGE}] ({x + 4.2:.3f},{y}) circle (0.095);",
          f"\\node[right,inner sep=5pt] at ({x + 4.2:.3f},{y}) {{premiers nœuds de T}};",
          f"\\fill[fill={BLEU}] ({x + 8.4:.3f},{y}) circle (0.095);",
          f"\\node[right,inner sep=5pt] at ({x + 8.4:.3f},{y}) {{premiers nœuds de F}};"]
    return _fin(s)


# Transfert 13 -> 38 d'IEEE 57 : position (cm) des nœuds dessinés.
TRAJET_57 = {13: (0.0, 0.85), 38: (4.9, 0.85), 49: (2.45, 1.55), 14: (0.85, 0.0), 46: (1.95, 0.0),
             47: (2.95, 0.0), 48: (4.05, 0.0)}


def chemin_minimal(graphe, s: int, t: int, pondere: bool) -> list[int]:
    """Chemin minimal de s à t ; refusé s'il n'est pas unique."""
    _, sigma, pred, _ = _depuis_source(_voisinages(graphe), s, pondere)
    if sigma[t] != 1:
        raise ValueError("Le chemin minimal n'est pas unique.")
    chemin = [t]
    while chemin[-1] != s:
        chemin.append(pred[chemin[-1]][0])
    return chemin[::-1]


def figure_trajet(graphe, numeros: list[int], positions: dict[int, tuple[float, float]] = TRAJET_57,
                  depart: int = 13, arrivee: int = 38) -> str:
    """Trois panneaux : chemin de T, chemin de F et partage de Kirchhoff pour un même transfert."""
    indice = {num: i for i, num in enumerate(numeros)}
    s, t = indice[depart], indice[arrivee]
    x = {tuple(sorted((numeros[u], numeros[v]))): r for (u, v), r in zip(graphe.aretes.tolist(), graphe.reactances)}
    flux = {tuple(sorted((numeros[u], numeros[v]))): (f if numeros[u] < numeros[v] else -f)
            for (u, v), f in zip(graphe.aretes.tolist(), flux_transfert(graphe, s, t))}
    dessinees = [e for e in x if e[0] in positions and e[1] in positions]
    sortie = _debut()
    fleche = "-{Stealth[length=1.8mm]}"
    for p, (m, titre) in enumerate((("T", "T : connexions"), ("F", "F : coût minimal"), ("K", "K : Kirchhoff"))):
        x0 = 6.05 * p
        q = {n: (x0 + a, b) for n, (a, b) in positions.items()}
        retenues = {}
        if m != "K":
            c = [numeros[i] for i in chemin_minimal(graphe, s, t, m == "F")]
            if not set(c) <= set(positions):
                raise ValueError("Le chemin sort de la partie dessinée.")
            retenues = {tuple(sorted(e)): e for e in zip(c, c[1:])}
        sortie.append(f"\\node[font=\\small\\bfseries] at ({x0 + 2.45:.3f},2.75) {{{titre}}};")
        for n, (a, b) in q.items():
            sortie.append(f"\\node[circle,draw,fill={'black!12' if n in (depart, arrivee) else 'white'},"
                          f"minimum size=4.6mm,inner sep=0pt] (n{p}x{n}) at ({a:.3f},{b:.3f}) {{{n}}};")
        for e in dessinees:
            if m == "K":
                u, v = e if flux[e] >= 0 else e[::-1]
                part = abs(flux[e])
                style, texte = f"draw={BLEU},{fleche},line width={0.5 + 3 * part:.2f}pt", f"${fr(100 * part, 0)}\\,\\%$"
            elif e in retenues:
                u, v = retenues[e]
                style, texte = f"draw={BLEU},{fleche},line width=1.4pt", f"${fr(x[e], 2)}$"
            else:
                u, v = e
                style, texte = "draw=black!25,line width=0.6pt", ""
            place = "below,inner sep=2.5pt" if positions[e[0]][1] == positions[e[1]][1] else "fill=white,inner sep=0.8pt"
            noeud = f" node[midway,{place},font=\\tiny] {{{texte}}}" if texte else ""
            sortie.append(f"\\draw[{style}] (n{p}x{u}) --{noeud} (n{p}x{v});")
        if m == "K":
            reste = 1 - sum(f if e[0] == depart else -f for e, f in flux.items() if depart in e and e in dessinees)
            if reste > 1e-9:
                sortie.append(f"\\draw[draw={BLEU},{fleche},dashed,line width={0.5 + 3 * reste:.2f}pt] (n{p}x{depart}) "
                              f".. controls ({x0 + 0.9:.3f},2.65) and ({x0 + 4.0:.3f},2.65) .. node[midway,fill=white,"
                              f"inner sep=0.8pt,font=\\tiny] {{autres trajets}} (n{p}x{arrivee});")
            bas = "le transfert se partage entre plusieurs trajets"
        else:
            cout = sum(x[e] for e in retenues)
            k = len(retenues)
            bas = f"{k} arêtes, coût total de ${fr(cout, 2)}$"
        sortie.append(f"\\node at ({x0 + 2.45:.3f},-0.72) {{{bas}}};")
    return _fin(sortie)


def figure_robustesse(lignes: list[dict[str, float]]) -> str:
    """Delta rho nominal et intervalle à 95 % sous perturbation, un réseau par ligne."""
    pas, large, x_min, x_max = 0.34, 5.6, -0.07, 0.14
    haut = pas * len(lignes)

    def x(v: float) -> float:
        if not x_min <= v <= x_max:
            raise ValueError(f"Delta rho = {v} hors de l'axe.")
        return large * (v - x_min) / (x_max - x_min)

    s = _debut()
    for i in range(0, len(lignes), 2):
        s.append(f"\\fill[black!4] (0,{haut - pas * (i + 1):.3f}) rectangle +({large},{pas});")
    for t in (-0.05, 0.0, 0.05, 0.10):
        s += [f"\\draw[{'black!70' if t == 0 else 'black!15'}] ({x(t):.3f},0) -- +(0,{haut:.3f});",
              f"\\node[below,inner sep=3pt] at ({x(t):.3f},0) {{${fr(t, 2)}$}};"]
    for i, r in enumerate(lignes):
        y = haut - pas * (i + 0.5)
        couleur = BLEU if r["bas"] > 0 else ORANGE if r["haut"] < 0 else GRIS
        s += [f"\\node[left,inner sep=3pt] at (0,{y:.3f}) {{{NOMS[r['cas']]}}};",
              f"\\draw[draw={couleur},line width=1.6pt] ({x(r['bas']):.3f},{y:.3f}) -- ({x(r['haut']):.3f},{y:.3f});",
              f"\\draw[draw={couleur},fill=white,line width=0.9pt] ({x(r['nominal']):.3f},{y:.3f}) circle (0.075);"]
    s += [f"\\draw (0,0) rectangle ({large},{haut:.3f});",
          f"\\node at ({large / 2},-0.62) {{$\\Delta\\rho$ de l'intermédiarité}};",
          f"\\node[above,inner sep=3pt,text={ORANGE}] at ({x(-0.035):.3f},{haut:.3f}) {{T meilleur}};",
          f"\\node[above,inner sep=3pt,text={BLEU}] at ({x(0.07):.3f},{haut:.3f}) {{F meilleur}};"]
    return _fin(s)


def figure_temps(temps: dict[tuple[str, str], tuple[float, float, float]], tailles: dict[str, int]) -> str:
    """Temps médian (échelles logarithmiques) des trois modèles selon la taille."""
    large, haut = 6.2, 3.9
    lx, ly = (math.log10(11), math.log10(2700)), (-4.1, 1.45)

    def x(n: float) -> float:
        return large * (math.log10(n) - lx[0]) / (lx[1] - lx[0])

    def y(t: float) -> float:
        return haut * (math.log10(t) - ly[0]) / (ly[1] - ly[0])

    s = _debut()
    for e, nom in ((-4, "0,1\\,ms"), (-3, "1\\,ms"), (-2, "10\\,ms"), (-1, "0,1\\,s"), (0, "1\\,s"), (1, "10\\,s")):
        s += [f"\\draw[black!12] (0,{y(10.0 ** e):.3f}) -- +({large},0);",
              f"\\node[left,inner sep=2pt] at (0,{y(10.0 ** e):.3f}) {{{nom}}};"]
    for n in (14, 30, 57, 118, 200, 500, 2000):
        s += [f"\\draw ({x(n):.3f},0) -- +(0,0.08);", f"\\node[below,inner sep=2pt] at ({x(n):.3f},0) {{{n}}};"]
    cas = sorted(tailles, key=tailles.get)
    for m, couleur, trait in (("T", ORANGE, "dashed"), ("F", BLEU, "solid"), ("K", VERT, "densely dotted")):
        pts = [(x(tailles[c]), y(temps[c, m][0])) for c in cas]
        s.append(f"\\draw[draw={couleur},line width=0.9pt,{trait}] " + " -- ".join(f"({a:.3f},{b:.3f})" for a, b in pts) + ";")
        s += [marque(m, a, b, 0.07) for a, b in pts]
    s += [f"\\draw (0,0) rectangle ({large},{haut});", f"\\node at ({large / 2},-0.52) {{nombre de nœuds $N$}};"]
    for x0, m, nom in ((0.6, "T", "T"), (1.9, "F", "F"), (3.2, "K", "K")):
        s += [marque(m, x0, haut + 0.28), f"\\node[right,inner sep=5pt] at ({x0},{haut + 0.28:.3f}) {{{nom}}};"]
    return _fin(s)


# --------------------------------------------------------------------------
# Tableaux et mesures complémentaires
# --------------------------------------------------------------------------


def lignes_tableau(valeurs: dict[tuple[str, str, str], float], cas: list[str], echelle: float, d: int) -> str:
    """Une ligne par réseau : huit indicateurs face à chacune des deux références, puis la moyenne."""
    s = [ENTETE]
    colonnes = [(r, f"{f}_{m}") for r in REFERENCES for f in FAMILLES for m in "TF"]
    for c in cas:
        s.append(NOMS[c] + " & " + " & ".join(f"${fr(echelle * valeurs[c, r, i], d)}$" for r, i in colonnes) + " \\\\")
    s += ["\\midrule", "Moyenne & " + " & ".join(
        f"${fr(echelle * float(np.mean([valeurs[c, r, i] for c in cas])), d)}$" for r, i in colonnes) + " \\\\"]
    return "\n".join(s) + "\n"


def lignes_temps(configurations: list[dict], cas: list[str]) -> str:
    """Médiane [premier et troisième quartiles] en ms, pour chaque configuration et modèle."""
    def ms(v: float) -> str:
        v *= 1000
        return fr(v, 2 if v < 10 else 1 if v < 100 else 0)

    s = [ENTETE]
    for c in cas:
        cellules = [f"{'$' + ms(t[c, m][0]) + '$'} [${ms(t[c, m][1])}$ ; ${ms(t[c, m][2])}$]"
                    for t in configurations for m in "TFK"]
        s.append(NOMS[c] + " & " + " & ".join(cellules) + " \\\\")
    return "\n".join(s) + "\n"


def lire_graphe(dossier: Path, cas: str):
    """Graphe simple d'un cas, avec les conventions du script 14 (coût x tau, parallèles fusionnées)."""
    n = len(lire(dossier / f"{cas}_noeuds.csv"))
    on = [r for r in lire(dossier / f"{cas}_branches.csv") if r["en_service"] == "1"]
    return fusionner_branches(n, [(int(r["indice_a"]), int(r["indice_b"])) for r in on],
                              [float(r["x_pu"]) * (float(r["rapport"]) or 1.0) for r in on])


def part_paires_ex_aequo(graphe, pondere: bool) -> float:
    """Part des paires de nœuds reliées par au moins deux chemins minimaux."""
    voisins, n = _voisinages(graphe), graphe.n_noeuds
    total = sum(int(np.sum(_depuis_source(voisins, s, pondere)[1] > 1.5)) for s in range(n))
    return total / (n * (n - 1))


def mesures_complementaires(graphe, noeuds: list[dict[str, str]]) -> dict[str, float]:
    """Ex æquo des plus courts chemins, transits nuls hors feuilles et borne C^K <= k^F."""
    degre = centralite_degre(graphe)
    if len(noeuds) != graphe.n_noeuds or not np.array_equal(degre, [float(r["degre_T"]) for r in noeuds]):
        raise ValueError("Les nœuds enregistrés ne correspondent pas au graphe.")
    ck = np.array([float(r["proximite_K"]) for r in noeuds])
    nul = {m: int(np.sum((np.array([float(r[f"intermediarite_{m}"]) for r in noeuds]) < 1e-10) & (degre > 1)))
           for m in "TFK"}
    return {"part_paires_ex_aequo_T": part_paires_ex_aequo(graphe, False),
            "part_paires_ex_aequo_F": part_paires_ex_aequo(graphe, True),
            **{f"transit_nul_hors_feuilles_{m}": v for m, v in nul.items()},
            "max_proximite_K_sur_degre_F": float(np.max(ck / centralite_degre(graphe, True)))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--sortie", type=Path, default=SORTIE)
    a = p.parse_args(argv)
    lot4 = a.data / "19_comparaison_centralites" / "runs" / "lot4"
    lot1 = a.data / "13_reseaux_matpower" / "runs" / "lot3"
    synthese = a.data / "16_synthese_centralites" / "runs" / "lot3-synthese"
    a.sortie.mkdir(parents=True, exist_ok=True)

    comp = lire(lot4 / "comparaisons.csv")
    cas = list(dict.fromkeys(r["cas"] for r in comp))
    tailles = {r["cas"]: int(r["n_noeuds"]) for r in comp}
    rho, top = ({(r["cas"], r["reference"], r["indicateur"]): float(r[m]) for r in comp} for m in ("rho", "top_10"))
    noeuds = {c: lire(lot4 / "noeuds" / f"{c}.csv") for c in cas}
    graphes = {c: lire_graphe(lot1, c) for c in cas}

    reseaux = []
    for c in ("case39", "case57"):
        pos = [(float(r["x"]), float(r["y"])) for r in lire(synthese / "positions" / f"{c}.csv")]
        k = next(int(r["k_top_10"]) for r in comp if r["cas"] == c)
        reseaux.append({"cas": c, "positions": pos, "aretes": graphes[c].aretes.tolist(),
                        **{m: premiers(noeuds[c], f"intermediarite_{m}", k) for m in "TFK"}})
    robustesse = [{"cas": r["cas"], "nominal": float(r["delta_nominal"]), "bas": float(r["delta_p2_5"]),
                   "haut": float(r["delta_p97_5"])} for r in lire(synthese / "synthese_robustesse.csv")
                  if r["famille"] == "intermediarite" and r["ensemble"] == "tous"]
    temps = [{(r["cas"], r["modele"]): (float(r["mediane_s"]), float(r["q1_s"]), float(r["q3_s"]))
              for r in lire(a.data / "17_chronometrage_centralites" / "runs" / run / "resume_temps.csv")}
             for run in ("chrono-12-1thread", "chrono-12")]

    fichiers = {"fig_ctr_accord.tex": figure_accord(rho, cas), "fig_ctr_tetes.tex": figure_tetes(reseaux),
                "fig_ctr_robustesse.tex": figure_robustesse(robustesse),
                "fig_ctr_trajet.tex": figure_trajet(graphes["case57"], [int(r["noeud"]) for r in noeuds["case57"]]),
                "fig_ctr_temps.tex": figure_temps(temps[0], tailles),
                "tab_ctr_spearman.tex": lignes_tableau(rho, cas, 1.0, 2),
                "tab_ctr_recouvrement.tex": lignes_tableau(top, cas, 100.0, 1),
                "tab_ctr_temps.tex": lignes_temps(temps, cas)}
    for nom, texte in fichiers.items():
        (a.sortie / nom).write_text(texte, encoding="utf-8", newline="\n")
    lignes = [{"cas": c, "n_noeuds": tailles[c], **mesures_complementaires(graphes[c], noeuds[c])} for c in cas]
    with (a.sortie / "mesures_complementaires.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    print(f"{len(fichiers) + 1} fichiers écrits dans {a.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
