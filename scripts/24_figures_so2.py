"""
Figures de SO2 du rapport : exposant de Hurst, cycles et, en option, les deux régimes.

Le script lit les tableaux déjà produits par `08_analyse_so2.py` et écrit deux
fichiers TikZ, inclus directement par le rapport, plus un CSV de sensibilité.
Il NE SIMULE RIEN et ne recalcule aucun exposant.

Deux analyses du même run sont nécessaires :
  --principal  lignes tombées les jours de blackout seulement (`--lignes blackout`),
               définition de Carreras 2004, p. 646 (« during a blackout ») ;
  --temoin     lignes tombées de toutes les journées (`--lignes toutes`), gardées
               comme contrôle de sensibilité.
La convention du premier dossier est vérifiée dans son metadata.json.

Hurst : échelles longues seulement (600 à 25 000 jours). La bande grise réunit
les intervalles à 95 % des copies mélangées des trois tailles de réseau.

Avec --regimes, le script écrit aussi la fréquence des blackouts et le nombre
moyen de lignes tombées par blackout en fonction de G.

Exemple (PowerShell) :
    python scripts\\24_figures_so2.py --principal so2-G-scan-blackout --temoin so2-G-scan --sortie figures\\24_figures_so2 --regimes
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from cascade_entropy.chemins import DOSSIER_DATA

DOSSIER_08 = DOSSIER_DATA / "08_analyse_so2"
# Taille du réseau : (couleur rgb, forme de la marque).
STYLES = {46: ("31,119,180", "circle"), 94: ("217,95,2", "rectangle"),
          190: ("27,120,55", "triangle")}
LARGEUR, HAUTEUR = 3.3, 3.0          # cm, un panneau
G_LOG = (math.log10(0.085), math.log10(2.35))
H_MAX = 0.7
H_LIGNES_PUBLIE = (0.2, 0.4)          # Carreras 2004, p. 647


def lire(dossier: Path, nom: str) -> list[dict]:
    """Tableau CSV d'une analyse, ou un message clair s'il manque."""
    chemin = dossier / nom
    if not chemin.is_file():
        raise SystemExit(f"Fichier introuvable : {chemin}")
    with chemin.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verifier_convention(dossier: Path) -> None:
    """Refuse un dossier principal qui n'a pas été analysé avec `--lignes blackout`."""
    chemin = dossier / "metadata.json"
    if not chemin.is_file():
        raise SystemExit(f"Fichier introuvable : {chemin}")
    parametres = json.loads(chemin.read_text("utf-8")).get("parametres", {})
    if parametres.get("lignes") != "blackout":
        raise SystemExit(f"{dossier.name} : analyse faite avec --lignes "
                         f"{parametres.get('lignes', 'toutes')}, « blackout » attendu.")


def hurst_long(lignes: list[dict], serie: str) -> dict[int, list[tuple[float, float, float, float]]]:
    """Par taille : (G, H, bas, haut) aux échelles longues, G croissant."""
    resultat: dict[int, list] = {}
    for l in lignes:
        if l["serie"] == serie and l["plage"] == "long":
            resultat.setdefault(int(l["n_noeuds"]), []).append(tuple(
                float(l[c]) for c in ("G", "H", "H_melange_bas", "H_melange_haut")))
    if not resultat:
        raise SystemExit(f"Aucune valeur aux échelles longues pour {serie}.")
    return {n: sorted(v) for n, v in sorted(resultat.items())}


def bande(cas: dict[int, list]) -> list[tuple[float, float, float]]:
    """Enveloppe (G, bas, haut) des intervalles de mélange des trois tailles."""
    par_G: dict[float, list] = {}
    for valeurs in cas.values():
        for G, _, bas, haut in valeurs:
            par_G.setdefault(G, []).append((bas, haut))
    return [(G, min(b for b, _ in v), max(h for _, h in v)) for G, v in sorted(par_G.items())]


def sensibilite(principal: list[dict], temoin: list[dict]) -> list[dict]:
    """H long des lignes tombées selon la convention, un cas par ligne."""
    a, b = (hurst_long(t, "n_lignes_tombees") for t in (principal, temoin))
    lignes = []
    for n in a:
        toutes = {G: H for G, H, _, _ in b.get(n, [])}
        for G, H, bas, haut in a[n]:
            if G not in toutes:
                raise SystemExit(f"Cas absent du témoin : {n} nœuds, G = {G:g}.")
            lignes.append({"n_noeuds": n, "G": G, "H_blackout": H,
                           "melange_bas": bas, "melange_haut": haut, "H_toutes": toutes[G]})
    return lignes


def _fr(v: float) -> str:
    return f"{v:g}".replace(".", "{,}")


def _x(G: float) -> float:
    return (math.log10(G) - G_LOG[0]) / (G_LOG[1] - G_LOG[0]) * LARGEUR


def _cadre(titre: str, y_max: float, graduations: list[float], etiquettes: bool) -> list[str]:
    """Axes d'un panneau : G en échelle logarithmique, ordonnée linéaire depuis 0."""
    L = []
    for v in graduations:
        y = v / y_max * HAUTEUR
        L.append(f"\\draw[black!12] (0,{y:.3f}) -- +({LARGEUR},0);")
        if etiquettes:
            L.append(f"\\node[left,inner sep=2pt] at (0,{y:.3f}) {{${_fr(v)}$}};")
    for G in (0.1, 0.25, 0.5, 1, 2):
        L.append(f"\\draw ({_x(G):.3f},0) -- +(0,0.08);")
        L.append(f"\\node[below,inner sep=2pt] at ({_x(G):.3f},0) {{${_fr(G)}$}};")
    L.append(f"\\draw (0,0) rectangle ({LARGEUR},{HAUTEUR});")
    L.append(f"\\node[above,font=\\scriptsize\\bfseries] at ({LARGEUR / 2},{HAUTEUR}) {{{titre}}};")
    L.append(f"\\node at ({LARGEUR / 2},-0.62) {{$G$}};")
    return L


def _marque(n: int, x: float, y: float) -> str:
    """Marque pleine d'une taille de réseau (chemins simples, sans bibliothèque TikZ)."""
    rvb, forme = STYLES[n]
    remplir = "\\fill[fill={rgb,255:red,%s;green,%s;blue,%s}] " % tuple(rvb.split(","))
    if forme == "circle":
        return remplir + f"({x:.3f},{y:.3f}) circle (0.06);"
    if forme == "rectangle":
        return remplir + f"({x - 0.053:.3f},{y - 0.053:.3f}) rectangle ({x + 0.053:.3f},{y + 0.053:.3f});"
    return remplir + (f"({x - 0.07:.3f},{y - 0.045:.3f}) -- ({x + 0.07:.3f},{y - 0.045:.3f})"
                      f" -- ({x:.3f},{y + 0.08:.3f}) -- cycle;")


ENTETE = "% Écrit par scripts/24_figures_so2.py : ne pas modifier à la main.\n"
DEBUT = "\\begin{tikzpicture}[x=1cm,y=1cm,font=\\scriptsize]"


def tikz_hurst(lignes: list[dict]) -> str:
    """H aux échelles longues, délestage puis lignes tombées."""
    L = [DEBUT]
    panneaux = (("(a) Délestage", "fraction_delestee"),
                ("(b) Lignes tombées", "n_lignes_tombees"))
    for k, (titre, serie) in enumerate(panneaux):
        cas = hurst_long(lignes, serie)
        inconnues = set(cas) - set(STYLES)
        if inconnues:
            raise SystemExit(f"Taille sans style : {sorted(inconnues)}.")
        L.append(f"\\begin{{scope}}[xshift={k * (LARGEUR + 0.35):.2f}cm]")
        def cy(h):
            return h / H_MAX * HAUTEUR
        env = bande(cas)
        contour = [(_x(G), cy(h)) for G, _, h in env] + [(_x(G), cy(b)) for G, b, _ in reversed(env)]
        if serie == "n_lignes_tombees":
            bas, haut = H_LIGNES_PUBLIE
            L.append(f"\\fill[orange!22] (0,{cy(bas):.3f}) rectangle ({LARGEUR},{cy(haut):.3f});")
            L.append(f"\\node[anchor=north west,inner sep=2pt] at (0,{cy(haut):.3f}) {{article}};")
        L.append("\\fill[black!18] " + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in contour) + " -- cycle;")
        L += _cadre(titre, H_MAX, [0, 0.2, 0.4, 0.6], k == 0)
        L.append(f"\\node[anchor=south east,inner sep=2pt] at ({LARGEUR - 0.05},{cy(env[-1][2]):.3f}) {{mélanges}};")
        for n, valeurs in cas.items():
            rvb = "{rgb,255:red,%s;green,%s;blue,%s}" % tuple(STYLES[n][0].split(","))
            L.append(f"\\draw[draw={rvb},line width=0.8pt] "
                     + " -- ".join(f"({_x(G):.3f},{cy(H):.3f})" for G, H, _, _ in valeurs) + ";")
            L += [_marque(n, _x(G), cy(H)) for G, H, _, _ in valeurs]
        L.append("\\end{scope}")
    L.append(f"\\node[rotate=90] at (-0.72,{HAUTEUR / 2}) {{exposant de Hurst $H$}};")
    for i, n in enumerate(sorted(cas)):
        x = 1.0 + 2.0 * i
        L.append(_marque(n, x, HAUTEUR + 0.62))
        L.append(f"\\node[right,inner sep=3pt] at ({x},{HAUTEUR + 0.62}) {{{n} nœuds}};")
    return ENTETE + "\n".join(L + ["\\end{tikzpicture}"]) + "\n"


def tikz_cycle(cas: list[dict]) -> str:
    """Période des lignes tombées et intervalle entre ajouts de production."""
    L = [DEBUT]
    panneaux = (("(a) Lignes tombées", "periode_lignes_mesuree", "periode_lignes_predite",
                 1500.0, [0, 500, 1000, 1500]),
                ("(b) Production", "intervalle_mises_a_niveau_mesure",
                 "intervalle_mises_a_niveau_predit", 40.0, [0, 10, 20, 30, 40]))
    for k, (titre, mesure, prevu, y_max, graduations) in enumerate(panneaux):
        L.append(f"\\begin{{scope}}[xshift={k * (LARGEUR + 0.7):.2f}cm]")
        L += _cadre(titre, y_max, graduations, True)
        points = sorted((float(l["G"]), float(l[prevu]), int(l["n_noeuds"]), float(l[mesure])) for l in cas)
        if any(m > y_max for *_, m in points):
            raise SystemExit(f"{titre} : valeur hors du cadre (> {y_max:g} jours).")
        courbe = sorted({(G, p) for G, p, _, _ in points})
        L.append("\\draw[densely dashed,line width=0.7pt] " + " -- ".join(
            f"({_x(G):.3f},{p / y_max * HAUTEUR:.3f})" for G, p in courbe) + ";")
        for G, _, n, m in points:
            L.append(_marque(n, _x(G) + {46: -0.07, 94: 0.0, 190: 0.07}[n], m / y_max * HAUTEUR))
        L.append("\\end{scope}")
    L.append(f"\\node[rotate=90] at (-0.85,{HAUTEUR / 2}) {{durée (jours)}};")
    y = HAUTEUR + 0.62
    for i, n in enumerate(sorted({int(l["n_noeuds"]) for l in cas})):
        L.append(_marque(n, 0.1 + 1.65 * i, y))
        L.append(f"\\node[right,inner sep=3pt] at ({0.1 + 1.65 * i:.2f},{y}) {{{n} nœuds}};")
    L.append(f"\\draw[densely dashed,line width=0.7pt] (5.05,{y}) -- +(0.55,0);")
    L.append(f"\\node[right,inner sep=3pt] at (5.6,{y}) {{prédiction}};")
    return ENTETE + "\n".join(L + ["\\end{tikzpicture}"]) + "\n"


def tikz_regimes(cas: list[dict]) -> str:
    """Fréquence des blackouts (échelle logarithmique) et lignes tombées par blackout."""
    manquantes = {"blackouts_par_300j", "lignes_par_blackout"} - set(cas[0])
    if manquantes:
        raise SystemExit(f"Colonnes absentes de cas.csv : {', '.join(sorted(manquantes))}.")
    F_MIN, F_MAX, L_MAX = 1.0, 300.0, 10.0

    def y_frequence(v: float) -> float:
        return math.log10(v / F_MIN) / math.log10(F_MAX / F_MIN) * HAUTEUR

    def y_lignes(v: float) -> float:
        return v / L_MAX * HAUTEUR

    L = [DEBUT]
    panneaux = (("(a) Fréquence", "blackouts_par_300j", y_frequence, F_MIN, F_MAX, []),
                ("(b) Lignes par blackout", "lignes_par_blackout", y_lignes, 0.0, L_MAX, [0, 2, 4, 6, 8, 10]))
    tailles = sorted({int(l["n_noeuds"]) for l in cas})
    for k, (titre, cle, cy, v_min, v_max, graduations) in enumerate(panneaux):
        L.append(f"\\begin{{scope}}[xshift={k * (LARGEUR + 0.7):.2f}cm]")
        L += _cadre(titre, L_MAX, graduations, True)
        if k == 0:
            for v in (1, 10, 100):
                L.append(f"\\draw[black!12] (0,{cy(v):.3f}) -- +({LARGEUR},0);")
                L.append(f"\\node[left,inner sep=2pt] at (0,{cy(v):.3f}) {{${v}$}};")
        L.append(f"\\draw[densely dashed,black!55] ({_x(1):.3f},0) -- +(0,{HAUTEUR});")
        for n in tailles:
            points = sorted((float(l["G"]), float(l[cle])) for l in cas if int(l["n_noeuds"]) == n)
            if any(not v_min <= v <= v_max for _, v in points):
                raise SystemExit(f"{titre} : valeur hors du cadre ({v_min:g} à {v_max:g}).")
            rvb = "{rgb,255:red,%s;green,%s;blue,%s}" % tuple(STYLES[n][0].split(","))
            L.append(f"\\draw[draw={rvb},line width=0.8pt] "
                     + " -- ".join(f"({_x(G):.3f},{cy(v):.3f})" for G, v in points) + ";")
            L += [_marque(n, _x(G), cy(v)) for G, v in points]
        L.append("\\end{scope}")
    L.append(f"\\node[rotate=90] at (-0.72,{HAUTEUR / 2}) {{blackouts par 300 jours}};")
    for i, n in enumerate(tailles):
        L.append(_marque(n, 1.0 + 2.0 * i, HAUTEUR + 0.62))
        L.append(f"\\node[right,inner sep=3pt] at ({1.0 + 2.0 * i},{HAUTEUR + 0.62}) {{{n} nœuds}};")
    return ENTETE + "\n".join(L + ["\\end{tikzpicture}"]) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    p = argparse.ArgumentParser(description="Figures de SO2 du rapport, en TikZ.")
    p.add_argument("--principal", required=True, help="analyse 08 faite avec --lignes blackout")
    p.add_argument("--temoin", required=True, help="analyse 08 faite sur toutes les journées")
    p.add_argument("--sortie", type=Path, required=True, help="dossier de sortie")
    p.add_argument("--regimes", action="store_true",
                   help="écrire aussi fig_so2_regimes.tex (fréquence et taille des blackouts)")
    a = p.parse_args(argv)
    principal, temoin = DOSSIER_08 / a.principal, DOSSIER_08 / a.temoin
    verifier_convention(principal)
    hurst, cas = lire(principal, "hurst.csv"), lire(principal, "cas.csv")
    lignes = sensibilite(hurst, lire(temoin, "hurst.csv"))
    sorties = {"fig_so2_hurst.tex": tikz_hurst(hurst), "fig_so2_cycle.tex": tikz_cycle(cas)}
    if a.regimes:
        sorties["fig_so2_regimes.tex"] = tikz_regimes(cas)
    for nom in (*sorties, "sensibilite_hurst_lignes.csv"):
        if (a.sortie / nom).exists():
            raise FileExistsError(f"{a.sortie / nom} existe déjà.")
    a.sortie.mkdir(parents=True, exist_ok=True)
    for nom, texte in sorties.items():
        (a.sortie / nom).write_text(texte, encoding="utf-8", newline="\n")
    with (a.sortie / "sensibilite_hurst_lignes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    for l in lignes:
        print(f"{l['n_noeuds']:>3} nœuds, G = {l['G']:<4g} : H = {l['H_blackout']:.2f} "
              f"(toutes les journées : {l['H_toutes']:.2f})")
    print(f"Écrit dans {a.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
