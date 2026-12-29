"""
Figure 12 du rapport : distributions des tailles de pannes, article et modèle.

Le script place côte à côte, sur les mêmes axes :
  (a) les trois courbes de la Fig. 12 de Carreras et al. (2002), RELEVÉES À L'ŒIL
      sur l'image de l'article. Ce ne sont pas les données des auteurs ;
  (b) les distributions du modèle, tirées des runs déjà enregistrés de
      `05_reproduction_carreras.py` (382 nœuds, 60 000 journées par demande).

Il NE SIMULE RIEN et ne modifie aucun résultat. Il écrit un fichier TikZ, inclus
directement par le rapport (vectoriel, mêmes polices, virgule décimale), et un
CSV des chiffres cités.

Deux conventions de reconstruction, car l'article reste ambigu :
  - taille d'une panne = puissance délestée / demande DU JOUR, toujours dans [0, 1]
    comme l'axe publié (`fraction_delestee_realisee`) ;
  - densité parmi les seules journées avec délestage : l'aire des courbes
    publiées est proche de 1.

Lecture graphique : axes calés sur les graduations (1e-3 à 1 et 1e-2 à 1e3 ;
543 x 680 pixels), points posés au centre du trait. Le pic isolé près de 0,008
de la courbe 0,77 est ignoré : il est trop étroit pour changer l'aire.

Exemple :
    python scripts/21_comparaison_fig12_carreras.py --sortie figures/21_comparaison_fig12_carreras
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

# r = P_D/P_C publié : (taille de la panne, densité de probabilité).
PUBLIE: dict[float, list[tuple[float, float]]] = {
    0.308: [
        (0.00101, 104), (0.00119, 107), (0.00156, 126), (0.00206, 140), (0.00266, 171), (0.00303, 176),
        (0.00336, 156), (0.00355, 133), (0.00386, 111), (0.00426, 98), (0.00442, 81.4), (0.00461, 67.9),
        (0.00487, 55.8), (0.00535, 50.1), (0.0059, 42.1), (0.00629, 35.1), (0.00735, 31.2), (0.00921,
        29.3), (0.0105, 26.5), (0.0116, 22.2), (0.0123, 18.4), (0.013, 15.2), (0.0138, 13.1), (0.0158,
        11.3), (0.0173, 9.53), (0.0189, 7.87), (0.0206, 6.64), (0.0236, 5.9), (0.0259, 5.04), (0.0278,
        4.13), (0.0297, 3.53), (0.0319, 2.9), (0.0346, 2.43), (0.0381, 2), (0.0418, 1.63), (0.044,
        1.39), (0.0477, 1.17), (0.0513, 0.964), (0.054, 0.814), (0.0553, 0.664), (0.0582, 0.564),
        (0.0597, 0.463), (0.0629, 0.38),
    ],
    0.77: [
        (0.00101, 31.7), (0.00124, 38.4), (0.00144, 35.3), (0.00167, 41.3), (0.00196, 50.4), (0.00212,
        39.1), (0.00246, 51.8), (0.00271, 43), (0.00315, 54.8), (0.00355, 47.6), (0.00378, 56.4),
        (0.0041, 53.3), (0.00442, 49), (0.00461, 38), (0.00513, 39.1), (0.00582, 33), (0.00637, 27.1),
        (0.00711, 32.1), (0.00767, 24.9), (0.00853, 20.8), (0.0094, 22.2), (0.0103, 21.2), (0.0117,
        23.5), (0.013, 21), (0.0146, 20.8), (0.0172, 15.1), (0.0203, 12.3), (0.0236, 11), (0.0268,
        8.91), (0.0311, 9.01), (0.0331, 6.79), (0.0384, 7.19), (0.0427, 4.98), (0.0485, 3.97), (0.0517,
        4.33), (0.0575, 3.08), (0.0613, 3.26), (0.0681, 2.39), (0.0726, 2.6), (0.079, 2.6), (0.0898,
        1.7), (0.0998, 1.66), (0.113, 1.04), (0.124, 1.21), (0.131, 0.866), (0.144, 1.15), (0.159,
        0.818), (0.168, 0.653), (0.177, 0.752), (0.205, 0.479), (0.245, 0.323), (0.27, 0.173), (0.301,
        0.11), (0.388, 0.0389),
    ],
    1.54: [
        (0.00152, 3.19), (0.00179, 3.3), (0.00215, 3.53), (0.00266, 3.76), (0.00308, 3.91), (0.00358,
        4.18), (0.00403, 3.78), (0.00471, 3.34), (0.00535, 3.08), (0.00608, 2.79), (0.00705, 2.6),
        (0.008, 2.45), (0.00928, 2.26), (0.0108, 2.1), (0.0122, 2), (0.0139, 2), (0.0161, 2.07),
        (0.0179, 1.69), (0.0191, 1.44), (0.0208, 1.2), (0.0241, 1.02), (0.0274, 0.866), (0.0318, 0.731),
        (0.0361, 0.617), (0.0418, 0.512), (0.0475, 0.428), (0.0551, 0.378), (0.0626, 0.317), (0.0726,
        0.262), (0.0825, 0.22), (0.0956, 0.186), (0.109, 0.168), (0.126, 0.148), (0.143, 0.129), (0.16,
        0.108), (0.181, 0.0906), (0.205, 0.0744), (0.233, 0.0809), (0.273, 0.0964), (0.304, 0.11),
        (0.334, 0.159), (0.349, 0.194), (0.367, 0.272), (0.376, 0.341), (0.386, 0.479), (0.431, 0.672),
        (0.453, 1.06), (0.5, 1.4), (0.522, 1.96), (0.58, 2.08), (0.659, 1.75), (0.748, 1.91), (0.849,
        1.86), (0.894, 1.48), (0.917, 1.06), (0.94, 0.711), (0.952, 0.465),
    ],
}

RUNS = ("fig12-N382-bas", "fig12-N382")
N_NOEUDS = 382
# (r publié, r du modèle, couleur RVB, style TikZ)
COURBES = ((0.308, 0.433587, "0,114,178", "densely dotted"),
           (0.77, 0.760222, "213,94,0", "solid"),
           (1.54, 1.011702, "51,51,51", "dashed"))
SEUIL_GRANDE_PANNE = 0.30
BORNES = np.logspace(-3, 0, 25)          # huit classes par décade
EFFECTIF_MIN = 5
LARGEUR, HAUTEUR, DECALAGE = 6.9, 5.2, 7.6                     # cm
X_LOG, Y_LOG = (-3, 0), (-2, 3)


def _script_05():
    """Module `05_figures_12_13.py`, dont on réutilise la lecture des runs."""
    chemin = Path(__file__).resolve().with_name("05_figures_12_13.py")
    spec = importlib.util.spec_from_file_location("figures_12_13", chemin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aire(x: np.ndarray, y: np.ndarray, debut: float, fin: float) -> float:
    """Aire sous la courbe entre ``debut`` et ``fin``, droite par morceaux en échelle log-log."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2 or np.any(np.diff(x) <= 0) or np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("Il faut au moins deux points positifs, en ordre croissant de taille.")
    a, b = max(debut, x[0]), min(fin, x[-1])
    if a >= b:
        return 0.0
    g = np.geomspace(a, b, 4001)
    f = np.exp(np.interp(np.log(g), np.log(x), np.log(y)))
    return float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(g)))


def densite(tailles: np.ndarray, bornes: np.ndarray = BORNES) -> tuple[np.ndarray, np.ndarray]:
    """
    Densité des tailles parmi les journées avec délestage.

    Les journées sans délestage sont exclues ; les pannes plus petites que la
    première borne comptent dans la normalisation, mais ne sont pas tracées. Une
    classe de moins de ``EFFECTIF_MIN`` pannes n'est pas retenue.
    """
    tailles = np.asarray(tailles, float)
    if not np.all(np.isfinite(tailles)) or tailles.min() < -1e-9 or tailles.max() > 1 + 1e-9:
        raise ValueError("Une taille doit être une fraction de la demande du jour, dans [0, 1].")
    pannes = tailles[tailles > 1e-12]
    if pannes.size == 0:
        raise ValueError("Aucune journée avec délestage.")
    effectifs, _ = np.histogram(pannes, bornes)
    garde = effectifs >= EFFECTIF_MIN
    centres = np.sqrt(bornes[1:] * bornes[:-1])
    return centres[garde], (effectifs / np.diff(bornes) / pannes.size)[garde]


def ecart_typique(r_publie: float, tailles: np.ndarray) -> float:
    """
    Écart typique entre les deux densités, en fraction (0,12 = 12 %).

    Exponentielle de la moyenne de |ln(modèle / article)| sur les classes de
    ``BORNES`` entièrement couvertes par la courbe publiée et contenant au moins
    ``EFFECTIF_MIN`` pannes, moins 1. La courbe publiée est une lecture graphique.
    """
    x, y = np.array(PUBLIE[r_publie]).T
    pannes = np.asarray(tailles, float)
    pannes = pannes[pannes > 1e-12]
    effectifs, _ = np.histogram(pannes, BORNES)
    rapports = [effectifs[i] / pannes.size / aire(x, y, u, v)
                for i, (u, v) in enumerate(zip(BORNES, BORNES[1:]))
                if u >= x[0] and v <= x[-1] and effectifs[i] >= EFFECTIF_MIN]
    if not rapports:
        raise ValueError("Aucune classe commune aux deux courbes.")
    return float(np.exp(np.mean(np.abs(np.log(rapports)))) - 1)


def tailles_du_modele() -> dict[float, np.ndarray]:
    """Tailles (délestage / demande du jour) de chaque demande de ``COURBES``, zéros compris."""
    s05, cas = _script_05(), {}
    for run in RUNS:
        for (n, r), series in s05.charger_run(run, s05.OBSERVABLES["realisee"])[1].items():
            if n == N_NOEUDS:
                cas[r] = series["fraction"]
    resultat = {}
    for _, r, _, _ in COURBES:
        proche = min(cas, key=lambda q: abs(q - r), default=None)
        if proche is None or abs(proche - r) > 1e-4:
            raise SystemExit(f"Demande r = {r} absente des runs {RUNS}.")
        resultat[r] = cas[proche]
    return resultat


def resume(modele: dict[float, np.ndarray]) -> list[dict]:
    """Chiffres cités dans le rapport, pour chaque paire de courbes."""
    lignes = []
    for publie, r, _, _ in COURBES:
        x, y = np.array(PUBLIE[publie]).T
        s = modele[r]
        pannes = s[s > 1e-12]
        lignes.append({
            "r_article": publie, "r_modele": r, "n_journees": s.size, "n_pannes": pannes.size,
            "aire_article": aire(x, y, 0, 1), "ecart_typique": ecart_typique(publie, s),
            "part_grandes_pannes_article": aire(x, y, SEUIL_GRANDE_PANNE, 1),
            "part_grandes_pannes_modele": float(np.mean(pannes > SEUIL_GRANDE_PANNE)),
            "taille_mediane_modele": float(np.median(pannes)),
            "taille_max_modele": float(pannes.max()),
        })
    return lignes


def _fr(v: float, decimales: int) -> str:
    return f"{v:.{decimales}f}".replace(".", "{,}")


def code_tikz(modele: dict[float, np.ndarray]) -> str:
    """Code TikZ des deux panneaux, sur les mêmes axes logarithmiques."""
    def cx(x):
        return (np.log10(x) - X_LOG[0]) / (X_LOG[1] - X_LOG[0]) * LARGEUR

    def cy(y):
        return (np.log10(y) - Y_LOG[0]) / (Y_LOG[1] - Y_LOG[0]) * HAUTEUR

    L = ["% Écrit par scripts/21_comparaison_fig12_carreras.py : ne pas modifier à la main.",
         "\\begin{tikzpicture}[x=1cm,y=1cm,font=\\footnotesize]"]
    titres = ("(a) Carreras \\emph{et al.} (2002), lecture graphique", "(b) Notre modèle")
    for k, titre in enumerate(titres):
        L.append(f"\\begin{{scope}}[xshift={k * DECALAGE}cm]")
        for e in range(X_LOG[0], X_LOG[1] + 1):
            L.append(f"\\draw[black!12] ({cx(10.0 ** e):.3f},0) -- +(0,{HAUTEUR});")
            L.append(f"\\node[below] at ({cx(10.0 ** e):.3f},-0.08) {{${'1' if e == 0 else f'10^{{{e}}}'}$}};")
            if e < X_LOG[1]:
                L += [f"\\draw ({cx(m * 10.0 ** e):.3f},0) -- +(0,{0.12 if m == 1 else 0.06});" for m in range(1, 10)]
        for e in range(Y_LOG[0], Y_LOG[1] + 1):
            L.append(f"\\draw[black!12] (0,{cy(10.0 ** e):.3f}) -- +({LARGEUR},0);")
            if k == 0:
                nom = {0: "1", 1: "10"}.get(e, f"10^{{{e}}}")
                L.append(f"\\node[left] at (-0.05,{cy(10.0 ** e):.3f}) {{${nom}$}};")
            if e < Y_LOG[1]:
                L += [f"\\draw (0,{cy(m * 10.0 ** e):.3f}) -- +({0.12 if m == 1 else 0.06},0);" for m in range(1, 10)]
        L.append(f"\\draw (0,0) rectangle ({LARGEUR},{HAUTEUR});")
        L.append(f"\\node[above,font=\\small\\bfseries] at ({LARGEUR / 2},{HAUTEUR}) {{{titre}}};")
        demande = "demande" if k == 0 else "demande du jour"      # l'article ne précise pas laquelle
        L.append(f"\\node at ({LARGEUR / 2},-0.85) {{taille de la panne (délestage / {demande})}};")
        for i, (publie, r, rvb, style) in enumerate(COURBES):
            x, y = np.array(PUBLIE[publie]).T if k == 0 else densite(modele[r])
            trait = f"draw={{rgb,255:red,{{}};green,{{}};blue,{{}}}},line width=1.1pt,{style}".replace(
                "{}", "%s") % tuple(rvb.split(","))
            points = " -- ".join(f"({a:.3f},{b:.3f})" for a, b in zip(cx(x), cy(y)))
            L.append(f"\\draw[{trait},line join=round] {points};")
            h = 0.95 - 0.36 * i
            L.append(f"\\draw[{trait}] (0.3,{h:.2f}) -- +(0.7,0);")
            valeur = _fr(publie, {0.308: 3}.get(publie, 2)) if k == 0 else _fr(r, 3)
            L.append(f"\\node[right,inner sep=2pt] at (1.05,{h:.2f}) {{$r={valeur}$}};")
        L.append("\\end{scope}")
    L.append(f"\\node[rotate=90] at (-1.0,{HAUTEUR / 2}) {{densité de probabilité}};")
    L.append("\\end{tikzpicture}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    p = argparse.ArgumentParser(description="Figure 12 du rapport : article et modèle, en TikZ.")
    p.add_argument("--sortie", type=Path, required=True, help="dossier où écrire le .tex et le .csv")
    a = p.parse_args(argv)
    tex, tableau = a.sortie / "fig_comparaison_carreras_fig12.tex", a.sortie / "chiffres.csv"
    for f in (tex, tableau):
        if f.exists():
            raise FileExistsError(f"{f} existe déjà.")
    modele = tailles_du_modele()
    code, lignes = code_tikz(modele), resume(modele)
    a.sortie.mkdir(parents=True, exist_ok=True)
    tex.write_text(code, encoding="utf-8", newline="\n")
    with tableau.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    for ligne in lignes:
        print(f"r = {ligne['r_article']} (article) et {ligne['r_modele']:.3f} (modèle) : "
              f"aire publiée {ligne['aire_article']:.2f} ; pannes de plus de {SEUIL_GRANDE_PANNE:.0%} "
              f"de la demande : {ligne['part_grandes_pannes_article']:.1%} contre "
              f"{ligne['part_grandes_pannes_modele']:.1%} ; écart typique {ligne['ecart_typique']:.0%}")
    print(f"Écrit : {tex}\nÉcrit : {tableau}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
