"""
Pentes des distributions de tailles de pannes de SO1 (section 3.3 du rapport).

Le script NE SIMULE RIEN : il relit les runs enregistrés de
`05_reproduction_carreras.py` (60 000 journées par cas) et les courbes publiées
relevées par `21_comparaison_fig12_carreras.py`. Trois analyses :

A. Pentes à PLAGE FIXE. La densité est estimée dans dix classes logarithmiques
   de la plage, puis ajustée par une droite en échelle log-log. La courbe publiée
   est traitée de la même façon (aire par classe). Plages choisies APRÈS examen
   des courbes, communes à l'article et au modèle :
     - faible demande : 0,003 à 0,06, entre le maximum de la densité et la fin de
       la courbe publiée ;
     - demande intermédiaire : 0,01 à 0,2, la partie décroissante qui précède la
       coupure de la courbe publiée.
B. ÉTENDUE d'une plage automatique (`analyse_series.plage_loi_puissance`) : rapport
   x_fin / x_debut de la plus longue suite de points de la fréquence cumulée où une
   droite log-log de pente inférieure à -0,1 donne R² >= 0,98, avec au moins 20
   pannes par point. Refaite pour plusieurs nombres de classes.
C. RAPPORT DE VRAISEMBLANCE entre loi de puissance et loi lognormale, les deux
   TRONQUÉES AUX MÊMES BORNES et ajustées sur les mêmes pannes. En u = ln(s), la
   lognormale tronquée est exp(m1 u + m2 u²) avec m2 <= 0, et la loi de puissance
   est le cas m2 = 0. Les modèles sont donc emboîtés : 2 ΔlnL suit, sous la loi de
   puissance, un mélange à parts égales de 0 et d'un χ² à un degré de liberté. Une
   petite valeur p écarte la loi de puissance pure ; elle ne démontre pas que la
   lognormale décrit parfaitement les données.

Taille d'une panne : délestage / demande du jour (retenue), ou / demande nominale
(sensibilité).

Exemple :
    python scripts/22_pentes_so1.py --sortie data/22_pentes_so1/v1
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

RUNS = ("fig12-N382-bas", "fig12-N382", "fig13-N46", "fig13-N94", "fig13-N190")
FAIBLE, INTERMEDIAIRE = (0.003, 0.06), (0.01, 0.2)
# (nom, N, r du modèle, plage, r publié ou None)
CAS_PENTES = (("faible", 382, 0.433587, FAIBLE, 0.308),
              ("intermediaire", 382, 0.760222, INTERMEDIAIRE, 0.77),
              ("rho055", 94, 0.880845, INTERMEDIAIRE, None),
              ("rho055", 190, 0.819462, INTERMEDIAIRE, None),
              ("rho055", 382, 0.794909, INTERMEDIAIRE, None))
CAS_RHO055 = tuple((n, r) for nom, n, r, _, _ in CAS_PENTES if nom == "rho055")
NOMBRES_DE_CLASSES = (20, 25, 30, 35, 40, 50)
CLASSES_PENTE = 10
SEUIL_PANNE = 1e-12


def _script(nom: str):
    chemin = Path(__file__).resolve().with_name(nom)
    spec = importlib.util.spec_from_file_location("s_" + chemin.stem, chemin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plage(plage: tuple[float, float]) -> tuple[float, float]:
    a, b = map(float, plage)
    if not 0 < a < b:
        raise ValueError(f"Plage invalide : {plage}.")
    return a, b


def pente_fixe(tailles: np.ndarray, plage: tuple[float, float], classes: int = CLASSES_PENTE) -> float:
    """Pente log-log de la densité des ``tailles`` dans ``plage``. Refuse une classe vide."""
    a, b = _plage(plage)
    bornes = np.geomspace(a, b, classes + 1)
    effectifs, _ = np.histogram(tailles, bornes)
    if np.any(effectifs == 0):
        raise ValueError("Une classe est vide : plage trop large ou pas assez de pannes.")
    x = np.log(np.sqrt(bornes[1:] * bornes[:-1]))
    return float(np.polyfit(x, np.log(effectifs / np.diff(bornes)), 1)[0])


def pente_publiee(r: float, plage: tuple[float, float], classes: int = CLASSES_PENTE) -> float:
    """Même pente pour une courbe relevée sur la Fig. 12 de l'article : aire moyenne par classe."""
    a, b = _plage(plage)
    s21 = _script("21_comparaison_fig12_carreras.py")
    x, y = np.array(s21.PUBLIE[r]).T
    if a < x[0] or b > x[-1]:
        raise ValueError("La plage dépasse la courbe publiée.")
    bornes = np.geomspace(a, b, classes + 1)
    densite = [s21.aire(x, y, u, v) / (v - u) for u, v in zip(bornes, bornes[1:])]
    return float(np.polyfit(np.log(np.sqrt(bornes[1:] * bornes[:-1])), np.log(densite), 1)[0])


def erreur_bootstrap(tailles: np.ndarray, plage: tuple[float, float], n: int, rng: np.random.Generator) -> float:
    """Écart-type de ``pente_fixe`` par rééchantillonnage des pannes."""
    pannes = tailles[tailles > SEUIL_PANNE]
    return float(np.std([pente_fixe(rng.choice(pannes, pannes.size), plage) for _ in range(n)], ddof=1))


def _log_densite(u: np.ndarray, m1: float, m2: float, grille: np.ndarray) -> np.ndarray:
    h = m1 * grille + m2 * grille ** 2
    haut = h.max()
    f = np.exp(h - haut)
    aire = np.sum((f[1:] + f[:-1]) / 2 * np.diff(grille))
    return m1 * u + m2 * u ** 2 - haut - np.log(aire)


def comparer_lois(tailles: np.ndarray, plage: tuple[float, float]) -> dict:
    """
    Loi de puissance contre lognormale, tronquées aux mêmes bornes et sur les mêmes pannes.

    Retourne le nombre de pannes, la pente de la loi de puissance, la courbure m2
    de la lognormale, 2 ΔlnL (>= 0) et la valeur p de la loi de puissance.
    """
    a, b = _plage(plage)
    x = np.asarray(tailles, float)
    u = np.log(x[(x >= a) & (x <= b)])
    if u.size < 50:
        raise ValueError("Moins de 50 pannes dans la plage.")
    centre, echelle = (np.log(a) + np.log(b)) / 2, np.log(b / a) / 2
    z, grille = (u - centre) / echelle, np.linspace(-1, 1, 4001)
    options = {"xatol": 1e-7, "fatol": 1e-11, "maxiter": 5000}
    puissance = minimize(lambda t: -_log_densite(z, t[0], 0.0, grille).mean(), [0.0],
                         method="Nelder-Mead", options=options)
    lognormale = min((minimize(lambda t: -_log_densite(z, t[0], -abs(t[1]), grille).mean(),
                               [puissance.x[0], depart], method="Nelder-Mead", options=options)
                      for depart in (0.0, 0.5)), key=lambda s: s.fun)
    rapport = max(0.0, 2 * u.size * (puissance.fun - lognormale.fun))
    return {"n_pannes": int(u.size), "pente": float(puissance.x[0] / echelle - 1),
            "courbure": float(-abs(lognormale.x[1]) / echelle ** 2), "deux_delta_lnL": float(rapport),
            "p_loi_puissance": float(0.5 * chi2.sf(rapport, 1)) if rapport > 0 else 1.0}


def charger() -> dict[str, dict[tuple[int, float], np.ndarray]]:
    """{normalisation: {(N, r): tailles}} pour les deux normalisations."""
    s05 = _script("05_figures_12_13.py")
    return {nom: {cle: series["fraction"] for run in RUNS
                  for cle, series in s05.charger_run(run, colonne)[1].items()}
            for nom, colonne in s05.OBSERVABLES.items()}


def trouver(cas: dict[tuple[int, float], np.ndarray], n: int, r: float) -> np.ndarray:
    """Tailles du cas (N, r), à 1e-4 près sur r."""
    for (m, q), tailles in cas.items():
        if m == n and abs(q - r) < 1e-4:
            return tailles
    raise SystemExit(f"Cas absent des runs : N = {n}, r = {r}.")


def analyser(donnees: dict, n_bootstrap: int, graine: int) -> dict[str, list[dict]]:
    """Les trois tableaux : pentes, étendues et rapports de vraisemblance."""
    s05, rng = _script("05_figures_12_13.py"), np.random.default_rng(graine)
    jour, nominale = donnees["realisee"], donnees["nominale"]
    pentes = [{"cas": nom, "n_noeuds": n, "r_modele": r, "debut": plage[0], "fin": plage[1],
               "pente_jour": pente_fixe(trouver(jour, n, r), plage),
               "erreur_jour": erreur_bootstrap(trouver(jour, n, r), plage, n_bootstrap, rng),
               "pente_nominale": pente_fixe(trouver(nominale, n, r), plage),
               "r_article": publie if publie is not None else "",
               "pente_article": pente_publiee(publie, plage) if publie is not None else ""}
              for nom, n, r, plage, publie in CAS_PENTES]
    etendues = [{"n_noeuds": n, "r_modele": r, "normalisation": nom, "classes": c,
                 "etendue": s05.ajuster(trouver(cas, n, r), c, 0.98)["cumul"][3]["etendue"]}
                for n, r in CAS_RHO055 for nom, cas in donnees.items() for c in NOMBRES_DE_CLASSES]
    lois = [{"n_noeuds": n, "r_modele": r, "debut": INTERMEDIAIRE[0], "fin": INTERMEDIAIRE[1],
             **comparer_lois(trouver(jour, n, r), INTERMEDIAIRE)} for n, r in CAS_RHO055]
    return {"pentes": pentes, "etendues": etendues, "vraisemblance": lois}


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    p = argparse.ArgumentParser(description="Pentes, étendues et rapports de vraisemblance de SO1.")
    p.add_argument("--sortie", type=Path, required=True, help="dossier des trois CSV (ne doit pas exister)")
    p.add_argument("--bootstrap", type=int, default=400, help="rééchantillonnages par pente (>= 2)")
    p.add_argument("--graine", type=int, default=20261227)
    a = p.parse_args(argv)
    if a.bootstrap < 2:
        p.error("--bootstrap doit être >= 2")
    if a.sortie.exists():
        raise FileExistsError(f"{a.sortie} existe déjà.")
    tableaux = analyser(charger(), a.bootstrap, a.graine)
    a.sortie.mkdir(parents=True)
    for nom, lignes in tableaux.items():
        with (a.sortie / f"{nom}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lignes[0]))
            w.writeheader()
            w.writerows(lignes)
    print("A. Pentes à plage fixe (demande du jour ; nominale ; article)")
    for x in tableaux["pentes"]:
        article = f"{x['pente_article']:.2f}" if x["pente_article"] != "" else "-"
        print(f"  N{x['n_noeuds']} r = {x['r_modele']:.3f}, {x['debut']:g} à {x['fin']:g} : "
              f"{x['pente_jour']:.2f} ± {x['erreur_jour']:.2f} ; {x['pente_nominale']:.2f} ; {article}")
    print("B. Étendue de la plage automatique à ρ = 0,55 (minimum à maximum selon les classes)")
    for n, _ in CAS_RHO055:
        for nom in ("nominale", "realisee"):
            v = [x["etendue"] for x in tableaux["etendues"] if x["n_noeuds"] == n and x["normalisation"] == nom]
            print(f"  N{n} {nom} : {min(v):.1f} à {max(v):.1f}")
    print("C. Loi de puissance contre lognormale, mêmes bornes, demande du jour")
    for x in tableaux["vraisemblance"]:
        print(f"  N{x['n_noeuds']} : {x['n_pannes']} pannes, 2ΔlnL = {x['deux_delta_lnL']:.1f}, "
              f"p = {x['p_loi_puissance']:.1e}, courbure {x['courbure']:.2f}")
    print(f"Écrit : {a.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
