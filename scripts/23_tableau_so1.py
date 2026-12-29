"""
Valeurs déterministes du tableau des comparaisons de SO1 (annexe B du rapport).

Recalcule, sur l'arbre de 382 nœuds, à demande uniforme et sans avarie spontanée,
les grandeurs comparées aux Fig. 3, 4, 6, 7, 8 et 11 de Carreras et al. (2002).
Aucune nouvelle hypothèse : même modèle, mêmes paramètres, règle de départage
« exterieur_dabord ». Pour les Fig. 6 et 7, les taux de charge sont ceux de la
répartition initiale, AVANT toute perte de ligne ; pour la Fig. 8, ceux de l'état
final, une ligne étant dite chargée si M > 0,01. Pour la Fig. 11, on relève le
délestage atteint après la transition, et non l'amplitude du saut.

Exemple :
    python scripts/23_tableau_so1.py --sortie data/23_tableau_so1/valeurs.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cascade_entropy.carreras import ConfigurationCarreras, configuration_arbre
from cascade_entropy.cascade import journee
from cascade_entropy.dispatch import DEPARTAGE_EXTERIEUR_DABORD, demande_uniforme

SEUIL_LIGNE_CHARGEE = 0.01
DEMANDES_P1 = (1.435, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75)


def simuler(c: ConfigurationCarreras, r: float, p1: float = 1.0, graine: int = 0):
    """Une journée à demande uniforme P_D/P_C = ``r``, sans fluctuation ni avarie spontanée."""
    if not np.isfinite(r) or r <= 0 or not 0 <= p1 <= 1:
        raise ValueError("Il faut r > 0 et 0 <= p1 <= 1.")
    return journee(c.reseau, demande_uniforme(c.reseau, r * c.p_c), c.puissance_max, p0=0.0, p1=p1, g=0.0,
                   rng=np.random.default_rng(graine), limites=c.limites, departage=DEPARTAGE_EXTERIEUR_DABORD)


def niveaux_lignes(c: ConfigurationCarreras) -> np.ndarray:
    """Niveau de chaque ligne, soit celui de son nœud le plus éloigné de la racine."""
    return np.array([c.reseau.niveaux[v] for _, v in c.reseau.lignes])


def plateau_et_creux(c: ConfigurationCarreras, r: float) -> dict:
    """Taux de charge maximal et creux des niveaux 4 à 6 avant toute perte de ligne (Fig. 6 et 7)."""
    m, n = simuler(c, r).solution_initiale.taux_de_charge, niveaux_lignes(c)
    return {"r": r, "maximum": float(m.max()), "creux_niveaux_4_a_6": [float(m[n == k].min()) for k in (4, 5, 6)],
            "derniere_ligne_chargee": int(np.flatnonzero(m > SEUIL_LIGNE_CHARGEE).max())}


def etat_reference(c: ConfigurationCarreras) -> dict:
    """Taux de charge (Fig. 3) et production relative (Fig. 4) avec la demande de la Table I."""
    s, n = simuler(c, float(c.ratio_table)).solution_initiale, niveaux_lignes(c)
    return {"r": float(c.ratio_table), "M_ligne_terminale": float(s.taux_de_charge[n == 7].max()),
            "M_max_niveau_2": float(s.taux_de_charge[n == 2].max()),
            "production_relative": sorted((np.asarray(s.production) / np.asarray(c.puissance_max)).tolist())}


def etat_apres_cascade(c: ConfigurationCarreras, r: float) -> dict:
    """Lignes encore chargées et délestage à l'état final (Fig. 8)."""
    j = simuler(c, r)
    m = np.where(j.hors_service, 0.0, j.solution.taux_de_charge)
    return {"r": r, "lignes_tombees": int(j.hors_service.sum()), "delestage": float(
        j.solution.delestage_total / j.demande.sum()), "lignes_chargees": int((m > SEUIL_LIGNE_CHARGEE).sum()),
        "M_max": float(m.max())}


def effet_p1(c: ConfigurationCarreras, p1: float, repetitions: int, graine: int) -> list[dict]:
    """Délestage atteint au-delà de la transition pour une probabilité de chute ``p1`` (Fig. 11)."""
    if repetitions < 2:
        raise ValueError("Il faut au moins deux répétitions.")
    lignes = []
    for i, r in enumerate(DEMANDES_P1):
        jours = [simuler(c, r, p1, graine + 1000 * i + k) for k in range(repetitions)]
        s = np.array([j.solution.delestage_total / j.demande.sum() for j in jours])
        lignes.append({"r": r, "delestage_moyen": float(s.mean()), "ecart_type": float(s.std(ddof=1))})
    return lignes


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    p = argparse.ArgumentParser(description="Valeurs déterministes du tableau de SO1.")
    p.add_argument("--sortie", type=Path, required=True, help="fichier .json à écrire")
    p.add_argument("--repetitions", type=int, default=20, help="répétitions par demande pour p1 = 0,1")
    p.add_argument("--graine", type=int, default=20261227)
    a = p.parse_args(argv)
    if a.sortie.exists():
        raise FileExistsError(f"{a.sortie} existe déjà.")
    c = configuration_arbre(382)
    valeurs = {"fig_3_et_4": etat_reference(c), "fig_6": plateau_et_creux(c, 1.04), "fig_7": plateau_et_creux(c, 1.45),
               "fig_8": etat_apres_cascade(c, 1.73), "fig_11_p1_0,1": effet_p1(c, 0.1, a.repetitions, a.graine),
               "parametres": {"repetitions": a.repetitions, "graine": a.graine, "departage": DEPARTAGE_EXTERIEUR_DABORD}}
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    a.sortie.write_text(json.dumps(valeurs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(valeurs, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
