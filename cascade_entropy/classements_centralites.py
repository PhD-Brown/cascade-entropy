"""
Degré, vecteur propre et comparaison de la TÊTE des classements (lot 4).

Ce module complète ``centralites_noeuds`` sans le modifier. Il ajoute :

1. quatre centralités de Cetinay, Devriendt et Van Mieghem (2018) :
   degré (éq. 9), vecteur propre (éq. 10), et leurs versions pondérées (éq. 13
   et 14). La pondération est la susceptance b = 1/x de l'arête fusionnée, la
   même que dans le laplacien de K. Ils utilisent la partie imaginaire de
   l'admittance ; ici, comme dans tout le projet, l'approximation DC néglige la
   résistance, donc b = 1/(x tau) ;
2. le rang normalisé orienté dans le sens intuitif, (N - r)/(N - 1) : 1 pour le
   nœud le plus central, 0 pour le moins central ;
3. le recouvrement des k premiers rangs (« top-k »), avec une règle explicite
   pour les ex æquo ;
4. la localisation du vecteur propre (nombre effectif de nœuds).

Pourquoi le top-k. Spearman résume l'accord sur TOUS les nœuds. Deux classements
peuvent avoir un rho élevé et se tromper sur les premiers rangs.

Règle des ex æquo. Quand des nœuds à égalité chevauchent la limite du top k, on
les départage au hasard, tous avec la même probabilité, et on calcule
l'espérance exacte du recouvrement (aucun tirage). Aucun nœud n'est donc
favorisé par son numéro. Le minimum et le maximum possibles sont aussi rendus.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.stats import rankdata

from cascade_entropy.centralites_noeuds import GrapheElectrique, valeurs_nettoyees


# --------------------------------------------------------------------------
# Degré et vecteur propre
# --------------------------------------------------------------------------


def _adjacence(g: GrapheElectrique, pondere: bool):
    """Matrice d'adjacence creuse : 1 par arête, ou b = 1/x si ``pondere``."""
    poids = g.susceptances if pondere else np.ones(len(g.aretes))
    u, v = g.aretes.T
    return coo_matrix((np.r_[poids, poids], (np.r_[u, v], np.r_[v, u])), shape=(g.n_noeuds,) * 2).tocsr()


def centralite_degre(g: GrapheElectrique, pondere: bool = False) -> np.ndarray:
    """Nombre de voisins, ou somme des susceptances (pu) des arêtes du nœud si ``pondere``."""
    return np.asarray(_adjacence(g, pondere).sum(axis=1)).ravel()


def centralite_vecteur_propre(g: GrapheElectrique, pondere: bool = False, tolerance: float = 1e-13,
                              iterations_max: int = 2_000_000) -> tuple[np.ndarray, dict]:
    """
    Vecteur propre principal de l'adjacence (somme des carrés = 1) et diagnostic.

    Un nœud est central si ses voisins le sont : lambda_1 x_i = somme_j a_ij x_j.
    Sur un graphe connexe, x est unique et strictement positif (Perron-Frobenius).

    Méthode : itération de puissance sur A + s I, avec s = max(degré)/2. Le
    décalage garantit la convergence même si le graphe est biparti. On n'y
    additionne que des nombres positifs : chaque composante garde donc une bonne
    précision RELATIVE, même si elle vaut 1e-30. Une diagonalisation usuelle ne
    garantit qu'une erreur absolue d'environ 1e-16, ce qui rendrait le
    classement des petites composantes arbitraire quand x est localisé.

    L'arrêt exige que TOUTES les composantes varient, en relatif, de moins de
    ``tolerance`` par itération. ``residu_relatif_max`` = max_i |(Ax)_i -
    lambda_1 x_i| / (lambda_1 x_i) contrôle ensuite le résultat.
    """
    if not 0 < tolerance < 1 or iterations_max < 1:
        raise ValueError("0 < tolerance < 1 et iterations_max >= 1 sont requis.")
    a = _adjacence(g, pondere)
    echelle = float(np.asarray(a.sum(axis=1)).max())
    a = a / echelle                                   # le vecteur propre ne dépend pas de l'échelle
    x = np.full(g.n_noeuds, 1.0 / math.sqrt(g.n_noeuds))
    for iteration in range(1, iterations_max + 1):
        y = a @ x + 0.5 * x
        y /= np.linalg.norm(y)
        variation = float(np.max(np.abs(y - x) / y))
        x = y
        if variation < tolerance:
            break
    else:
        raise RuntimeError(f"Vecteur propre non convergé après {iterations_max} itérations.")
    ax = a @ x
    lam = float(x @ ax)
    return x, {"lambda_1": lam * echelle, "iterations": iteration,
               "residu_relatif_max": float(np.max(np.abs(ax - lam * x) / (lam * x)))}


def localisation(x) -> dict:
    """
    Concentration d'un vecteur propre normé.

    ``n_effectif`` = 1 / somme(x_i^4), inverse du rapport de participation : N si
    le poids est également réparti, 1 s'il est sur un seul nœud, 2 s'il est
    partagé entre deux. ``n_90`` : plus petit nombre de nœuds qui portent 90 %
    du poids total somme(x_i^2) = 1.
    """
    p = np.asarray(x, dtype=float) ** 2
    if p.ndim != 1 or p.size == 0 or not np.all(np.isfinite(p)) or p.sum() == 0:
        raise ValueError("Un vecteur fini et non nul est requis.")
    p = p / p.sum()
    cumul = np.cumsum(np.sort(p)[::-1])
    return {"n_effectif": float(1.0 / np.sum(p ** 2)), "fraction_effective": float(1.0 / np.sum(p ** 2) / p.size),
            "n_90": int(np.searchsorted(cumul, 0.9 - 1e-12) + 1)}


# --------------------------------------------------------------------------
# Rangs et top-k
# --------------------------------------------------------------------------


def rangs_decroissants(valeurs, tolerance_zero: float = 1e-10) -> np.ndarray:
    """
    Rangs décroissants (1 = le plus central), rang moyen des ex æquo.

    Avec le défaut, c'est exactement ``centralites_noeuds.rangs``. Pour un
    vecteur propre, ``tolerance_zero=0`` évite de confondre avec zéro des
    composantes très petites mais bien calculées.
    """
    return rankdata(-valeurs_nettoyees(valeurs, tolerance=tolerance_zero), method="average")


def rang_normalise(rangs) -> np.ndarray:
    """(N - r)/(N - 1) : 1 = nœud le plus central, 0 = le moins central (sans ex æquo)."""
    r = np.asarray(rangs, dtype=float)
    if r.ndim != 1 or r.size < 2 or r.min() < 1 or r.max() > r.size:
        raise ValueError("Des rangs entre 1 et N, avec N >= 2, sont requis.")
    return (r.size - r) / (r.size - 1)


def taille_top(n: int, fraction: float) -> int:
    """Nombre de nœuds du top, arrondi au supérieur (au moins 1)."""
    if not 0 < fraction <= 1:
        raise ValueError("La fraction doit être dans ]0, 1].")
    return max(1, math.ceil(round(fraction * n, 9)))


def _surs_et_limite(rangs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Nœuds sûrs d'être dans le top k, nœuds à égalité sur la limite, et places qui leur restent."""
    debut = rankdata(rangs, method="min")             # premier rang du groupe d'ex æquo
    fin = rankdata(rangs, method="max")
    surs, limite = fin <= k, (debut <= k) & (fin > k)
    return surs, limite, k - int(surs.sum())


def probabilite_top(rangs, k: int) -> np.ndarray:
    """Probabilité de chaque nœud d'être dans le top k quand les ex æquo sont départagés au hasard."""
    r = np.asarray(rangs, dtype=float)
    if not 1 <= k <= r.size:
        raise ValueError("k doit être entre 1 et N.")
    surs, limite, places = _surs_et_limite(r, k)
    p = surs.astype(float)
    if limite.any():
        p[limite] = places / limite.sum()
    return p


def recouvrement_top(rangs_indicateur, rangs_reference, k: int) -> dict:
    """
    Part des k premiers nœuds de la référence que l'indicateur retrouve.

    ``recouvrement`` : espérance sur les départages au hasard, indépendants dans
    les deux classements. ``minimum`` et ``maximum`` : bornes selon le départage
    de l'indicateur (NaN si la référence a elle-même des ex æquo sur la limite).
    ``ex_aequo_limite`` : nombre de nœuds de l'indicateur à égalité sur la limite.
    Un classement au hasard donnerait k/N en moyenne.
    """
    a, b = np.asarray(rangs_indicateur, float), np.asarray(rangs_reference, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Deux classements des mêmes nœuds sont requis.")
    pa, pb = probabilite_top(a, k), probabilite_top(b, k)
    surs, limite, places = _surs_et_limite(a, k)
    minimum = maximum = float("nan")
    if np.all((pb == 0) | (pb == 1)):
        ref = pb == 1
        base, dedans = int((surs & ref).sum()), int((limite & ref).sum())
        dehors = int(limite.sum()) - dedans
        minimum = (base + max(0, places - dehors)) / k
        maximum = (base + min(places, dedans)) / k
    return {"recouvrement": float(pa @ pb / k), "minimum": minimum, "maximum": maximum,
            "ex_aequo_limite": int(limite.sum())}


def correlation_rangs(rangs_a, rangs_b) -> float:
    """Spearman : corrélation de Pearson entre deux séries de rangs (NaN si l'une est constante)."""
    a, b = np.asarray(rangs_a, float), np.asarray(rangs_b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
