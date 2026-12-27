"""
Disposition reproductible d'un réseau pour les schémas topologiques (lot 3).

Les cas MATPOWER retenus n'ont pas tous de coordonnées géographiques. Pour
dessiner les 12 réseaux de la même façon, on calcule une disposition
algorithmique : les positions n'ont AUCUNE signification géographique, elles
servent seulement à voir la structure (boucles, antennes, ponts) et à placer
les couleurs des centralités.

Méthode : majorisation de la contrainte (« stress majorization », Gansner,
Koren et North, 2004, algorithme SMACOF). On cherche des positions x_i du plan
dont les distances euclidiennes reproduisent le mieux possible les distances
topologiques d_ij (nombre de branches du plus court chemin), en minimisant

    somme_{i<j} w_ij (||x_i - x_j|| - d_ij)^2,   avec w_ij = d_ij^-2.

Chaque itération résout un système linéaire fixe (pseudo-inverse du laplacien
des poids, calculée une seule fois) et ne peut qu'abaisser la contrainte. Le
point de départ est tiré avec une graine explicite : la même graine donne
toujours les mêmes positions. La disposition ne dépend que de la topologie,
pas des réactances, pour que les schémas d'un même réseau soient comparables.

Module autonome : NumPy et SciPy seulement.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path


def distances_topologiques(n_noeuds: int, aretes) -> np.ndarray:
    """Matrice des distances en nombre de branches ; refuse un graphe non connexe."""
    a = np.asarray(aretes)
    if n_noeuds < 2 or a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
        raise ValueError("Il faut au moins 2 nœuds et un tableau d'arêtes (m, 2) non vide.")
    if not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() >= n_noeuds:
        raise ValueError("Les arêtes doivent désigner des nœuds 0..n-1.")
    adj = coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n_noeuds, n_noeuds))
    d = shortest_path(adj, directed=False, unweighted=True)
    if not np.all(np.isfinite(d)):
        raise ValueError("Le graphe doit être connexe pour être disposé.")
    return d


def stress(positions: np.ndarray, d: np.ndarray) -> float:
    """Contrainte pondérée somme_{i<j} d_ij^-2 (||x_i - x_j|| - d_ij)^2."""
    diff = positions[:, None, :] - positions[None, :, :]
    e = np.sqrt((diff ** 2).sum(axis=2))
    masque = ~np.eye(len(d), dtype=bool)
    return float(0.5 * np.sum((e[masque] - d[masque]) ** 2 / d[masque] ** 2))


def disposition_reseau(n_noeuds: int, aretes, graine: int = 0, iterations: int = 300,
                       tolerance: float = 1e-6) -> np.ndarray:
    """
    Positions (n, 2) des nœuds, ramenées dans le carré [0, 1]^2.

    ``graine`` fixe le point de départ ; ``iterations`` borne le nombre
    d'itérations SMACOF ; l'arrêt a lieu plus tôt si la contrainte relative
    baisse de moins de ``tolerance`` d'une itération à l'autre. L'orientation
    finale est normalisée (axes principaux, signes fixés) pour que le résultat
    ne dépende que de la graine.
    """
    if iterations < 1 or tolerance <= 0:
        raise ValueError("iterations >= 1 et tolerance > 0 sont requis.")
    d = distances_topologiques(n_noeuds, aretes)
    n = n_noeuds
    with np.errstate(divide="ignore"):
        w = np.where(d > 0, 1.0 / d ** 2, 0.0)
    lap = np.diag(w.sum(axis=1)) - w
    j = np.full((n, n), 1.0 / n)
    lap_plus = np.linalg.inv(lap + j) - j
    rng = np.random.default_rng(graine)
    x = rng.uniform(0.0, np.sqrt(n), size=(n, 2))
    precedent = stress(x, d)
    for _ in range(iterations):
        diff = x[:, None, :] - x[None, :, :]
        e = np.sqrt((diff ** 2).sum(axis=2))
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(e > 1e-12, -w * d / e, 0.0)
        np.fill_diagonal(b, 0.0)
        np.fill_diagonal(b, -b.sum(axis=1))
        x = lap_plus @ (b @ x)
        actuel = stress(x, d)
        if precedent - actuel < tolerance * precedent:
            break
        precedent = actuel
    x = x - x.mean(axis=0)
    _, vecteurs = np.linalg.eigh(x.T @ x)
    x = x @ vecteurs[:, ::-1]                         # axe principal à l'horizontale
    for k in range(2):                                # signe fixé par l'asymétrie
        if np.sum(x[:, k] ** 3) < 0:
            x[:, k] = -x[:, k]
    etendue = np.ptp(x, axis=0).max()
    return (x - x.min(axis=0)) / (etendue if etendue > 0 else 1.0)
