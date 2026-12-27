"""
Six centralités nodales : proximité et intermédiarité en versions T, F et K.

Option B du Projet I (issue #17, lot 2). On compare, sur les mêmes nœuds, trois
façons de mesurer la position d'un nœud dans un réseau de transport :

- **T, topologique** : distance = nombre de branches du plus court chemin ;
- **F, Forsberg adaptée** : distance = somme des réactances x le long du plus
  court chemin (Forsberg et al., 2023, éq. 2, ici en pu et non en ohms) ;
- **K, Kirchhoff** : distance = résistance effective R_ij, calculée avec le
  laplacien pondéré par les susceptances b = 1/x et sa pseudo-inverse L+.
  C'est la grandeur exacte du modèle DC : R_ij = theta_i - theta_j quand on
  injecte 1 pu en i et qu'on le retire en j.

Pour chaque version :

- **proximité** C(i) = (N - 1) / somme_j d(i, j) ;
- **intermédiarité** B(i) = somme, sur les paires non ordonnées {s, t} avec
  s, t != i, de la part du transfert s -> t qui passe par i, divisée par
  (N - 1)(N - 2) / 2. En T et F, la part est la fraction des plus courts
  chemins qui passent par i (les chemins ex æquo se partagent la paire). En K,
  c'est le courant qui traverse i, soit la demi-somme des |flux| sur ses
  branches pour un transfert unitaire (Newman, 2005).

Normalisations par rapport aux articles. Cetinay et al. (2018, éq. 15 et 16)
n'emploient ni le facteur N - 1 de la proximité ni le facteur 1/2 et la
division par le nombre de paires de l'intermédiarité. Ce sont des constantes :
les CLASSEMENTS, seuls comparés dans ce projet, sont identiques.

Entrée commune : un graphe électrique simple (``GrapheElectrique``), obtenu en
fusionnant les branches parallèles par addition des susceptances,
b_eq = somme(b_e), x_eq = 1 / b_eq. Pour K, cette fusion est exacte. Pour F,
c'est une convention de modélisation, annoncée comme telle. T ne voit que
l'existence des arêtes.

Module autonome : il n'importe que NumPy et SciPy (déjà requis par le projet).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq

import numpy as np
from scipy.stats import rankdata

# Tolérance relative pour décider que deux longueurs de chemin F sont égales.
TOLERANCE_CHEMINS = 1e-9


@dataclass(frozen=True, eq=False)
class GrapheElectrique:
    """
    Graphe simple, connexe, non orienté, avec une réactance positive par arête.

    ``aretes`` : (m, 2) entiers, une seule arête par paire de nœuds.
    ``reactances`` : (m,) valeurs finies > 0, en pu (x_eq après fusion).
    """

    n_noeuds: int
    aretes: np.ndarray
    reactances: np.ndarray

    def __post_init__(self) -> None:
        n = int(self.n_noeuds)
        if n < 3:
            raise ValueError("Il faut au moins 3 nœuds pour définir une intermédiarité.")
        a = np.asarray(self.aretes)
        x = np.asarray(self.reactances, dtype=float)
        if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] == 0 or not np.issubdtype(a.dtype, np.integer):
            raise ValueError("aretes doit être un tableau d'entiers (m, 2) non vide.")
        if a.min() < 0 or a.max() >= n or np.any(a[:, 0] == a[:, 1]):
            raise ValueError("Arête hors du graphe ou boucle sur un nœud.")
        if len({tuple(sorted(e)) for e in a.tolist()}) != len(a):
            raise ValueError("Arêtes en double : fusionner d'abord les branches parallèles.")
        if x.shape != (len(a),) or not np.all(np.isfinite(x)) or np.any(x <= 0):
            raise ValueError("Une réactance finie et strictement positive par arête est requise.")
        a = a.astype(int, copy=True)
        x = x.copy()
        if len(_composante_de(n, a, 0)) != n:
            raise ValueError("Le graphe doit être connexe.")
        a.setflags(write=False)
        x.setflags(write=False)
        object.__setattr__(self, "n_noeuds", n)
        object.__setattr__(self, "aretes", a)
        object.__setattr__(self, "reactances", x)

    @property
    def susceptances(self) -> np.ndarray:
        """b = 1/x de chaque arête."""
        return 1.0 / self.reactances


def _composante_de(n: int, aretes: np.ndarray, depart: int) -> set[int]:
    voisins = [[] for _ in range(n)]
    for u, v in aretes:
        voisins[u].append(v)
        voisins[v].append(u)
    vus, pile = {depart}, [depart]
    while pile:
        for v in voisins[pile.pop()]:
            if v not in vus:
                vus.add(v)
                pile.append(v)
    return vus


def fusionner_branches(n_noeuds: int, branches, reactances) -> GrapheElectrique:
    """
    Construit le graphe électrique simple à partir de branches éventuellement parallèles.

    Les branches qui relient la même paire de nœuds sont remplacées par une
    seule arête de susceptance b_eq = somme(1 / x_e), donc x_eq = 1 / b_eq :
    deux lignes en parallèle se comportent comme une seule ligne plus
    « conductrice ». L'orientation des branches n'a aucun effet. L'appelant
    choisit les branches à inclure (en service) et la réactance élémentaire
    (par exemple x * tau pour un transformateur).
    """
    b = np.asarray(branches)
    x = np.asarray(reactances, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2 or x.shape != (len(b),):
        raise ValueError("branches (m, 2) et une réactance par branche sont requises.")
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise ValueError("Chaque réactance doit être finie et strictement positive.")
    somme_b: dict[tuple[int, int], float] = {}
    for (u, v), xe in zip(b.tolist(), x):
        cle = (min(u, v), max(u, v))
        somme_b[cle] = somme_b.get(cle, 0.0) + 1.0 / xe
    cles = sorted(somme_b)
    return GrapheElectrique(n_noeuds, np.array(cles, dtype=int).reshape(-1, 2),
                            np.array([1.0 / somme_b[c] for c in cles]))


def _voisinages(g: GrapheElectrique) -> list[list[tuple[int, float]]]:
    voisins: list[list[tuple[int, float]]] = [[] for _ in range(g.n_noeuds)]
    for (u, v), x in zip(g.aretes.tolist(), g.reactances):
        voisins[u].append((v, float(x)))
        voisins[v].append((u, float(x)))
    return voisins


# --------------------------------------------------------------------------
# Plus courts chemins (T et F) : distances et intermédiarité de Brandes
# --------------------------------------------------------------------------


def _depuis_source(voisins, s: int, pondere: bool):
    """
    Plus courts chemins depuis s : distances, nombres de chemins sigma,
    prédécesseurs et ordre de visite (Brandes, 2001).

    Sans pondération : parcours en largeur, chaque arête vaut 1. Avec
    pondération : Dijkstra sur les réactances ; deux longueurs sont jugées
    égales à TOLERANCE_CHEMINS près (relative), pour que des chemins
    mathématiquement ex æquo ne soient pas départagés par l'arrondi.
    """
    n = len(voisins)
    dist = np.full(n, np.inf)
    sigma = np.zeros(n)
    pred: list[list[int]] = [[] for _ in range(n)]
    ordre: list[int] = []
    dist[s], sigma[s] = 0.0, 1.0
    if not pondere:
        file = deque([s])
        while file:
            u = file.popleft()
            ordre.append(u)
            for v, _ in voisins[u]:
                if dist[v] == np.inf:
                    dist[v] = dist[u] + 1
                    file.append(v)
                if dist[v] == dist[u] + 1:
                    sigma[v] += sigma[u]
                    pred[v].append(u)
        return dist, sigma, pred, ordre
    tas = [(0.0, s)]
    fini = np.zeros(n, dtype=bool)
    while tas:
        d, u = heapq.heappop(tas)
        if fini[u]:
            continue
        fini[u] = True
        ordre.append(u)
        for v, x in voisins[u]:
            nouveau = d + x
            if fini[v]:
                continue
            ecart = nouveau - dist[v]
            tol = TOLERANCE_CHEMINS * max(nouveau, dist[v] if np.isfinite(dist[v]) else nouveau)
            if dist[v] == np.inf or ecart < -tol:
                dist[v] = nouveau
                sigma[v] = sigma[u]
                pred[v] = [u]
                heapq.heappush(tas, (nouveau, v))
            elif abs(ecart) <= tol:
                sigma[v] += sigma[u]
                pred[v].append(u)
    return dist, sigma, pred, ordre


def _geodesiques(g: GrapheElectrique, pondere: bool):
    """Matrice des distances et intermédiarité (paires non ordonnées, non normalisée)."""
    voisins = _voisinages(g)
    n = g.n_noeuds
    distances = np.zeros((n, n))
    inter = np.zeros(n)
    for s in range(n):
        dist, sigma, pred, ordre = _depuis_source(voisins, s, pondere)
        distances[s] = dist
        delta = np.zeros(n)
        for w in reversed(ordre):
            for v in pred[w]:
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w])
            if w != s:
                inter[w] += delta[w]
    # Chaque paire non ordonnée a été comptée depuis ses deux extrémités.
    return distances, inter / 2.0


# --------------------------------------------------------------------------
# Kirchhoff (K) : pseudo-inverse du laplacien, résistance effective, courants
# --------------------------------------------------------------------------


def incidence(g: GrapheElectrique) -> np.ndarray:
    """Matrice d'incidence (m, n) : +1 à l'origine de l'arête, -1 à l'arrivée."""
    a = np.zeros((len(g.aretes), g.n_noeuds))
    lignes = np.arange(len(g.aretes))
    a[lignes, g.aretes[:, 0]] = 1.0
    a[lignes, g.aretes[:, 1]] = -1.0
    return a


def laplacien_pondere(g: GrapheElectrique) -> np.ndarray:
    """L = A^T diag(b) A, avec b = 1/x : le modèle DC s'écrit P = L theta."""
    a = incidence(g)
    return a.T @ (g.susceptances[:, None] * a)


def pseudo_inverse_laplacien(g: GrapheElectrique) -> np.ndarray:
    """
    Pseudo-inverse de Moore-Penrose L+ du laplacien d'un graphe connexe.

    L est singulier : L 1 = 0, car ajouter la même constante à tous les angles
    ne change aucun flux. On utilise l'identité L+ = (L + J/n)^-1 - J/n, où
    J est la matrice remplie de 1 : elle rend la matrice inversible sans
    toucher aux autres modes, et elle est plus stable que la décomposition en
    valeurs singulières sur les graphes presque arbres.

    Propriété utile : theta = L+ P est, parmi toutes les solutions de
    L theta = P (P équilibré), celle de moyenne nulle, c'est-à-dire de norme
    minimale. C'est la solution des moindres carrés de norme minimale.
    """
    n = g.n_noeuds
    j = np.full((n, n), 1.0 / n)
    plus = np.linalg.inv(laplacien_pondere(g) + j) - j
    return (plus + plus.T) / 2.0


def resistance_effective(g: GrapheElectrique, plus: np.ndarray | None = None) -> np.ndarray:
    """R_ij = L+_ii + L+_jj - 2 L+_ij pour toutes les paires (unité de x, ici pu)."""
    plus = pseudo_inverse_laplacien(g) if plus is None else plus
    d = np.diag(plus)
    r = d[:, None] + d[None, :] - 2.0 * plus
    np.fill_diagonal(r, 0.0)
    return np.maximum(r, 0.0)


def flux_transfert(g: GrapheElectrique, s: int, t: int, plus: np.ndarray | None = None) -> np.ndarray:
    """Flux DC sur chaque arête pour 1 pu injecté en s et retiré en t (signe selon ``aretes``)."""
    plus = pseudo_inverse_laplacien(g) if plus is None else plus
    theta = plus[:, s] - plus[:, t]
    return g.susceptances * (incidence(g) @ theta)


METHODES_COURANT = ("paires", "tri")


def intermediarite_courant(g: GrapheElectrique, plus: np.ndarray | None = None,
                           methode: str = "paires") -> np.ndarray:
    """
    Intermédiarité de courant (non normalisée) : somme sur les paires {s, t},
    s, t != i, du courant qui traverse i, soit 1/2 somme_{e incidente} |f_e|.

    Deux méthodes mathématiquement équivalentes (même résultat à l'arrondi
    près, vérifié par les tests) :

    - ``"paires"`` (défaut, historique, lot 2) : énumère explicitement les
      paires, coût de l'ordre de n^2 m opérations ;
    - ``"tri"`` (lot 3, option) : formulation de Brandes et Fleischer (2005),
      coût de l'ordre de m n log n après le calcul de L+, voir
      ``_intermediarite_courant_tri``. Utile pour ACTIVSg500 et ACTIVSg2000.
    """
    if methode not in METHODES_COURANT:
        raise ValueError(f"methode doit valoir l'une de {METHODES_COURANT}, pas {methode!r}.")
    plus = pseudo_inverse_laplacien(g) if plus is None else plus
    if methode == "tri":
        return _intermediarite_courant_tri(g, plus)
    a = incidence(g)
    reponse = g.susceptances[:, None] * (a @ plus)   # (m, n) : flux pour une injection en k
    abs_a = np.abs(a).T                              # (n, m)
    n = g.n_noeuds
    total = np.zeros(n)
    for s in range(n - 1):
        t = np.arange(s + 1, n)
        f = np.abs(reponse[:, [s]] - reponse[:, t])  # (m, n - s - 1)
        passage = 0.5 * (abs_a @ f)                  # (n, n - s - 1)
        passage[s, :] = 0.0
        passage[t, np.arange(len(t))] = 0.0
        total += passage.sum(axis=1)
    return total


def _intermediarite_courant_tri(g: GrapheElectrique, plus: np.ndarray) -> np.ndarray:
    """
    Même grandeur que la méthode par paires, calculée arête par arête.

    Pour une arête e = (u, v), le flux d'un transfert unitaire s -> t vaut
    f_e(s, t) = c_e[s] - c_e[t], avec c_e[k] = b_e (L+_uk - L+_vk) : c'est la
    linéarité du modèle DC. La somme sur les paires non ordonnées
    S_e = somme_{s<t} |c_e[s] - c_e[t]| se calcule en triant c_e :
    si c_(1) <= ... <= c_(n), alors S_e = somme_k (2k - n - 1) c_(k).

    La demi-somme des S_e incidents à i compte aussi les n - 1 paires dont i
    est une extrémité. Pour ces paires, i est la source (angle maximal) ou le
    puits (angle minimal) : tout le courant de ses branches sort (ou entre),
    donc 1/2 somme |f_e| = 1/2 exactement (principe du maximum). On retranche
    donc (n - 1) / 2, ce qui exclut les extrémités comme la méthode par paires.
    """
    n = g.n_noeuds
    u, v = g.aretes[:, 0], g.aretes[:, 1]
    c = g.susceptances[:, None] * (plus[u, :] - plus[v, :])      # (m, n)
    c.sort(axis=1)
    poids = 2.0 * np.arange(1, n + 1) - n - 1.0
    s_e = c @ poids                                              # (m,)
    total = np.zeros(n)
    np.add.at(total, u, s_e)
    np.add.at(total, v, s_e)
    return 0.5 * total - 0.5 * (n - 1)


# --------------------------------------------------------------------------
# Les six centralités
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CentralitesNodales:
    """Les six centralités d'un réseau, une valeur par nœud, dans l'ordre des nœuds."""

    proximite_T: np.ndarray
    proximite_F: np.ndarray
    proximite_K: np.ndarray
    intermediarite_T: np.ndarray
    intermediarite_F: np.ndarray
    intermediarite_K: np.ndarray

    def comme_dict(self) -> dict[str, np.ndarray]:
        """Les six tableaux, indexés par leur nom."""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _proximite(distances: np.ndarray) -> np.ndarray:
    n = distances.shape[0]
    return (n - 1) / distances.sum(axis=1)


def calculer_centralites(g: GrapheElectrique, methode_courant: str = "paires") -> CentralitesNodales:
    """
    Calcule les six centralités, avec les normalisations décrites dans le module.

    ``methode_courant`` choisit l'algorithme de l'intermédiarité K (voir
    ``intermediarite_courant``) ; le défaut garde le calcul du lot 2.
    """
    t = centralites_topologiques(g)
    fk = centralites_ponderees(g, methode_courant)
    return CentralitesNodales(
        proximite_T=t["proximite_T"], proximite_F=fk["proximite_F"], proximite_K=fk["proximite_K"],
        intermediarite_T=t["intermediarite_T"], intermediarite_F=fk["intermediarite_F"],
        intermediarite_K=fk["intermediarite_K"],
    )


def centralites_topologiques(g: GrapheElectrique) -> dict[str, np.ndarray]:
    """
    Les deux centralités T (proximité et intermédiarité), normalisées.

    Elles ne dépendent pas des réactances : le test de solidité les calcule
    une seule fois au lieu de les refaire à chaque tirage.
    """
    n = g.n_noeuds
    d_t, b_t = _geodesiques(g, pondere=False)
    return {"proximite_T": _proximite(d_t), "intermediarite_T": b_t / ((n - 1) * (n - 2) / 2.0)}


def centralites_ponderees(g: GrapheElectrique, methode_courant: str = "paires") -> dict[str, np.ndarray]:
    """Les quatre centralités qui dépendent des réactances (F et K), normalisées."""
    n = g.n_noeuds
    paires = (n - 1) * (n - 2) / 2.0
    d_f, b_f = _geodesiques(g, pondere=True)
    plus = pseudo_inverse_laplacien(g)
    r = resistance_effective(g, plus)
    b_k = intermediarite_courant(g, plus, methode=methode_courant)
    return {"proximite_F": _proximite(d_f), "proximite_K": _proximite(r),
            "intermediarite_F": b_f / paires, "intermediarite_K": b_k / paires}


def distances(g: GrapheElectrique) -> dict[str, np.ndarray]:
    """Les trois matrices de distance T, F et K (utile pour les contrôles)."""
    return {"T": _geodesiques(g, False)[0], "F": _geodesiques(g, True)[0],
            "K": resistance_effective(g)}


# --------------------------------------------------------------------------
# Comparaison des classements
# --------------------------------------------------------------------------


def valeurs_nettoyees(valeurs, tolerance: float = 1e-10, chiffres: int = 10) -> np.ndarray:
    """
    Prépare des scores pour le classement sans laisser l'arrondi créer des rangs.

    Les valeurs dont |v| <= tolerance * max|v| deviennent exactement 0 (par
    exemple l'intermédiarité de courant d'une feuille, 1e-17 au lieu de 0),
    puis tout est arrondi à ``chiffres`` chiffres significatifs, pour que des
    valeurs mathématiquement égales deviennent des ex æquo.
    """
    v = np.asarray(valeurs, dtype=float).copy()
    echelle = np.max(np.abs(v)) if v.size else 0.0
    if echelle == 0:
        return v
    v[np.abs(v) <= tolerance * echelle] = 0.0
    with np.errstate(divide="ignore"):
        ordre = np.where(v != 0, np.floor(np.log10(np.abs(v))), 0)
    facteur = 10.0 ** (chiffres - 1 - ordre)
    return np.round(v * facteur) / facteur


def rangs(valeurs) -> np.ndarray:
    """Rangs décroissants (1 = le plus central), rang moyen pour les ex æquo."""
    return rankdata(-valeurs_nettoyees(valeurs), method="average")


def spearman(a, b) -> float:
    """
    Corrélation de Spearman : corrélation de Pearson entre les rangs moyens.

    Rend NaN si l'une des séries est constante (corrélation non définie) ;
    l'appelant doit le signaler plutôt que d'interpréter ce NaN.
    """
    ra, rb = rangs(a), rangs(b)
    if np.all(ra == ra[0]) or np.all(rb == rb[0]):
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def comparaison(t, f, k) -> dict:
    """
    Les trois corrélations, Delta rho = rho(F,K) - rho(T,K) et
    g = Delta rho / (1 - rho(T,K)), la part de l'écart entre T et K que F comble.

    g n'est pas défini (NaN) si rho(T,K) vaut 1 (rien à combler) ou si une
    corrélation n'est pas définie.
    """
    r_tf, r_tk, r_fk = spearman(t, f), spearman(t, k), spearman(f, k)
    delta = r_fk - r_tk
    g = delta / (1.0 - r_tk) if np.isfinite(r_tk) and abs(1.0 - r_tk) > 1e-12 else float("nan")
    return {"rho_TF": r_tf, "rho_TK": r_tk, "rho_FK": r_fk, "delta_rho": delta, "g": g,
            "n_ex_aequo_T": int(len(t) - len(np.unique(valeurs_nettoyees(t)))),
            "n_ex_aequo_F": int(len(f) - len(np.unique(valeurs_nettoyees(f)))),
            "n_ex_aequo_K": int(len(k) - len(np.unique(valeurs_nettoyees(k))))}
