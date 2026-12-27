"""
Lecture des cas MATPOWER et diagnostic structurel des réseaux (option B, lot 1).

Ce module prépare les réseaux de test publics (IEEE 39, IEEE 118, et un
candidat synthétique comme ACTIVSg200) pour la comparaison des centralités
nodales T, F et K. Il ne calcule AUCUNE centralité : il lit un fichier de cas,
garde toutes les branches telles qu'elles sont décrites (lignes parallèles et
branches hors service comprises) et mesure la structure du graphe.

Il est autonome : il n'importe aucun module du projet (ni fil A, ni fil B),
seulement NumPy. Les modules qui calculeront les centralités pourront lire ses
sorties sur disque.

Format lu : « MATPOWER Case Format : Version 2 ». Seuls trois éléments sont
utilisés :

- ``mpc.baseMVA`` : puissance de base du système (MVA) ;
- ``mpc.bus`` : colonnes 1 (numéro du nœud), 2 (type) et 10 (tension de base,
  kV) ;
- ``mpc.branch`` : colonnes 1 et 2 (extrémités), 4 (réactance x, en pu sur la
  base du système), 9 (rapport de transformation, 0 pour une ligne), 10
  (déphasage, degrés) et 11 (état : 1 en service, 0 hors service).

Ajouts du lot 3, qui ne changent ni le graphe ni le diagnostic structurel : la
colonne 3 de ``mpc.branch`` (résistance r, pour le rapport r/x) et, s'il
existe, le bloc ``mpc.dcline`` (liaisons HVDC, seulement comptées).

Le fichier est lu comme du texte : il n'est jamais exécuté. Les numéros de
nœuds de MATPOWER ne sont pas forcément consécutifs ; on les conserve et on
leur associe un indice interne 0, 1, ..., n-1 dans l'ordre de la table ``bus``.

Convention MATPOWER à retenir pour la suite (``makeBdc``) : une branche de
réactance x et de rapport tau a la susceptance DC b = 1 / (x * tau), avec
tau = 1 quand le rapport vaut 0. Le déphasage ne change pas b ; il agit sur les
injections. Ce module ne fait que COMPTER ces cas : le choix de la convention
pour T, F et K reste une décision ouverte de la feuille de route (#17).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


# Colonnes MATPOWER (indices à partir de 0) utilisées par ce module.
_BUS_I, _BUS_TYPE, _BASE_KV = 0, 1, 9
_F_BUS, _T_BUS, _BR_X, _TAP, _SHIFT, _BR_STATUS = 0, 1, 3, 8, 9, 10
_BR_R = 2              # résistance r (lot 3, pour le rapport r/x)
_DC_STATUS = 2         # état d'une liaison à courant continu (table mpc.dcline)


@dataclass(frozen=True, eq=False)
class CasMatpower:
    """
    Un cas MATPOWER réduit à ce qui sert à la topologie et au modèle DC.

    Les tableaux de nœuds suivent l'ordre de la table ``bus`` ; ceux des
    branches suivent l'ordre de la table ``branch``. Aucune branche n'est
    fusionnée, triée ou retirée : les lignes parallèles et les branches hors
    service restent visibles, et c'est au diagnostic ou à l'appelant de décider
    quoi en faire.

    Attributs :
        nom               nom du cas (nom du fichier sans extension par défaut)
        base_mva          puissance de base du système, MVA
        noeuds            numéros MATPOWER des nœuds (entiers), forme (n,)
        types_noeuds      type MATPOWER (1 PQ, 2 PV, 3 référence, 4 isolé)
        tensions_base_kv  tension de base de chaque nœud, kV
        branches          indices internes des extrémités, forme (m, 2)
        reactances        x de chaque branche, en pu sur la base du système
        rapports          rapport de transformation brut (0 signifie ligne)
        dephasages_deg    déphasage de chaque branche, degrés
        en_service        masque booléen des branches en service
        resistances       r de chaque branche, en pu (lot 3 ; None si inconnu)
        n_liaisons_hvdc   liaisons mpc.dcline en service (lot 3 ; 0 si absentes)

    Les deux derniers attributs, ajoutés au lot 3, sont facultatifs : ils ne
    servent qu'au diagnostic de validité du modèle DC (``particularites_modele_dc``)
    et ne changent rien au graphe.
    """

    nom: str
    base_mva: float
    noeuds: np.ndarray
    types_noeuds: np.ndarray
    tensions_base_kv: np.ndarray
    branches: np.ndarray
    reactances: np.ndarray
    rapports: np.ndarray
    dephasages_deg: np.ndarray
    en_service: np.ndarray
    resistances: np.ndarray | None = None
    n_liaisons_hvdc: int = 0

    def __post_init__(self) -> None:
        """Vérifie les formes et les indices, puis protège les tableaux."""
        if not isinstance(self.nom, str) or not self.nom.strip():
            raise ValueError("Le cas doit avoir un nom non vide.")
        if not np.isfinite(self.base_mva) or self.base_mva <= 0:
            raise ValueError("baseMVA doit être fini et strictement positif.")
        n = len(self.noeuds)
        if n < 2:
            raise ValueError("Un cas doit contenir au moins deux nœuds.")
        if len(np.unique(self.noeuds)) != n:
            raise ValueError("Les numéros de nœuds MATPOWER doivent être uniques.")
        for nom_tab in ("types_noeuds", "tensions_base_kv"):
            if getattr(self, nom_tab).shape != (n,):
                raise ValueError(f"{nom_tab} doit avoir une valeur par nœud.")
        b = self.branches
        if b.ndim != 2 or b.shape[1] != 2 or b.shape[0] == 0:
            raise ValueError("branches doit être un tableau (m, 2) non vide.")
        if b.min() < 0 or b.max() >= n:
            raise ValueError("Une branche désigne un nœud hors du cas.")
        if np.any(b[:, 0] == b[:, 1]):
            raise ValueError("Une branche relie un nœud à lui-même.")
        m = b.shape[0]
        for nom_tab in ("reactances", "rapports", "dephasages_deg", "en_service"):
            if getattr(self, nom_tab).shape != (m,):
                raise ValueError(f"{nom_tab} doit avoir une valeur par branche.")
        for nom_tab in ("tensions_base_kv", "reactances", "rapports", "dephasages_deg"):
            if not np.all(np.isfinite(getattr(self, nom_tab))):
                raise ValueError(f"{nom_tab} contient une valeur non finie.")
        if self.en_service.dtype != bool:
            raise ValueError("en_service doit être un masque booléen.")
        if self.resistances is not None:
            if self.resistances.shape != (m,) or not np.all(np.isfinite(self.resistances)):
                raise ValueError("resistances doit avoir une valeur finie par branche.")
            self.resistances.setflags(write=False)
        if isinstance(self.n_liaisons_hvdc, bool) or not isinstance(self.n_liaisons_hvdc, (int, np.integer)) \
                or self.n_liaisons_hvdc < 0:
            raise ValueError("n_liaisons_hvdc doit être un entier positif ou nul.")
        for nom_tab in ("noeuds", "types_noeuds", "tensions_base_kv", "branches",
                        "reactances", "rapports", "dephasages_deg", "en_service"):
            getattr(self, nom_tab).setflags(write=False)

    @property
    def n_noeuds(self) -> int:
        """Nombre de nœuds du cas."""
        return len(self.noeuds)

    @property
    def n_branches(self) -> int:
        """Nombre total de branches, hors service comprises."""
        return len(self.branches)


# --------------------------------------------------------------------------
# Lecture du fichier
# --------------------------------------------------------------------------


def _sans_commentaires(texte: str) -> str:
    """Retire tout ce qui suit un « % » sur chaque ligne (commentaires MATLAB)."""
    return "\n".join(ligne.split("%", 1)[0] for ligne in texte.splitlines())


def _matrice(texte: str, champ: str, colonnes_min: int) -> np.ndarray:
    """
    Extrait la matrice numérique ``mpc.<champ> = [ ... ];`` du texte.

    Chaque rangée se termine par « ; » ou par un retour à la ligne ; les
    valeurs sont séparées par des espaces, des tabulations ou des virgules.
    Toutes les rangées doivent avoir le même nombre de colonnes, au moins
    ``colonnes_min``. Une valeur non numérique arrête la lecture avec une
    erreur plutôt que d'être ignorée.
    """
    motif = re.compile(rf"mpc\.{champ}\s*=\s*\[(.*?)\]\s*;", re.DOTALL)
    trouve = motif.search(texte)
    if trouve is None:
        raise ValueError(f"Bloc mpc.{champ} introuvable dans le cas.")
    rangees = []
    for brute in re.split(r"[;\n]", trouve.group(1)):
        morceaux = [x for x in re.split(r"[\s,]+", brute.strip()) if x]
        if not morceaux:
            continue
        try:
            rangees.append([float(x) for x in morceaux])
        except ValueError as erreur:
            raise ValueError(f"Valeur non numérique dans mpc.{champ} : {brute.strip()!r}") from erreur
    if not rangees:
        raise ValueError(f"Le bloc mpc.{champ} est vide.")
    largeurs = {len(r) for r in rangees}
    if len(largeurs) != 1:
        raise ValueError(f"Les rangées de mpc.{champ} n'ont pas toutes la même longueur.")
    if largeurs.pop() < colonnes_min:
        raise ValueError(f"mpc.{champ} doit avoir au moins {colonnes_min} colonnes.")
    return np.array(rangees, dtype=float)


def _scalaire(texte: str, champ: str) -> float:
    """Lit ``mpc.<champ> = valeur;``."""
    trouve = re.search(rf"mpc\.{champ}\s*=\s*([-+0-9.eE]+)\s*;", texte)
    if trouve is None:
        raise ValueError(f"mpc.{champ} introuvable dans le cas.")
    return float(trouve.group(1))


def _entiers(colonne: np.ndarray, nom: str) -> np.ndarray:
    """Convertit une colonne de flottants en entiers, en refusant les décimales."""
    if not np.all(np.isfinite(colonne)) or np.any(colonne != np.round(colonne)):
        raise ValueError(f"{nom} : des entiers sont requis.")
    return colonne.astype(int)


def lire_texte_matpower(texte: str, nom: str) -> CasMatpower:
    """
    Construit un ``CasMatpower`` à partir du texte d'un fichier de cas.

    Le texte n'est jamais évalué : on y cherche seulement la version du format,
    ``mpc.baseMVA``, ``mpc.bus`` et ``mpc.branch``. Seul le format version 2 est
    accepté, car c'est lui qui fixe la position des colonnes utilisées.

    Une branche dont l'état est non nul est considérée en service, comme dans
    MATPOWER. Une branche qui désigne un numéro de nœud absent de la table
    ``bus`` est refusée.

    Lot 3 : on lit aussi la résistance r des branches et, si le bloc existe,
    la table ``mpc.dcline`` des liaisons à courant continu (HVDC), seulement
    pour compter celles en service. Comme dans ``makeBdc`` de MATPOWER, une
    liaison HVDC n'entre PAS dans le laplacien : elle n'est pas une branche du
    graphe électrique.
    """
    version = re.search(r"mpc\.version\s*=\s*'([^']*)'", texte)
    if version is None or version.group(1).strip() != "2":
        raise ValueError("Seul le format de cas MATPOWER version 2 est accepté.")
    propre = _sans_commentaires(texte)
    base_mva = _scalaire(propre, "baseMVA")
    bus = _matrice(propre, "bus", colonnes_min=_BASE_KV + 1)
    branch = _matrice(propre, "branch", colonnes_min=_BR_STATUS + 1)

    noeuds = _entiers(bus[:, _BUS_I], "Les numéros de nœuds")
    types = _entiers(bus[:, _BUS_TYPE], "Les types de nœuds")
    indice = {int(numero): i for i, numero in enumerate(noeuds)}
    if len(indice) != len(noeuds):
        raise ValueError("Les numéros de nœuds MATPOWER doivent être uniques.")
    extremites = _entiers(branch[:, [_F_BUS, _T_BUS]], "Les extrémités des branches")
    try:
        branches = np.array([[indice[int(u)], indice[int(v)]] for u, v in extremites], dtype=int)
    except KeyError as erreur:
        raise ValueError(f"Une branche désigne le nœud {erreur.args[0]}, absent de mpc.bus.") from erreur

    n_hvdc = 0
    if re.search(r"mpc\.dcline\s*=", propre):
        dcline = _matrice(propre, "dcline", colonnes_min=_DC_STATUS + 1)
        n_hvdc = int(np.sum(dcline[:, _DC_STATUS] != 0))

    return CasMatpower(
        nom=nom,
        base_mva=base_mva,
        noeuds=noeuds,
        types_noeuds=types,
        tensions_base_kv=bus[:, _BASE_KV].copy(),
        branches=branches,
        reactances=branch[:, _BR_X].copy(),
        rapports=branch[:, _TAP].copy(),
        dephasages_deg=branch[:, _SHIFT].copy(),
        en_service=branch[:, _BR_STATUS] != 0,
        resistances=branch[:, _BR_R].copy(),
        n_liaisons_hvdc=n_hvdc,
    )


def lire_cas_matpower(chemin: str | Path, nom: str | None = None) -> CasMatpower:
    """
    Lit un fichier de cas MATPOWER (``.m``, format version 2).

    ``nom`` vaut par défaut le nom du fichier sans extension (par exemple
    ``case39``). Le fichier est lu en UTF-8, en remplaçant les rares octets
    invalides des commentaires, qui ne servent pas.
    """
    chemin = Path(chemin)
    if not chemin.is_file():
        raise FileNotFoundError(f"Cas MATPOWER introuvable : {chemin}")
    texte = chemin.read_text(encoding="utf-8", errors="replace")
    return lire_texte_matpower(texte, nom or chemin.stem)


# --------------------------------------------------------------------------
# Diagnostic structurel
# --------------------------------------------------------------------------


def _composantes(n: int, aretes: np.ndarray) -> np.ndarray:
    """Étiquette de composante connexe de chaque nœud (union-find)."""
    parent = list(range(n))

    def racine(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for u, v in aretes:
        ru, rv = racine(int(u)), racine(int(v))
        if ru != rv:
            parent[ru] = rv
    racines = [racine(i) for i in range(n)]
    _, etiquettes = np.unique(racines, return_inverse=True)
    return etiquettes


def ponts_graphe_simple(n: int, aretes: np.ndarray) -> set[tuple[int, int]]:
    """
    Ponts d'un graphe simple : arêtes dont le retrait déconnecte leurs extrémités.

    Une arête appartient à un cycle si et seulement si elle n'est pas un pont.
    Algorithme de Tarjan (temps de découverte et plus petit temps atteignable),
    écrit sans récursion pour ne pas dépendre de la profondeur de pile.
    ``aretes`` ne doit pas contenir de doublons ; chaque pont est rendu sous la
    forme (min, max).
    """
    voisins = [[] for _ in range(n)]
    for k, (u, v) in enumerate(aretes):
        voisins[int(u)].append((int(v), k))
        voisins[int(v)].append((int(u), k))
    decouverte = [-1] * n
    bas = [0] * n
    ponts: set[tuple[int, int]] = set()
    temps = 0
    for depart in range(n):
        if decouverte[depart] != -1:
            continue
        decouverte[depart] = bas[depart] = temps
        temps += 1
        pile = [(depart, -1, iter(voisins[depart]))]
        while pile:
            u, arete_parent, it = pile[-1]
            avance = False
            for v, k in it:
                if k == arete_parent:
                    continue
                if decouverte[v] == -1:
                    decouverte[v] = bas[v] = temps
                    temps += 1
                    pile.append((v, k, iter(voisins[v])))
                    avance = True
                    break
                bas[u] = min(bas[u], decouverte[v])
            if avance:
                continue
            pile.pop()
            if pile:
                p = pile[-1][0]
                bas[p] = min(bas[p], bas[u])
                if bas[u] > decouverte[p]:
                    ponts.add((min(p, u), max(p, u)))
    return ponts


def noeuds_dans_un_cycle(n: int, aretes: np.ndarray, ponts: set[tuple[int, int]]) -> np.ndarray:
    """Masque des nœuds touchés par au moins une arête qui n'est pas un pont."""
    masque = np.zeros(n, dtype=bool)
    for u, v in aretes:
        if (min(u, v), max(u, v)) not in ponts:
            masque[int(u)] = masque[int(v)] = True
    return masque


def _statistiques(valeurs: np.ndarray) -> dict:
    """Moyenne, écart-type, médiane, minimum et maximum d'une série."""
    return {
        "moyenne": float(np.mean(valeurs)),
        "ecart_type": float(np.std(valeurs)),
        "mediane": float(np.median(valeurs)),
        "min": float(np.min(valeurs)),
        "max": float(np.max(valeurs)),
    }


def diagnostic_structurel(cas: CasMatpower) -> dict:
    """
    Mesure la structure du graphe formé par les branches EN SERVICE.

    Deux graphes sont distingués, car ils répondent à deux questions :

    - le **multigraphe** garde chaque branche, lignes parallèles comprises :
      c'est lui que voit le modèle DC (deux lignes parallèles additionnent
      leurs susceptances) ;
    - le **graphe simple** fusionne les branches parallèles en une seule
      arête : c'est lui que voient les centralités topologiques T, qui comptent
      des voisins et des sauts.

    Grandeurs rendues (dictionnaire sérialisable en JSON) :

    - tailles : nœuds, branches totales, en service, hors service ;
    - connexité : nombre de composantes, taille de la plus grande, nœuds
      isolés (degré nul) et nœuds de type 4 (isolés selon MATPOWER) ;
    - degrés : statistiques et distribution, dans le graphe simple (nombre de
      voisins distincts) et dans le multigraphe ;
    - lignes parallèles : chaque paire de nœuds reliée par plus d'une branche ;
    - transformateurs : rapport non nul, rapport hors de {0, 1}, déphasage non
      nul, branches dont les deux extrémités ont des tensions de base
      différentes ;
    - réactances : nombre de valeurs nulles et négatives, minimum et maximum ;
    - cycles : rang cyclomatique mu = m - n + c (nombre de boucles
      indépendantes) dans les deux graphes, et deux normalisations PROPOSÉES,
      non adoptées : mu / (2n - 5), le « meshedness » de Buhl et al. (2004),
      qui vaut 1 pour un graphe planaire maximal ; et mu / m, le rapport du
      nombre de boucles indépendantes au nombre d'arêtes. Attention : mu / m
      n'est PAS la fraction des arêtes qui appartiennent à un cycle ;
    - appartenance réelle aux cycles, par identification des ponts du graphe
      simple (une arête est un pont si la retirer déconnecte ses extrémités) :
      fraction des arêtes qui ne sont pas des ponts, et fraction des nœuds
      touchés par au moins une arête hors pont ;
    - tensions de base : nombre de nœuds par niveau (kV).

    La normalisation du maillage n'est pas choisie ici : c'est une décision
    ouverte de la feuille de route (#17).
    """
    n = cas.n_noeuds
    actives = cas.branches[cas.en_service]
    m_multi = len(actives)
    paires = Counter(tuple(sorted(map(int, e))) for e in actives)
    m_simple = len(paires)

    etiquettes = _composantes(n, actives)
    tailles = np.bincount(etiquettes)
    c = len(tailles)

    degre_multi = np.bincount(actives.ravel(), minlength=n)
    voisins = [set() for _ in range(n)]
    for u, v in paires:
        voisins[u].add(v)
        voisins[v].add(u)
    degre_simple = np.array([len(s) for s in voisins])

    paralleles = [
        {"noeud_a": int(cas.noeuds[u]), "noeud_b": int(cas.noeuds[v]), "branches": k}
        for (u, v), k in sorted(paires.items()) if k > 1
    ]

    x = cas.reactances[cas.en_service]
    tau = cas.rapports[cas.en_service]
    phi = cas.dephasages_deg[cas.en_service]
    kv = cas.tensions_base_kv
    tensions_differentes = kv[actives[:, 0]] != kv[actives[:, 1]]

    mu_multi = m_multi - n + c
    ponts = ponts_graphe_simple(n, np.array(sorted(paires), dtype=int).reshape(-1, 2))
    dans_cycle = noeuds_dans_un_cycle(n, np.array(sorted(paires), dtype=int).reshape(-1, 2), ponts)
    mu_simple = m_simple - n + c
    niveaux = Counter(float(v) for v in kv)

    return {
        "cas": cas.nom,
        "base_mva": float(cas.base_mva),
        "n_noeuds": n,
        "n_branches_total": cas.n_branches,
        "n_branches_en_service": m_multi,
        "n_branches_hors_service": int(cas.n_branches - m_multi),
        "n_aretes_simples": m_simple,
        "n_composantes": c,
        "connexe": bool(c == 1),
        "taille_plus_grande_composante": int(tailles.max()),
        "n_noeuds_degre_nul": int(np.sum(degre_simple == 0)),
        "n_noeuds_type_isole": int(np.sum(cas.types_noeuds == 4)),
        "degre_simple": _statistiques(degre_simple),
        "degre_multigraphe": _statistiques(degre_multi),
        "distribution_degre_simple": {int(k): int(v) for k, v in sorted(Counter(degre_simple.tolist()).items())},
        "n_noeuds_feuilles": int(np.sum(degre_simple == 1)),
        "n_paires_paralleles": len(paralleles),
        "n_branches_dans_paires_paralleles": int(sum(p["branches"] for p in paralleles)),
        "paires_paralleles": paralleles,
        "n_rapport_non_nul": int(np.sum(tau != 0)),
        "n_rapport_hors_0_1": int(np.sum((tau != 0) & (tau != 1))),
        "n_dephasage_non_nul": int(np.sum(phi != 0)),
        "n_tensions_base_differentes": int(np.sum(tensions_differentes)),
        "n_reactances_nulles": int(np.sum(x == 0)),
        "n_reactances_negatives": int(np.sum(x < 0)),
        "reactance_min_pu": float(np.min(x)),
        "reactance_max_pu": float(np.max(x)),
        "rang_cyclomatique_multigraphe": int(mu_multi),
        "rang_cyclomatique_simple": int(mu_simple),
        "maillage_buhl_simple": float(mu_simple / (2 * n - 5)) if n > 2 else float("nan"),
        "rapport_cyclomatique_aretes_simple": float(mu_simple / m_simple) if m_simple else float("nan"),
        "fraction_aretes_dans_un_cycle": float(1 - len(ponts) / m_simple) if m_simple else float("nan"),
        "fraction_noeuds_dans_un_cycle": float(np.mean(dans_cycle)),
        "niveaux_tension_kv": {f"{k:g}": int(v) for k, v in sorted(niveaux.items())},
    }


def table_branches(cas: CasMatpower) -> list[dict]:
    """
    Une ligne par branche, dans l'ordre du fichier, pour l'écriture sur disque.

    Chaque ligne donne l'indice interne de la branche, les numéros MATPOWER et
    les indices internes de ses extrémités, x (pu), le rapport et le déphasage
    bruts, l'état, et un identifiant de groupe parallèle : les branches en
    service qui relient la même paire de nœuds partagent ce groupe (-1 si la
    branche est seule ou hors service).
    """
    actives = np.flatnonzero(cas.en_service)
    groupes: dict[tuple[int, int], list[int]] = {}
    for k in actives:
        groupes.setdefault(tuple(sorted(map(int, cas.branches[k]))), []).append(int(k))
    groupe_de = {}
    numero = 0
    for cle in sorted(groupes):
        if len(groupes[cle]) > 1:
            for k in groupes[cle]:
                groupe_de[k] = numero
            numero += 1
    lignes = []
    for k, (u, v) in enumerate(cas.branches):
        lignes.append({
            "branche": k,
            "indice_a": int(u), "indice_b": int(v),
            "noeud_a": int(cas.noeuds[u]), "noeud_b": int(cas.noeuds[v]),
            "x_pu": float(cas.reactances[k]),
            "rapport": float(cas.rapports[k]),
            "dephasage_deg": float(cas.dephasages_deg[k]),
            "en_service": int(cas.en_service[k]),
            "groupe_parallele": groupe_de.get(k, -1),
        })
    return lignes


def table_noeuds(cas: CasMatpower) -> list[dict]:
    """Une ligne par nœud : indice interne, numéro MATPOWER, type, kV, degrés, cycle."""
    actives = cas.branches[cas.en_service]
    simples = np.array(sorted({tuple(sorted(map(int, e))) for e in actives}), dtype=int).reshape(-1, 2)
    cycle = noeuds_dans_un_cycle(cas.n_noeuds, simples, ponts_graphe_simple(cas.n_noeuds, simples))
    degre_multi = np.bincount(actives.ravel(), minlength=cas.n_noeuds)
    voisins = [set() for _ in range(cas.n_noeuds)]
    for u, v in actives:
        voisins[int(u)].add(int(v))
        voisins[int(v)].add(int(u))
    return [
        {
            "indice": i,
            "noeud": int(cas.noeuds[i]),
            "type": int(cas.types_noeuds[i]),
            "tension_base_kv": float(cas.tensions_base_kv[i]),
            "degre_simple": len(voisins[i]),
            "degre_multigraphe": int(degre_multi[i]),
            "dans_un_cycle": int(cycle[i]),
        }
        for i in range(cas.n_noeuds)
    ]


# --------------------------------------------------------------------------
# Lot 3 : réactances et validité du modèle DC
# --------------------------------------------------------------------------


def _resume(valeurs: np.ndarray) -> dict:
    """Statistiques descriptives d'une série (NaN partout si elle est vide)."""
    v = np.asarray(valeurs, dtype=float)
    if v.size == 0:
        return {"n": 0} | {k: float("nan") for k in ("moyenne", "ecart_type", "coefficient_variation",
                                                     "min", "q1", "mediane", "q3", "max")}
    moyenne = float(np.mean(v))
    ecart = float(np.std(v))
    return {"n": int(v.size), "moyenne": moyenne, "ecart_type": ecart,
            "coefficient_variation": ecart / moyenne if moyenne != 0 else float("nan"),
            "min": float(np.min(v)), "q1": float(np.percentile(v, 25)), "mediane": float(np.median(v)),
            "q3": float(np.percentile(v, 75)), "max": float(np.max(v))}


def statistiques_reactances(cas: CasMatpower) -> list[dict]:
    """
    Statistiques descriptives des réactances des branches EN SERVICE (lot 3).

    Trois séries, à ne pas confondre :

    - ``x_brute`` : la réactance x de la table ``branch``, une valeur par branche ;
    - ``x_tau`` : la longueur électrique élémentaire x * tau (tau = 1 si le
      rapport vaut 0), une valeur par branche, comme ``makeBdc`` ;
    - ``x_equivalente`` : la longueur des arêtes effectivement utilisées par F
      et K, après fusion des branches parallèles (1 / somme des 1/(x tau)).
      Elle n'est définie que si toutes les longueurs x * tau sont strictement
      positives ; sinon la ligne vaut NaN (le cas est hors conventions).

    Écart-type de population (ddof = 0) ; coefficient de variation = écart-type
    / moyenne ; quartiles par interpolation linéaire (NumPy).
    """
    actives = cas.branches[cas.en_service]
    x = cas.reactances[cas.en_service]
    tau = cas.rapports[cas.en_service]
    x_tau = x * np.where(tau == 0, 1.0, tau)
    lignes = [{"cas": cas.nom, "grandeur": "x_brute", **_resume(x)},
              {"cas": cas.nom, "grandeur": "x_tau", **_resume(x_tau)}]
    if np.all(x_tau > 0):
        somme_b: dict[tuple[int, int], float] = {}
        for (u, v), xe in zip(actives.tolist(), x_tau):
            cle = (min(u, v), max(u, v))
            somme_b[cle] = somme_b.get(cle, 0.0) + 1.0 / xe
        x_eq = np.array([1.0 / somme_b[c] for c in sorted(somme_b)])
    else:
        x_eq = np.array([])
    lignes.append({"cas": cas.nom, "grandeur": "x_equivalente", **_resume(x_eq)})
    return lignes


def particularites_modele_dc(cas: CasMatpower) -> dict:
    """
    Particularités qui touchent la validité du modèle DC (lot 3).

    Le modèle DC suppose des branches surtout réactives (r << x). On rend donc
    la distribution du rapport r/x des branches en service de réactance
    positive, et le nombre de branches où r >= x. On compte aussi les liaisons
    HVDC en service (``mpc.dcline``), qui ne sont pas des branches du graphe,
    les déphaseurs et les réactances non positives, que nos conventions
    refusent. Ce sont des signalements : la fonction ne modifie rien.
    """
    s = cas.en_service
    x = cas.reactances[s]
    tau = cas.rapports[s]
    x_tau = x * np.where(tau == 0, 1.0, tau)
    ligne = {"cas": cas.nom, "n_liaisons_hvdc_en_service": int(cas.n_liaisons_hvdc),
             "n_dephaseurs_en_service": int(np.sum(cas.dephasages_deg[s] != 0)),
             "n_x_tau_non_positif": int(np.sum(x_tau <= 0))}
    if cas.resistances is None:
        return ligne | {"r_sur_x_mediane": float("nan"), "r_sur_x_q3": float("nan"),
                        "r_sur_x_max": float("nan"), "n_r_superieur_ou_egal_x": -1,
                        "n_resistances_negatives": -1}
    r = cas.resistances[s]
    positif = x > 0
    rapport = r[positif] / x[positif]
    return ligne | {
        "r_sur_x_mediane": float(np.median(rapport)) if rapport.size else float("nan"),
        "r_sur_x_q3": float(np.percentile(rapport, 75)) if rapport.size else float("nan"),
        "r_sur_x_max": float(np.max(rapport)) if rapport.size else float("nan"),
        "n_r_superieur_ou_egal_x": int(np.sum(rapport >= 1.0)),
        "n_resistances_negatives": int(np.sum(r < 0)),
    }
