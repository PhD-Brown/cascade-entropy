"""
Lot 1 de l'option B : lecture et diagnostic structurel des réseaux MATPOWER.

Feuille de route : issue #17, phase C (« cas de référence et choix du troisième
réseau »). Ce script ne calcule AUCUNE centralité. Pour chaque cas MATPOWER
fourni, il :

1. lit le fichier .m (format version 2) sans l'exécuter ;
2. vérifie son empreinte SHA-256 contre la version épinglée de MATPOWER,
   quand le cas en fait partie ;
3. mesure la structure du graphe : connexité, degrés, lignes parallèles,
   transformateurs, réactances nulles ou négatives, rang cyclomatique ;
4. écrit les tables de nœuds et de branches, qui serviront d'entrée au lot 2
   (calcul des centralités) sans qu'il ait besoin de relire les .m.

Les fichiers de cas ne sont PAS dans le dépôt : on les télécharge dans
``data/matpower/`` (dossier non versionné) depuis la version épinglée de
MATPOWER. Voir ``URL_MATPOWER`` et ``SHA256_ATTENDUS`` plus bas.

Sorties (un run n'en écrase jamais un autre) :

    data/13_reseaux_matpower/runs/<run-id>/
        diagnostic_reseaux.csv     une ligne par cas, grandeurs scalaires
        <cas>_diagnostic.json      diagnostic complet (distribution des degrés,
                                   paires parallèles, niveaux de tension)
        <cas>_noeuds.csv           indice interne, numéro MATPOWER, type, kV, degrés
        <cas>_branches.csv         extrémités, x (pu), rapport, déphasage, état,
                                   groupe parallèle
        reactances.csv             (lot 3) statistiques de x, x*tau et x équivalente
        particularites_dc.csv      (lot 3) r/x, HVDC, déphaseurs, x non positives
        metadata.json              entrées (chemins, SHA-256), versions, paramètres
    figures/13_reseaux_matpower/runs/<run-id>/
        distribution_degres.png / .pdf

Usage (PowerShell), depuis la racine du dépôt :

    python scripts\\13_reseaux_matpower.py --run-id lot1
    python scripts\\13_reseaux_matpower.py --run-id essai --cas data\\matpower\\case39.m

Sans ``--cas``, le script prend case39, case118 et case_ACTIVSg200 dans
``data/matpower/``. Durée : quelques secondes.

Lot 3 (version 1.2.0) : l'option ``--lot3`` prend les 12 cas retenus le
18 décembre (``CAS_LOT3``) ; les empreintes des 12 fichiers sont épinglées ;
deux tables s'ajoutent (``reactances.csv``, ``particularites_dc.csv``). Les
sorties des versions précédentes sont inchangées.

    python scripts\\13_reseaux_matpower.py --run-id lot3 --lot3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cascade_entropy.chemins import DOSSIER_DATA, DOSSIER_FIGURES  # noqa: E402
from cascade_entropy.reseaux_matpower import (  # noqa: E402
    diagnostic_structurel,
    lire_cas_matpower,
    particularites_modele_dc,
    statistiques_reactances,
    table_branches,
    table_noeuds,
)

SCRIPT_VERSION = "1.2.0"

# Version de MATPOWER dont proviennent les cas (commit du dépôt officiel).
COMMIT_MATPOWER = "a3a6d8241ef594244c93c14ea49e825c171c2e1b"
URL_MATPOWER = f"https://raw.githubusercontent.com/MATPOWER/matpower/{COMMIT_MATPOWER}/data/"

# Empreintes des fichiers à ce commit. Un écart ne bloque pas le script, mais
# il est signalé et écrit dans metadata.json.
SHA256_ATTENDUS = {
    "case39": "440833f998d1d8768c620477dacb6afd4e03f25f394bb0d200524513ad3fdc3c",
    "case118": "bc2e6f22b4b9e776572885ee4b50e4f4ab2ee0c5577e9126e86d906f14c4b5f7",
    "case_ACTIVSg200": "579a07884b01e71a90a6ebf4cb28ef7c4a4f3f93032a9910de0f74903a54dd38",
    # Lot 3 (18 décembre 2026) : neuf cas ajoutés, même commit.
    "case14": "2ffc4e1b734ae6c5e92dbe68b4e36010ed695a4bbcc4d065c74c4fbc39fcf3c1",
    "case24_ieee_rts": "a383a9001fd03ab54b2bc590364a71119fd07e82ab814adfd824ce08f9eb26ce",
    "case30": "3d9030311259b553be85d02336b7e1bcb24ec04775bee6671bdb62d18e4e2137",
    "case_ieee30": "b3bcc6165577e9e70a39af98f808405233a184289056cab8ce35fbc5a3ad953e",
    "case57": "2218325a6e8fe6c7b8b28202f523670459268075a6fd41b4959d66f17d47d28b",
    "case59": "548c63ea26bb9669795b3813bdea414f43511714a05c7562530e9de2130173f5",
    "case_RTS_GMLC": "7ce24433cf12711e31a571836dd98e27fc38d523fa472cf3e15bf848cb27056a",
    "case_ACTIVSg500": "8ca6d54ea5179eeb03fe29d7b645618e7a86338c172247e81687476660f6dcbe",
    "case_ACTIVSg2000": "8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b",
}
CAS_PAR_DEFAUT = ("case39", "case118", "case_ACTIVSg200")
# Les 12 cas admissibles retenus pour le lot 3, par taille croissante.
CAS_LOT3 = ("case14", "case24_ieee_rts", "case30", "case_ieee30", "case39", "case57", "case59",
            "case_RTS_GMLC", "case118", "case_ACTIVSg200", "case_ACTIVSg500", "case_ACTIVSg2000")

# Colonnes scalaires du tableau comparatif, dans l'ordre d'affichage.
COLONNES = (
    "cas", "n_noeuds", "n_branches_total", "n_branches_en_service", "n_aretes_simples",
    "connexe", "n_composantes", "n_noeuds_feuilles", "n_paires_paralleles",
    "n_branches_dans_paires_paralleles", "n_rapport_non_nul", "n_rapport_hors_0_1",
    "n_dephasage_non_nul", "n_tensions_base_differentes", "n_reactances_nulles",
    "n_reactances_negatives", "reactance_min_pu", "reactance_max_pu",
    "degre_simple_moyen", "degre_simple_max", "rang_cyclomatique_multigraphe",
    "rang_cyclomatique_simple", "maillage_buhl_simple", "rapport_cyclomatique_aretes_simple",
    "fraction_aretes_dans_un_cycle", "fraction_noeuds_dans_un_cycle",
    "n_niveaux_tension",
)


def sha256(chemin: Path) -> str:
    """Empreinte SHA-256 d'un fichier."""
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def ligne_tableau(diag: dict) -> dict:
    """Réduit un diagnostic complet aux colonnes scalaires du tableau comparatif."""
    ligne = {cle: diag[cle] for cle in COLONNES if cle in diag}
    ligne["degre_simple_moyen"] = diag["degre_simple"]["moyenne"]
    ligne["degre_simple_max"] = diag["degre_simple"]["max"]
    ligne["n_niveaux_tension"] = len(diag["niveaux_tension_kv"])
    return {cle: ligne[cle] for cle in COLONNES}


def ecrire_csv(chemin: Path, lignes: list[dict]) -> None:
    """Écrit une liste de dictionnaires en CSV (colonnes de la première ligne)."""
    with chemin.open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


def figure_degres(diagnostics: list[dict], dossier: Path) -> list[Path]:
    """
    Distribution des degrés (graphe simple) de chaque cas, en fraction des nœuds.

    Une courbe par cas, sur les mêmes axes, pour comparer directement les
    formes. L'axe vertical est logarithmique : la queue des forts degrés reste
    lisible à côté des nombreux nœuds de degré 1 ou 2.
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    marqueurs = ("o", "s", "^", "D", "v")
    for k, diag in enumerate(diagnostics):
        distribution = {int(d): c for d, c in diag["distribution_degre_simple"].items()}
        degres = np.array(sorted(distribution))
        fractions = np.array([distribution[d] for d in degres]) / diag["n_noeuds"]
        ax.plot(degres, fractions, marker=marqueurs[k % len(marqueurs)], linewidth=1.5,
                label=f"{diag['cas']} (n = {diag['n_noeuds']}, degré moyen "
                      f"{diag['degre_simple']['moyenne']:.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("Degré k (nombre de voisins distincts)", fontsize=11)
    ax.set_ylabel("Fraction des nœuds de degré k", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    sorties = []
    for extension in ("png", "pdf"):
        chemin = dossier / f"distribution_degres.{extension}"
        fig.savefig(chemin, dpi=200)
        sorties.append(chemin)
    plt.close(fig)
    return sorties


def analyser(chemins: list[Path], run_id: str, dossier_data: Path, dossier_figures: Path) -> dict:
    """
    Lit chaque cas, écrit ses tables et son diagnostic, puis le tableau commun.

    Refuse d'écrire si le dossier du run existe déjà : un run n'en écrase
    jamais un autre. Rend le contenu de metadata.json.
    """
    sortie = dossier_data / "13_reseaux_matpower" / "runs" / run_id
    figures = dossier_figures / "13_reseaux_matpower" / "runs" / run_id
    if sortie.exists() or figures.exists():
        raise FileExistsError(f"Le run '{run_id}' existe déjà ; choisir un autre --run-id.")
    noms = [chemin.stem for chemin in chemins]
    if len(set(noms)) != len(noms):
        raise ValueError("Deux cas portent le même nom de fichier.")
    cas_lus = [lire_cas_matpower(chemin) for chemin in chemins]  # tout lire avant d'écrire

    sortie.mkdir(parents=True)
    figures.mkdir(parents=True)
    diagnostics, entrees = [], []
    for chemin, cas in zip(chemins, cas_lus):
        diag = diagnostic_structurel(cas)
        diagnostics.append(diag)
        (sortie / f"{cas.nom}_diagnostic.json").write_text(
            json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
        ecrire_csv(sortie / f"{cas.nom}_noeuds.csv", table_noeuds(cas))
        ecrire_csv(sortie / f"{cas.nom}_branches.csv", table_branches(cas))
        empreinte = sha256(chemin)
        attendue = SHA256_ATTENDUS.get(cas.nom)
        entrees.append({
            "cas": cas.nom,
            "chemin": str(chemin),
            "sha256": empreinte,
            "sha256_attendu": attendue,
            "conforme_matpower_epingle": None if attendue is None else empreinte == attendue,
        })
    ecrire_csv(sortie / "diagnostic_reseaux.csv", [ligne_tableau(d) for d in diagnostics])
    ecrire_csv(sortie / "reactances.csv", [l for cas in cas_lus for l in statistiques_reactances(cas)])
    ecrire_csv(sortie / "particularites_dc.csv", [particularites_modele_dc(cas) for cas in cas_lus])
    images = figure_degres(diagnostics, figures)

    metadata = {
        "script": "13_reseaux_matpower.py",
        "version_script": SCRIPT_VERSION,
        "run_id": run_id,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit_matpower_epingle": COMMIT_MATPOWER,
        "entrees": entrees,
        "sorties_figures": [str(p) for p in images],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "remarques": [
            "Aucune centralité n'est calculée dans ce lot.",
            "Les branches parallèles et hors service sont conservées telles quelles.",
            "Les normalisations du maillage sont des propositions, non adoptées (#17).",
            "Les liaisons HVDC (mpc.dcline) ne sont pas des branches du graphe (comme makeBdc).",
        ],
    }
    (sortie / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return metadata


def chemins_cas(arguments: list[str] | None, dossier_cas: Path, lot3: bool = False) -> list[Path]:
    """Résout les cas demandés : chemins explicites, les 12 cas du lot 3, ou les trois cas par défaut."""
    if arguments and lot3:
        raise ValueError("--cas et --lot3 ne se combinent pas.")
    if arguments:
        return [Path(a) for a in arguments]
    return [dossier_cas / f"{nom}.m" for nom in (CAS_LOT3 if lot3 else CAS_PAR_DEFAUT)]


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--run-id", required=True, help="nom du run (dossier de sortie)")
    parser.add_argument("--cas", nargs="+", help="chemins des fichiers .m (défaut : 3 cas)")
    parser.add_argument("--dossier-cas", type=Path, default=DOSSIER_DATA / "matpower",
                        help="dossier des cas par défaut (défaut : data/matpower)")
    parser.add_argument("--lot3", action="store_true",
                        help="prendre les 12 cas du lot 3 dans --dossier-cas")
    args = parser.parse_args(argv)

    if args.cas and args.lot3:
        print("--cas et --lot3 ne se combinent pas.", file=sys.stderr)
        return 2
    chemins = chemins_cas(args.cas, args.dossier_cas, args.lot3)
    manquants = [str(c) for c in chemins if not c.is_file()]
    if manquants:
        print("Cas introuvables :", *manquants, sep="\n  ", file=sys.stderr)
        print(f"Les télécharger depuis {URL_MATPOWER}", file=sys.stderr)
        return 1
    metadata = analyser(chemins, args.run_id, DOSSIER_DATA, DOSSIER_FIGURES)
    for entree in metadata["entrees"]:
        etat = {True: "conforme", False: "DIFFÉRENT de la version épinglée",
                None: "hors liste épinglée"}[entree["conforme_matpower_epingle"]]
        print(f"{entree['cas']:<18} SHA-256 {etat}")
    tableau = DOSSIER_DATA / "13_reseaux_matpower" / "runs" / args.run_id / "diagnostic_reseaux.csv"
    with tableau.open(encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    def court(valeur: str) -> str:
        """Abrège les flottants à 4 chiffres significatifs pour l'affichage."""
        return f"{float(valeur):.4g}" if "." in valeur else valeur

    print(f"{'':<36}" + "".join(f"{ligne['cas']:>18}" for ligne in lignes))
    for cle in COLONNES[1:]:
        print(f"{cle:<36}" + "".join(f"{court(ligne[cle]):>18}" for ligne in lignes))
    print(f"\nSorties : {tableau.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
