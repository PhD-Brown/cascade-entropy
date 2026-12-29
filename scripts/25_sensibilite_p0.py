"""
SO2 — sensibilité à la probabilité d'avarie spontanée p0.

Compare deux campagnes de `07_dynamique_lente.py` qui ne diffèrent que par p0 :
la référence (`so2-G-scan`, p0 = 1e-4) et la campagne complémentaire
(`so2-p0-0005`, p0 = 0,005, valeur inscrite sur la Fig. 7 de Carreras et al.,
Chaos 14, 643, 2004). Le script ne simule rien : il lit les séries sur disque.

Il refuse de comparer deux campagnes dont un autre paramètre diffère.

Grandeurs calculées sur le régime stationnaire, pour chaque G
-------------------------------------------------------------
- blackouts par 300 jours, lignes tombées par blackout ;
- part des blackouts à plus de 15 lignes, et leur nombre par 300 jours : c'est
  ce nombre qui teste l'hypothèse de dilution ;
- grands blackouts par cycle de renforcement, T = ln(mu) / ln(lambda_jour) ;
- « puissance livrée » selon trois définitions, car l'article ne précise pas
  celle de la Fig. 7 :
    fraction_servie       moyenne des fractions servies chaque jour
                          (définition du script 08) ;
    livree_absolue        somme de la puissance livrée / somme de la demande
                          moyenne, donc pondérée par la croissance ;
    livree_jours_blackout puissance livrée / demande moyenne, moyenne sur les
                          seuls jours de blackout.

Sorties : data/25_sensibilite_p0/<sortie>/
    comparaison.csv, predictions.csv, metadata.json

Exemple
-------
    python scripts/25_sensibilite_p0.py --essai so2-p0-0005
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "1.0.0"
RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RUNS = RACINE / "data" / "07_dynamique_lente" / "runs"
DOSSIER_SORTIE = RACINE / "data" / "25_sensibilite_p0"
PREDICTIONS = RACINE / "docs" / "so2_predictions_p0.json"

# Mêmes conventions que 07_dynamique_lente.py et 08_analyse_so2.py.
SEUIL_BLACKOUT = 1e-9
FENETRE = 300
SEUIL_GRAND = 15

# Seules différences admises entre les deux campagnes.
CLES_LIBRES = {"p0", "tailles", "G", "script_version", "notes_scientifiques"}
GRANDEURS_PREDITES = ("blackouts_par_300j", "lignes_par_blackout", "part_grands",
                      "grands_par_300j", "livree_jours_blackout")


def lire_config(run_dir: Path) -> dict:
    """Configuration enregistrée d'un run."""
    chemin = Path(run_dir) / "metadata.json"
    if not chemin.exists():
        raise FileNotFoundError(f"Run introuvable : {run_dir}")
    return json.loads(chemin.read_text(encoding="utf-8"))["config"]


def verifier_comparables(reference: dict, essai: dict) -> None:
    """Refuse deux campagnes qui diffèrent par autre chose que p0."""
    cles = (set(reference) | set(essai)) - CLES_LIBRES
    ecarts = [f"{c} : {reference.get(c)} / {essai.get(c)}" for c in sorted(cles)
              if reference.get(c) != essai.get(c)]
    if ecarts:
        raise ValueError("Campagnes non comparables, " + " ; ".join(ecarts))


def periode_cycle(mu: float, lambda_annuel: float) -> float:
    """Période des renforcements, ln(mu) / ln(lambda_jour), en jours."""
    if mu <= 1 or lambda_annuel <= 1:
        raise ValueError("mu et lambda_annuel doivent être > 1.")
    return float(np.log(mu) / (np.log(lambda_annuel) / 365.0))


def observables(series: dict, transitoire: int, periode: float) -> dict:
    """Observables stationnaires d'un cas (voir l'en-tête du module)."""
    demande = np.asarray(series["demande_totale"], dtype=float)[transitoire:]
    moyenne = np.asarray(series["demande_moyenne"], dtype=float)[transitoire:]
    deleste = np.asarray(series["delestage_total"], dtype=float)[transitoire:]
    lignes = np.asarray(series["n_lignes_tombees"], dtype=float)[transitoire:]
    if demande.size == 0:
        raise ValueError("Aucun jour après le transitoire.")
    b = deleste > SEUIL_BLACKOUT * moyenne
    grands = b & (lignes > SEUIL_GRAND)
    n, n_b, n_g = demande.size, int(b.sum()), int(grands.sum())
    livree = demande - deleste
    nan = float("nan")
    return {
        "jours": n,
        "n_blackouts": n_b,
        "n_grands": n_g,
        "blackouts_par_300j": FENETRE * n_b / n,
        "lignes_par_blackout": float(lignes[b].mean()) if n_b else nan,
        "part_grands": n_g / n_b if n_b else nan,
        "grands_par_300j": FENETRE * n_g / n,
        "grands_par_cycle": n_g * periode / n,
        "fraction_servie": float(np.mean(1.0 - deleste / demande)),
        "livree_absolue": float(livree.sum() / moyenne.sum()),
        "livree_jours_blackout": float((livree[b] / moyenne[b]).mean()) if n_b else nan,
    }


def analyser_run(run_dir: Path, n_noeuds: int) -> dict[float, dict]:
    """Observables de tous les cas terminés d'une taille, indexés par G."""
    run_dir = Path(run_dir)
    config = lire_config(run_dir)
    periode = periode_cycle(config["mu"], config["lambda_annuel"])
    resultats = {}
    for G in config["G"]:
        jeton = f"{float(G):.4f}".replace(".", "p")
        chemin = run_dir / f"cas_N{n_noeuds}_G{jeton}.npz"
        if not chemin.exists():
            raise FileNotFoundError(f"Cas manquant : {chemin.name}")
        with np.load(chemin, allow_pickle=False) as d:
            if d["jour"].size != config["jours"]:
                raise ValueError(f"{chemin.name} incomplet : {d['jour'].size} jours "
                                 f"sur {config['jours']}. Reprendre avec --resume.")
            resultats[float(G)] = observables(d, int(config["transitoire"]), periode)
    return resultats


def comparer_predictions(mesures: dict[float, dict], predictions: dict) -> list[dict]:
    """Une ligne par G et par grandeur : prédit, mesuré, écart relatif."""
    lignes = []
    for cas in predictions["cas"]:
        G = float(cas["G"])
        if G not in mesures:
            continue
        for nom in GRANDEURS_PREDITES:
            predit, mesure = float(cas[nom]), float(mesures[G][nom])
            lignes.append({"G": G, "grandeur": nom, "predit": predit, "mesure": mesure,
                           "ecart_relatif": mesure / predit - 1.0})
    return lignes


def verdict_dilution(mesures: dict[float, dict], predictions: dict) -> str:
    """Applique le critère fixé avant la campagne, sans l'ajuster."""
    critere = predictions["critere_dilution"]
    valeur = mesures[float(critere["G"])]["grands_par_300j"]
    bas, haut = critere["grands_par_300j"]
    etat = "compatible" if bas <= valeur <= haut else "écartée"
    return (f"Dilution {etat} : {valeur:.2f} grand blackout par 300 jours à "
            f"G = {critere['G']:g} (intervalle fixé d'avance : {bas} à {haut}).")


def ecrire_csv(chemin: Path, lignes: list[dict]) -> None:
    with chemin.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", default="so2-G-scan")
    p.add_argument("--essai", default="so2-p0-0005")
    p.add_argument("--n-noeuds", type=int, default=94)
    p.add_argument("--runs", type=Path, default=DOSSIER_RUNS)
    p.add_argument("--predictions", type=Path, default=PREDICTIONS)
    p.add_argument("--sortie", type=Path, default=None,
                   help="Dossier de sortie (défaut : data/25_sensibilite_p0/<essai>).")
    args = p.parse_args(argv)

    sortie = args.sortie or DOSSIER_SORTIE / args.essai
    if sortie.exists():
        raise SystemExit(f"{sortie} existe déjà : choisir un autre --sortie.")
    dossiers = {"reference": args.runs / args.reference, "essai": args.runs / args.essai}
    configs = {nom: lire_config(d) for nom, d in dossiers.items()}
    verifier_comparables(configs["reference"], configs["essai"])
    mesures = {nom: analyser_run(d, args.n_noeuds) for nom, d in dossiers.items()}
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))

    tableau = [{"campagne": nom, "p0": configs[nom]["p0"], "G": G, **valeurs}
               for nom in mesures for G, valeurs in sorted(mesures[nom].items())]
    lignes = comparer_predictions(mesures["essai"], predictions)
    verdict = verdict_dilution(mesures["essai"], predictions)

    sortie.mkdir(parents=True)
    ecrire_csv(sortie / "comparaison.csv", tableau)
    ecrire_csv(sortie / "predictions.csv", lignes)
    (sortie / "metadata.json").write_text(json.dumps({
        "script_version": SCRIPT_VERSION,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "n_noeuds": args.n_noeuds, "configs": configs,
        "predictions": predictions, "verdict": verdict,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    entete = ("p0", "G", "bo/300j", "lignes/bo", "part>15", "grands/300j",
              "grands/cycle", "servie", "absolue", "jours bo")
    print(" ".join(f"{t:>12s}" for t in entete))
    for r in tableau:
        print(" ".join(f"{v:12.4g}" for v in (
            r["p0"], r["G"], r["blackouts_par_300j"], r["lignes_par_blackout"],
            r["part_grands"], r["grands_par_300j"], r["grands_par_cycle"],
            r["fraction_servie"], r["livree_absolue"], r["livree_jours_blackout"])))
    print("\nPrédictions à G = 2 :")
    for r in lignes:
        if r["G"] == 2.0:
            print(f"  {r['grandeur']:24s} prédit {r['predit']:8.4g}   "
                  f"mesuré {r['mesure']:8.4g}   écart {r['ecart_relatif']:+.1%}")
    print(f"\n{verdict}\nSorties : {sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
