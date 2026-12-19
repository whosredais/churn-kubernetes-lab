"""Comparaison pédagogique des moyennes numériques aux données d'entraînement."""
import argparse
import json
import os
from collections import deque
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main(last_n=200, z_threshold=2.5):
    stats = json.loads((ROOT/"registry/train_stats.json").read_text(encoding="utf-8"))
    with (ROOT/"logs/predictions.log").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in deque(stream, maxlen=last_n) if line.strip()]
    if not rows:
        raise ValueError("Aucune prédiction à analyser.")
    df = pd.json_normalize(rows)
    result = {"requests": len(rows), "z_threshold": z_threshold, "features": {},
              "monitoring_token_configured": bool(os.getenv("MONITORING_TOKEN"))}
    for feature, ref in stats.items():
        observed = float(df["features."+feature].mean())
        difference = abs(observed-ref["mean"])
        std = float(ref["std"])
        z = difference/std if std > 1e-9 else (0.0 if difference < 1e-9 else 1e12)
        result["features"][feature] = {"mean_observed": observed, "mean_train": ref["mean"],
                                         "z": z, "drift": z >= z_threshold}
    result["drift_detected"] = any(x["drift"] for x in result["features"].values())
    (ROOT/"logs/drift-report.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["drift_detected"] and result["monitoring_token_configured"]:
        print("[INFO] Alerte locale disponible ; aucun envoi vers un service externe configuré.")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--last-n", type=int, default=200)
    parser.add_argument("--z-threshold", type=float, default=2.5)
    args = parser.parse_args()
    if args.last_n <= 0 or args.z_threshold <= 0:
        parser.error("Les paramètres doivent être positifs.")
    main(args.last_n, args.z_threshold)
