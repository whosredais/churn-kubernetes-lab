"""Pipeline complet du Job : préparer, entraîner, évaluer puis promouvoir si accepté."""
import os
import sys
import prepare_data
import train_candidate
import evaluate
import register

def main():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Ce lab exige Python 3.12.x.")
    prepare_data.main()
    train_candidate.main(version=os.getenv("MODEL_NAME", "churn_model_v1"))
    evaluate.main()
    if not register.main(gate_f1=0.70):
        raise RuntimeError("Quality gate F1 refusé : modèle courant conservé.")

if __name__ == "__main__":
    main()
