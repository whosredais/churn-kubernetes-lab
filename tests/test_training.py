"""Le gate bloque une promotion et l'inférence reste cohérente avec le seuil validé."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_training_and_rejected_gate_preserve_promoted_model(tmp_path):
    # Copier seulement les données synthétiques et les scripts pour isoler ce test.
    import shutil
    shutil.copytree(ROOT/'src', tmp_path/'src', ignore=shutil.ignore_patterns('__pycache__'))
    (tmp_path/'data').mkdir()
    shutil.copyfile(ROOT/'data/raw.csv', tmp_path/'data/raw.csv')
    trained = subprocess.run([sys.executable, str(tmp_path/'src/train.py')], capture_output=True, text=True)
    assert trained.returncode == 0, trained.stdout+trained.stderr
    current = (tmp_path/'registry/current_model.txt').read_text()
    metadata = json.loads((tmp_path/'registry/current_model.json').read_text())
    assert metadata['passed_gate'] and metadata['metrics']['f1'] >= 0.70
    assert metadata['sklearn_version'] == '1.7.2'
    assert metadata['threshold_selected_on'] == 'validation'
    rejected = subprocess.run([sys.executable, str(tmp_path/'src/register.py'), '--gate-f1', '1.0'], capture_output=True, text=True)
    assert rejected.returncode == 1, rejected.stdout+rejected.stderr
    assert (tmp_path/'registry/current_model.txt').read_text() == current
    assert json.loads((tmp_path/'registry/current_model.json').read_text()) == metadata
