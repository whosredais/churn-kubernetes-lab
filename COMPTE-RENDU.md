# Compte rendu — API churn sur Kubernetes

Lab exécuté le 19 décembre 2026. Projet original `mlops-lab-01` repris dans une copie dédiée ; données synthétiques identiques et original conservé.

## Résultats vérifiés

| Contrôle | Résultat |
|---|---|
| Python local | 3.12.14 |
| Python dans les conteneurs | 3.12.16 |
| Versions ML | scikit-learn 1.7.2, pandas 2.2.3, NumPy 2.1.3, joblib 1.4.2 |
| Tests locaux et GitHub Actions | 5 tests réussis dans chaque environnement |
| Gate d'entraînement | F1 test 0.7081 ≥ 0,70 ; baseline 0.6957 |
| Seuil de décision | 0.31, choisi sur validation et utilisé par l'API |
| Image | `churn-api:v1`, exportée en TAR et chargée explicitement dans Minikube |
| Cluster | `codex-churn-mlops`, Kubernetes 1.37.0, CNI Calico |
| Namespace | `churn-mlops` |
| Entraînement Kubernetes | Job `churn-train` terminé, gate accepté |
| Deployment | 2 réplicas Ready, image exécutée par l'utilisateur 10001 |
| Configuration | ConfigMap et variable du Secret injectés ; valeur du token jamais journalisée |
| Service | NodePort 30080, port 80 vers les Pods sur 8000 |
| Santé | `/health`, `/startup`, `/ready` : HTTP 200 en état normal |
| Modèle absent | HTTP 503 ; readiness retire les deux endpoints du Service ; retour à la normale après restauration |
| PVC | `churn-storage`, Bound, 5 Gi, ReadWriteOnce sur le nœud unique |
| Persistance | Modèle et deux premières lignes de logs identiques après recréation des deux Pods |
| NetworkPolicy | HTTP 200 dans le namespace ; appel depuis un autre namespace bloqué |
| Drift | Échantillon centré : aucune alerte ; 20 requêtes synthétiques avec 40 plaintes : alerte détectée |
| Autres projets Docker | 45 conteneurs présents et dans le même état qu'avant le lab |

Modèle Kubernetes actif : `churn_model_8360928fdf494b99a463250582b56d2a.joblib`.

## Prédictions via le Service Kubernetes

| Requête | Prédiction | Probabilité de churn |
|---|---:|---:|
| `req-safe` | 0 | 0.158025 |
| `req-risk` | 1 | 0.994065 |

## Accès et fichiers

Double-cliquer `Ouvrir-lab.cmd`, garder le terminal ouvert puis visiter <http://127.0.0.1:30080/docs>. La collection Postman se trouve dans `examples/`.

Le profil est arrêté à la fin des vérifications pour libérer la RAM. Le PVC, le modèle et les logs restent conservés. `Ouvrir-lab.cmd` le redémarre et `Arreter-lab.cmd` l'arrête.

Le venv Python 3.12 et le TAR Docker sont conservés localement dans `work/lab-churn-kubernetes/`, en dehors du ZIP. Le ZIP contient le code, les données synthétiques, les manifestes, les lanceurs et les preuves ; il exclut les clés Minikube, les kubeconfigs, le venv et les anciens modèles.

Les dernières requêtes de test provoquent volontairement un drift : l'alerte finale est attendue. Le script ne contacte aucun service de monitoring externe.

## Adaptations du support

- Version Kubernetes adaptée au Minikube installé, et Calico activé pour appliquer la NetworkPolicy.
- PVC et Job initialisés avant le Deployment, afin que les probes ne démarrent pas sur un registre vide.
- Code HTTP 503 pour les échecs des probes ; la readiness vérifie le modèle chargeable.
- Pipeline d'entraînement complet dans `src/train.py`, incluant évaluation et gate avant promotion.
- Deux Pods partagent le volume RWO sur le même nœud ; un cluster multi-nœuds demanderait un stockage approprié.
- Seule la valeur fictive du lab figure dans `secret.example.yaml`. Base64 ne constitue pas un chiffrement.

Les preuves détaillées sont disponibles dans `proofs/`, notamment `resultats.json`, `persistance-apres-recreation.json`, `networkpolicy.json` et les deux rapports de drift.
