# API churn sur Kubernetes

Suite du projet `mlops-lab-01` : Python 3.12, FastAPI, modèle scikit-learn, deux réplicas Kubernetes, configuration et secret, probes, PVC, entraînement et monitoring du drift.

```mermaid
flowchart LR
    Client[Postman ou Swagger] --> Port[Port-forward 30080]
    Port --> Service[Service churn-api-service]
    Service --> API[Deployment churn-api : 2 Pods]
    Config[ConfigMap et Secret] --> API
    Job[Job churn-train et gate F1] --> PVC[PVC : modèles, registry et logs]
    API <--> PVC
    PVC --> Drift[monitor_drift.py]
```

Les données `data/raw.csv` sont les données **synthétiques** du premier lab. Aucun modèle sérialisé ancien n'est réutilisé : l'entraînement et l'inférence emploient les mêmes dépendances imposées.

## Démarrage rapide sous PowerShell

Prérequis : Docker Desktop démarré, Minikube et kubectl dans PATH, environ 4 Go disponibles pour le cluster. Le cluster dédié `codex-churn-mlops` et son kubeconfig restent isolés dans `.local/`.

```powershell
./Lab.ps1 Prepare
./Lab.ps1 Deploy
./Lab.ps1 Open
```

Puis ouvrir <http://127.0.0.1:30080/docs>. L'action `Open` garde le transfert de port actif ; Ctrl+C le termine.

Pour Postman, importer `examples/Churn-Lab.postman_collection.json` : les requêtes de santé et les deux exemples de prédiction sont prêts.

```powershell
Invoke-RestMethod http://127.0.0.1:30080/health
$body = Get-Content examples/predict-safe.json -Raw
Invoke-RestMethod -Method Post http://127.0.0.1:30080/predict -ContentType application/json -Body $body
./Lab.ps1 Drift
./Lab.ps1 Status
./Lab.ps1 Stop
```

`Stop` conserve le modèle et les logs dans le PVC. Pour redémarrer : `Prepare`, puis `Open`. `Clean` supprime explicitement le namespace du lab **et son PVC** ; à utiliser uniquement pour repartir de zéro.

Les options `-MinikubePath`, `-KubectlPath` et `-StateDir` permettent d'utiliser d'autres emplacements. Le lanceur local livré avec le ZIP fournit ces chemins pour cette machine.

Sur cette machine, double-cliquer `Ouvrir-lab.cmd` reprend le cluster déjà préparé et ouvre le transfert de port. `Arreter-lab.cmd` arrête ce profil en conservant le PVC. Sur un autre PC, les lanceurs utilisent les outils du PATH ; il faut d'abord exécuter `Prepare` et `Deploy`.

## Étapes du lab

### 1–2. Environnement Python et Kubernetes

```powershell
py -3.12 -m venv venv_mlops
./venv_mlops/Scripts/Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python src/train.py
python -m pytest -q
```

Python doit afficher `3.12.x`. Si `py -3.12` ne connaît pas cette installation, utiliser le chemin complet d'un `python.exe` 3.12 pour créer le venv. Ne pas réutiliser un venv d'une autre version.

Pour les commandes manuelles suivantes, configurer le kubeconfig dédié dans **chaque nouveau terminal** :

```powershell
$env:MINIKUBE_HOME = Join-Path $PWD '.local/minikube-home'
$env:KUBECONFIG = Join-Path $PWD '.local/kubeconfig'
minikube start -p codex-churn-mlops --driver=docker --cpus=2 --memory=4096 --cni=calico --keep-context --embed-certs --kubernetes-version=v1.37.0 --base-image=docker.io/kicbase/stable:v0.0.51
kubectl config use-context codex-churn-mlops
kubectl apply -f k8s/namespace.yaml
kubectl config set-context --current --namespace=churn-mlops
kubectl get nodes
```

Le support indique Kubernetes 1.28.3 ; ce projet utilise 1.37.0, pris en charge par le Minikube présent sur cette machine. Calico applique effectivement les NetworkPolicies ; le réseau bridge par défaut peut accepter les manifestes sans filtrer le trafic. Voir [la documentation Minikube](https://minikube.sigs.k8s.io/docs/handbook/network_policy/).

### 3–5. Image versionnée et chargement explicite

Les fichiers `k8s/` sont fournis. L'image ne contient ni anciens modèles ni logs ; le Job initialise le PVC.

```powershell
docker build -t churn-api:v1 .
docker images | Select-String churn-api
docker save churn-api:v1 -o .local/churn-api_v1.tar
minikube -p codex-churn-mlops image load .local/churn-api_v1.tar
minikube -p codex-churn-mlops image ls | Select-String churn-api
```

`imagePullPolicy: Never` impose l'utilisation de cette image locale. Aucun registry distant n'est nécessaire pour ce lab. Pour une évolution ultérieure, créer un nouveau tag `v2` plutôt que d'écraser `v1`.

### 8–9 et 12. Configuration, secret et initialisation du stockage

Il faut initialiser le stockage **avant** de démarrer les réplicas avec leurs probes. Cet ordre évite une boucle de démarrage sur un PVC vide.

```powershell
kubectl apply -f k8s/configmap.yaml
Copy-Item k8s/secret.example.yaml k8s/secret.yaml
kubectl apply -f k8s/secret.yaml
kubectl describe secret churn-secret
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/job-train.yaml
kubectl wait --for=condition=complete job/churn-train --timeout=600s
kubectl logs job/churn-train -c train
kubectl get pvc
```

Le fichier d'exemple contient seulement `abc123`, la valeur fictive du lab, via `stringData`. Son équivalent base64 est `YWJjMTIz`. Base64 est un encodage et ne protège pas un secret ; `k8s/secret.yaml` est ignoré par Git. Aucun vrai jeton n'est nécessaire ni envoyé à un service externe.

Le Job exécute `src/train.py` : nettoyage → découpage train/validation/test → entraînement → seuil choisi sur validation → évaluation sur test → gate F1 ≥ 0,70 et supérieur à la baseline → promotion dans le registry. `current_model.txt` désigne le fichier versionné accepté ; `MODEL_NAME=churn_model_v1` sert de nom logique dans les métadonnées.

`ReadWriteOnce` autorise plusieurs Pods sur **le même nœud**. Ce montage partagé convient au Minikube mono-nœud ; un cluster multi-nœuds demanderait un stockage adapté, par exemple RWX. Modèles, registry et logs sont montés dans trois sous-dossiers du même PVC de 5 Gi. Un initContainer prépare uniquement ces dossiers pour l'utilisateur non-root 10001.

### 6–7 et 10–11. Deployment, Service et probes

```powershell
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl rollout status deployment/churn-api --timeout=360s
kubectl get pods -l app=churn-api -o wide
kubectl describe svc churn-api-service
kubectl exec deployment/churn-api -c api -- printenv MODEL_NAME
kubectl exec deployment/churn-api -c api -- printenv LOG_LEVEL
kubectl exec deployment/churn-api -c api -- python -c "import os; print('MONITORING_TOKEN configure:', bool(os.getenv('MONITORING_TOKEN')))"
kubectl port-forward svc/churn-api-service 30080:80 --address=127.0.0.1
```

Dans un autre terminal, tester `/startup`, `/health`, `/ready`, `/predict`. Les endpoints renvoient **503** quand leur condition n'est pas remplie. Un JSON `status=error` avec HTTP 200 serait considéré comme un succès par Kubernetes. `/ready` vérifie le chargement du modèle et les métadonnées, au-delà de la simple présence du pointeur.

La startupProbe laisse jusqu'à 150 secondes au démarrage. La readinessProbe retire un Pod non prêt des endpoints du Service ; la livenessProbe peut redémarrer un conteneur défaillant. Le transfert de port est nécessaire avec le driver Docker sous Windows et ne teste pas l'accès NodePort depuis Internet.

### 13. NetworkPolicy

```powershell
kubectl apply -f k8s/networkpolicy.yaml
kubectl get networkpolicy
```

La politique autorise le port 8000 depuis les Pods du **même namespace**, et bloque les autres namespaces. Elle n'est pas une authentification applicative et ne bloque pas le trafic du nœud ni le port-forward de diagnostic. Le rapport de vérification inclut un appel autorisé et un appel inter-namespace bloqué avec Calico.

### 14. Prédictions, persistance et drift

```powershell
kubectl logs -l app=churn-api -c api --tail=30
kubectl exec deployment/churn-api -c api -- ls /app/registry /app/models /app/logs
kubectl exec deployment/churn-api -c api -- python src/monitor_drift.py
kubectl get events --sort-by=.lastTimestamp
```

Le drift compare les moyennes des trois variables numériques à leurs moyennes et écarts-types d'entraînement. Il s'agit d'un indicateur pédagogique sur un petit échantillon, pas d'un test statistique complet ni d'une mesure de performance du modèle en production. Le rapport est conservé dans `/app/logs/drift-report.json`.

Pour observer une alerte, envoyer plusieurs requêtes avec `num_complaints=40` puis relancer le script avec `--last-n 20`. Les données des requêtes restent synthétiques. Les logs partagés utilisent un verrou POSIX entre les réplicas.

## Rejouer les vérifications

`scripts/verify_cluster.py` déploie et vérifie le lab, les probes, le service, les variables, les prédictions, la persistance après recréation des Pods et le filtrage réseau. Il ne touche qu'aux namespaces dédiés portant le nom du lab. La commande et les résultats du dernier essai sont dans `proofs/`.

Le workflow GitHub Actions `Churn API checks` vérifie aussi l'entraînement, les endpoints et le refus de promotion d'un candidat sous le gate, sur chaque push et pull request vers `main`. Les rapports de tests et métriques sont disponibles comme artefact `churn-checks`.

```powershell
python scripts/verify_cluster.py --kubeconfig .local/kubeconfig --kubectl kubectl --proofs proofs-rejeu
```

L'entraînement local (`models/`, `registry/`, `reports/`) reste séparé de celui du PVC. Les fichiers générés ne sont pas publiés sur GitHub ; les sources, les données synthétiques et les preuves sans secret le sont.
