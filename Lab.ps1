param(
    [ValidateSet('Prepare','Build','Deploy','Open','Status','Drift','Stop','Clean')]
    [string]$Action = 'Open',
    [string]$StateDir = (Join-Path $PSScriptRoot '.local'),
    [string]$MinikubePath = '',
    [string]$KubectlPath = '',
    [int]$Port = 30080
)
$ErrorActionPreference = 'Stop'
if (-not $MinikubePath) { $MinikubePath = (Get-Command minikube -ErrorAction Stop).Source }
if (-not $KubectlPath) { $KubectlPath = (Get-Command kubectl -ErrorAction Stop).Source }
$StateDir = [IO.Path]::GetFullPath($StateDir)
New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$env:MINIKUBE_HOME = Join-Path $StateDir 'minikube-home'
$env:KUBECONFIG = Join-Path $StateDir 'kubeconfig'
$profileName = 'codex-churn-mlops'
$namespaceName = 'churn-mlops'
function K {
    & $KubectlPath --kubeconfig $env:KUBECONFIG --context $profileName -n $namespaceName @args
    if ($LASTEXITCODE -ne 0) { throw "kubectl a echoue : $args" }
}
function M {
    & $MinikubePath -p $profileName @args
    if ($LASTEXITCODE -ne 0) { throw "minikube a echoue : $args" }
}
if ($Action -in @('Prepare','Deploy','Open')) {
    $running = $false
    $state = & $MinikubePath -p $profileName status -o json 2>$null
    if ($LASTEXITCODE -eq 0) {
        $state = $state | ConvertFrom-Json
        $running = $state.Host -eq 'Running' -and $state.APIServer -eq 'Running'
    }
    if (-not $running) {
        M start --driver=docker --cpus=2 --memory=4096 --disk-size=10g --keep-context --embed-certs --cni=calico --kubernetes-version=v1.37.0 --base-image=docker.io/kicbase/stable:v0.0.51
    }
    if ($Action -eq 'Prepare') { return }
}
if ($Action -in @('Build','Deploy')) {
    Push-Location $PSScriptRoot
    try {
        & docker build -t churn-api:v1 .
        if ($LASTEXITCODE -ne 0) { throw 'Build Docker en echec.' }
        $archivePath = Join-Path $StateDir 'churn-api_v1.tar'
        & docker save churn-api:v1 -o $archivePath
        if ($LASTEXITCODE -ne 0) { throw 'Export Docker en echec.' }
    } finally { Pop-Location }
    if ($Action -eq 'Build') { return }
    M image load $archivePath
    foreach ($file in @('namespace.yaml','configmap.yaml','secret.example.yaml','pvc.yaml')) {
        K apply -f (Join-Path $PSScriptRoot "k8s/$file")
    }
    $job = K get job churn-train --ignore-not-found -o name
    if (-not $job) { K apply -f (Join-Path $PSScriptRoot 'k8s/job-train.yaml') }
    # L'entrainement doit initialiser le PVC avant le demarrage des probes.
    K wait --for=condition=complete job/churn-train --timeout=600s
    foreach ($file in @('deployment.yaml','service.yaml','networkpolicy.yaml')) {
        K apply -f (Join-Path $PSScriptRoot "k8s/$file")
    }
    # Necessaire si l'image v1 a ete reconstruite localement avec les memes tags.
    K rollout restart deployment/churn-api
    K rollout status deployment/churn-api --timeout=360s
    K get 'deployments,pods,services,pvc,networkpolicy'
}
if ($Action -eq 'Open') {
    K rollout status deployment/churn-api --timeout=360s
    Write-Host "Swagger : http://127.0.0.1:$Port/docs (Ctrl+C pour arreter le transfert)."
    K port-forward service/churn-api-service "${Port}:80" --address=127.0.0.1
} elseif ($Action -eq 'Status') {
    M status
    K get 'deployments,pods,services,pvc,networkpolicy'
} elseif ($Action -eq 'Drift') {
    K exec deployment/churn-api -c api -- python src/monitor_drift.py
} elseif ($Action -eq 'Stop') {
    M stop
} elseif ($Action -eq 'Clean') {
    $namespace = K get namespace $namespaceName -o json | ConvertFrom-Json
    if ($namespace.metadata.labels.'app.kubernetes.io/part-of' -ne 'churn-kubernetes-lab') {
        throw 'Le namespace ne porte pas le label du lab : suppression refusee.'
    }
    K delete namespace $namespaceName --wait=true
}
