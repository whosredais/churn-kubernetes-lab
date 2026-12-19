"""Vérifications réelles du lab, exclusivement dans son cluster et ses namespaces."""
from pathlib import Path
import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

p = argparse.ArgumentParser()
p.add_argument('--kubectl', default='kubectl')
p.add_argument('--kubeconfig', required=True)
p.add_argument('--context', default='codex-churn-mlops')
p.add_argument('--proofs', required=True)
a = p.parse_args()
ROOT = Path(__file__).resolve().parents[1]
PROOFS = Path(a.proofs).resolve(); PROOFS.mkdir(parents=True, exist_ok=True)
BASE = [a.kubectl, '--kubeconfig', str(Path(a.kubeconfig).resolve()), '--context', a.context]
NS = 'churn-mlops'
logfile = PROOFS/'commandes-et-resultats.log'
logfile.write_text('', encoding='utf-8')

def log(text):
    print(text, flush=True)
    with logfile.open('a', encoding='utf-8') as f: f.write(text+'\n')

def k(*args, ns=NS, check=True, record=True, timeout=660):
    if record: log('$ kubectl -n '+ns+' '+' '.join(args))
    r = subprocess.run(BASE+['-n', ns]+list(args), capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=timeout)
    if record: log(r.stdout.rstrip()+'\n'+r.stderr.rstrip())
    if check and r.returncode: raise RuntimeError(r.stdout+r.stderr)
    return r

def obj(*args, **kw): return json.loads(k(*args, '-o', 'json', record=False, **kw).stdout)
def save(name, content):
    (PROOFS/name).write_text(json.dumps(content, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
def apply(name): k('apply', '-f', str(ROOT/'k8s'/name))
def execute(code, record=True):
    return k('exec', 'deployment/churn-api', '-c', 'api', '--', 'python', '-c', code, record=record)
def pods(): return [x for x in obj('get', 'pods', '-l', 'app=churn-api')['items'] if not x['metadata'].get('deletionTimestamp')]
def ready():
    k('rollout', 'status', 'deployment/churn-api', '--timeout=360s')
    k('wait', '--for=condition=Ready', 'pods', '-l', 'app=churn-api', '--timeout=240s')
    assert len(pods()) == 2

class Forward:
    def __enter__(self):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); self.port=s.getsockname()[1]
        self.output=(PROOFS/'port-forward.log').open('a',encoding='utf-8')
        self.process=subprocess.Popen(BASE+['-n',NS,'port-forward','svc/churn-api-service',
                                            f'{self.port}:80','--address=127.0.0.1'],stdout=self.output,stderr=subprocess.STDOUT)
        end=time.monotonic()+50
        while time.monotonic()<end:
            try:
                if self.request('/ready')[0]==200:return self
            except OSError:pass
            time.sleep(1)
        self.__exit__();raise RuntimeError('Port-forward indisponible')
    def request(self, path, payload=None):
        body=json.dumps(payload).encode() if payload is not None else None
        req=urllib.request.Request(f'http://127.0.0.1:{self.port}'+path,body,headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=15) as r:return r.status,json.load(r)
        except urllib.error.HTTPError as exc:return exc.code,json.load(exc)
    def __exit__(self,*args):
        self.process.terminate()
        try:self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.output.close()

checks={}
existing_namespace=k('get','namespace',NS,'--ignore-not-found','-o','json',record=False).stdout.strip()
if existing_namespace:
    label=json.loads(existing_namespace)['metadata'].get('labels',{}).get('app.kubernetes.io/part-of')
    assert label=='churn-kubernetes-lab','Le namespace existe et n\'appartient pas à ce lab.'
for name in ['namespace.yaml','configmap.yaml','secret.example.yaml','pvc.yaml']:
    apply(name)
existing=k('get','job','churn-train','--ignore-not-found','-o','name',record=False).stdout.strip()
if not existing:apply('job-train.yaml')
k('wait','--for=condition=complete','job/churn-train','--timeout=600s')
training=k('logs','job/churn-train','-c','train').stdout
(PROOFS/'entrainement.log').write_text(training,encoding='utf-8')
checks['trainingJobComplete']=True
for name in ['deployment.yaml','service.yaml','networkpolicy.yaml']:apply(name)
ready()
checks['twoReplicasReady']=True
pvc=obj('get','pvc','churn-storage');assert pvc['status']['phase']=='Bound'
checks['pvcBound']=True
checks['modelName']=execute("import os; print(os.environ['MODEL_NAME'])").stdout.strip()
assert checks['modelName']=='churn_model_v1'
assert execute("import os; print(os.environ['LOG_LEVEL'])").stdout.strip()=='info'
assert execute("import os; print(bool(os.environ.get('MONITORING_TOKEN')))").stdout.strip()=='True'
checks['secretInjectedWithoutDisclosure']=True
versions=json.loads(execute("import sys,json,sklearn,pandas,numpy,joblib; print(json.dumps({'python':sys.version.split()[0],'scikit-learn':sklearn.__version__,'pandas':pandas.__version__,'numpy':numpy.__version__,'joblib':joblib.__version__}))").stdout)
assert versions['python'].startswith('3.12.')
assert {x:versions[x] for x in ['scikit-learn','pandas','numpy','joblib']}=={'scikit-learn':'1.7.2','pandas':'2.2.3','numpy':'2.1.3','joblib':'1.4.2'}
save('versions-conteneur.json',versions)
checks['requiredVersions']=True
with Forward() as f:
    health={path:f.request(path) for path in ['/health','/startup','/ready']}
    assert all(x[0]==200 for x in health.values());save('endpoints-sante.json',health)
    responses=[]
    for file in ['predict-safe.json','predict-risk.json']:
        code,result=f.request('/predict',json.loads((ROOT/'examples'/file).read_text()))
        assert code==200 and result['prediction'] in [0,1]
        responses.append(result)
    save('predictions.json',responses)
    checks['predictionsOverService']=True
    code,_=f.request('/predict',{'tenure_months':-1});assert code==422
    checks['invalidPayloadRejected']=True
    # Le pointeur partagé est temporairement absent, puis rétabli même en cas d'échec.
    execute("from pathlib import Path; p=Path('/app/registry/current_model.txt'); p.rename(p.with_suffix('.probe-backup'))")
    try:
        errors={path:f.request(path) for path in ['/health','/startup','/ready']}
        assert all(x[0]==503 for x in errors.values())
        end=time.monotonic()+35
        not_ready=False
        while time.monotonic()<end:
            slices=obj('get','endpointslices','-l','kubernetes.io/service-name=churn-api-service')
            endpoints=[ep for sl in slices['items'] for ep in sl.get('endpoints',[])]
            if endpoints and all(ep['conditions'].get('ready') is False for ep in endpoints):
                not_ready=True;save('endpoints-non-ready.json',slices);break
            time.sleep(2)
        assert not_ready,'La readinessProbe n\'a pas retiré les endpoints à temps'
        save('probes-modele-absent.json',errors)
        checks['probesReturn503AndReadinessRemovesEndpoints']=True
    finally:
        execute("from pathlib import Path; p=Path('/app/registry/current_model.probe-backup'); p.rename(p.with_suffix('.txt'))")
ready()

# Une copie de l'état persistant, puis recréation de tous les réplicas.
state_code="""import json,hashlib; from pathlib import Path
r=Path('/app/registry'); name=(r/'current_model.txt').read_text().strip()
print(json.dumps({'model':name,'sha256':hashlib.sha256(Path('/app/models',name).read_bytes()).hexdigest(),'logs':len(Path('/app/logs/predictions.log').read_text().splitlines())}))"""
before=json.loads(execute(state_code).stdout)
uids_before={x['metadata']['uid'] for x in pods()}
k('delete','pods','-l','app=churn-api','--wait=true')
ready()
uids_after={x['metadata']['uid'] for x in pods()}
after=json.loads(execute(state_code).stdout)
assert not uids_before.intersection(uids_after)
assert before==after and after['logs']>=2
save('persistance-apres-recreation.json',{'before':before,'after':after,'oldUids':sorted(uids_before),'newUids':sorted(uids_after)})
checks['modelAndLogsSurvivePodRecreation']=True

# Le cluster utilise Calico : tester le trafic depuis deux namespaces distincts.
for ns in [NS,'churn-mlops-denied']:
    if ns!=NS:
        previous=k('get','namespace',ns,'--ignore-not-found','-o','json',record=False).stdout.strip()
        if previous:
            assert json.loads(previous)['metadata'].get('labels',{}).get('app.kubernetes.io/part-of')=='churn-kubernetes-lab','Namespace de test déjà utilisé par un autre projet.'
        create=k('create','namespace',ns,check=False)
        if create.returncode and 'AlreadyExists' not in create.stderr:raise RuntimeError(create.stderr)
        k('label','namespace',ns,'app.kubernetes.io/part-of=churn-kubernetes-lab','--overwrite')
    # Image déjà chargée dans Minikube : pas de téléchargement additionnel.
    k('delete','pod','network-client','--ignore-not-found','--wait=true',ns=ns)
    k('run','network-client','--image=churn-api:v1','--image-pull-policy=Never','--restart=Never',
      '--command','--','python','-c','import time; time.sleep(3600)',ns=ns)
    k('wait','--for=condition=Ready','pod/network-client','--timeout=120s',ns=ns)
try:
    url='http://churn-api-service.churn-mlops.svc.cluster.local/health'
    code=f"import urllib.request; print(urllib.request.urlopen('{url}',timeout=5).status)"
    allowed=k('exec','network-client','--','python','-c',code,ns=NS)
    denied=k('exec','network-client','--','python','-c',code,ns='churn-mlops-denied',check=False)
    assert allowed.stdout.strip()=='200' and denied.returncode!=0
    assert 'timed out' in denied.stderr.lower(),denied.stderr
    save('networkpolicy.json',{'sameNamespaceHttp':200,'otherNamespaceBlocked':True,'blockedError':'timeout'})
    checks['networkPolicyEnforced']=True
finally:
    k('delete','pod','network-client','--ignore-not-found','--wait=true',ns=NS)
    ns=obj('get','namespace','churn-mlops-denied')
    assert ns['metadata']['labels']['app.kubernetes.io/part-of']=='churn-kubernetes-lab'
    k('delete','namespace','churn-mlops-denied','--wait=true')

# Échantillon centré sur les moyennes, puis drift artificiel évident.
stats=json.loads(execute("from pathlib import Path; print(Path('/app/registry/train_stats.json').read_text())",record=False).stdout)
reference={key:(int(round(v['mean'])) if key!='avg_session_minutes' else v['mean']) for key,v in stats.items()}
reference.update(plan_type='premium',region='EU')
with Forward() as f:
    for i in range(20):
        status,_=f.request('/predict',{**reference,'request_id':f'reference-{i}'})
        assert status==200
    normal=k('exec','deployment/churn-api','-c','api','--','python','src/monitor_drift.py','--last-n','20').stdout
    normal_report=json.loads(execute("from pathlib import Path; print(Path('/app/logs/drift-report.json').read_text())",record=False).stdout)
    assert not normal_report['drift_detected']
    save('drift-echantillon-reference.json',normal_report)
    for i in range(20):
        status,_=f.request('/predict',{**reference,'num_complaints':40,'request_id':f'drift-simule-{i}'})
        assert status==200
    drift=k('exec','deployment/churn-api','-c','api','--','python','src/monitor_drift.py','--last-n','20').stdout
    drift_report=json.loads(execute("from pathlib import Path; print(Path('/app/logs/drift-report.json').read_text())",record=False).stdout)
    assert drift_report['drift_detected'] and drift_report['monitoring_token_configured']
    save('drift-simule-detecte.json',drift_report)
checks['driftReferenceAndSimulatedAlert']=True
for name in ['deployments','pods','services','persistentvolumeclaims','endpointslices','networkpolicies']:
    save('final-'+name+'.json',obj('get',name))
save('final-events.json',obj('get','events'))
k('get','deployments,pods,services,pvc,networkpolicy','-o','wide')
k('logs','-l','app=churn-api','-c','api','--tail=15')
save('resultats.json',checks)
log('VÉRIFICATIONS RÉUSSIES : '+json.dumps(checks,ensure_ascii=False))
