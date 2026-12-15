#!/usr/bin/env python3
"""A0-R read-only audit and validation replay comparison. Python 3.10+; stdlib only.
Never trains, calls APIs, edits old files, or scores test answers.
"""
import argparse, hashlib, json, math, re, sys
from collections import Counter
from pathlib import Path

DATASETS=('hotpotqa','musique'); SPLITS=('train','val','test')
MODEL='train_models_full/8c321e9f828c1c8c'
VAL='validation_supervision_batch/b5ba970ccabb2046'
RAW='validation_raw/5ec7d2506cffa2f7/report.json'
ORIGINAL_ROOT=Path('/mnt/sda1/data/home/shizaiqi/MARL/marl/zuixin')
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def index(p):
    rows=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
    out={x['qid']:x for x in rows}
    if len(out)!=len(rows): raise ValueError(f'duplicate qid: {p}')
    return out

def audit(root):
    issues=[]; checked=0; result={}
    def check(ok,msg):
        if not ok: issues.append(msg)
    def hashed(p,expected):
        nonlocal checked
        checked+=1
        check(p.is_file() and sha(p)==expected,f'missing or hash mismatch: {p.relative_to(root)}')
    model=root/MODEL; batch=root/VAL; data=root/'data_processed_v2'; env=root/'environments_v2_1'
    cfg=read(model/'config.json'); frozen=read(model/'results.json'); dm=read(data/'manifest.json'); em=read(env/'manifest.json'); bc=read(batch/'config.json')
    check(cfg==frozen['config'],'model config differs'); check(cfg['seeds']==[42,43,44] and cfg['epochs']==150 and cfg['hidden']==16,'unexpected training config')
    check(cfg['local_class_order']==['S','M','B'] and cfg['transition_class_order']==['B','M','S'],'class order differs')
    check((len(cfg['local_features']),len(cfg['base_features']),len(cfg['extra_features']))==(13,12,12),'feature dimension differs')
    for n,h in cfg['code_sha256'].items(): hashed(root/n,h)
    for n,h in cfg['source_sha256'].items():
        try: rel=Path(n).relative_to(ORIGINAL_ROOT)
        except ValueError: issues.append('unrecognized source root: '+n); continue
        hashed(root/rel,h)
    for run in frozen['runs']:
        path=model/f"seed{run['seed']}"
        for n,h in run['artifacts_sha256'].items(): hashed(path/n,h)
    check(dm['total_questions']==460 and bool(dm.get('finalization')),'unexpected fixed data manifest')
    hashed(data/'manifest.json',em['config']['stage01_manifest_sha256']);check(em['n']==460,'unexpected environment n')
    expected={f'{d}/{s}/{n}' for d in DATASETS for s in SPLITS for n in ('public.jsonl','private_env_only.jsonl','audit_offline_only.jsonl')}|{'statistics.json'}
    check(set(em['files_sha256'])==expected,'environment files list differs')
    for n,h in em['files_sha256'].items(): hashed(env/n,h)
    seen={};questions={};original={};ids={};counts={}
    for d in DATASETS:
        for s in SPLITS:
            e=dm['datasets'][d]['splits'][s]; base=data/d/s
            check(set(e['files_sha256'])=={'questions.jsonl','corpus_env_only.jsonl','gold_offline_only.jsonl'},f'{d}/{s}: data file list differs')
            for n,h in e['files_sha256'].items(): hashed(base/n,h)
            q=index(base/'questions.jsonl'); pub=index(env/d/s/'public.jsonl'); expected_n=30 if s=='val' else 100
            check(len(q)==expected_n and set(q)==set(pub)==set(e['qids']),f'{d}/{s}: qid mismatch')
            ids[d,s]=set(q);counts[f'{d}/{s}']=len(q)
            for o in e.get('original_ids',[]):
                key=(d,str(o));check(key not in original or original[key]==s,f'cross split original id: {d}/{o}');original[key]=s
            for k,row in q.items():
                check(k not in seen,'duplicate global qid: '+k);seen[k]=(d,s)
                # Same normalization across data sets; no output of question text.
                qkey=' '.join(re.findall(r'\w+',row['question'].casefold()))
                check(questions.setdefault(qkey,s)==s,'cross split normalized question: '+k)
                p=pub[k];check(p['question']==row['question'] and p['budget']==2,f'public observation mismatch: {k}')
                check(set(p)=={'qid','question','budget','initial_evidence','candidates'},f'unexpected public keys: {k}')
                check([a['agent_id'] for a in p['candidates']]==['B','C','D'],f'candidate order: {k}')
                check(all(set(x)=={'doc_id','title'} for a in p['candidates'] for x in a['documents']),f'private fields in public candidate: {k}')
                docids=[x['doc_id'] for x in p['initial_evidence']]+[x['doc_id'] for a in p['candidates'] for x in a['documents']]
                check(len(docids)==len(set(docids)),f'overlapping document ownership: {k}')
    # Source files, not exported summaries. Test only ID/hash checks above.
    train=set().union(*(ids[d,'train'] for d in DATASETS)); val=set().union(*(ids[d,'val'] for d in DATASETS))
    held=[q for f in cfg['folds'] for q in f['held_qids']]; fitted=set(held)
    check(len(held)==len(fitted)==187 and fitted<=train,'OOF held qids mismatch')
    check(len(cfg['folds'])==5 and all(set(f['train_qids'])==fitted-set(f['held_qids']) for f in cfg['folds']),'OOF fold isolation mismatch')
    for run in frozen['runs']:
        w=read(model/f"seed{run['seed']}/weights.json")
        for k,x in w['local'].items(): check(set(x['train_qids'])<=train,f'local train leakage: {run["seed"]}/{k}')
        for k,x in w['transition'].items(): check(set(x['training_qids'])<=train,f'transition train leakage: {run["seed"]}/{k}')
    source_paths=[root/'pilot_step07_raw/ec063284ead084f9/report.json',root/'train_supervision_ready/48cb3e1124b37ee3/report.json']
    alltrain=[]
    for p in source_paths:
        for x in read(p)['records']:
            check(x['split']=='train' and x['qid'] in ids[x['dataset'],'train'],'train source split mismatch: '+x['qid']);alltrain.append(x['qid'])
    check(len(alltrain)==len(set(alltrain))==200 and set(alltrain)==train,'train raw cohort mismatch')
    raw=read(root/RAW);check(len(raw['records'])==60 and {x['qid'] for x in raw['records']}==val and all(x['split']=='val' and x['qid'] in ids[x['dataset'],'val'] for x in raw['records']),'validation raw cohort mismatch')
    for k,p in [('source_raw_sha256',root/RAW),('derived_raw_sha256',batch/'derived_raw/report.json'),('graph_sha256',root/'validation_graphs/e65fa0633f64f679/report.json'),('train_results_sha256',model/'results.json'),('wrapper_sha256',root/'17_collect_validation_supervision.py'),('batch_sha256',root/'15_collect_train_supervision_v2.py')]: hashed(p,bc[k])
    hashed(env/'manifest.json',raw['config']['environment_manifest_sha256'])
    result.update(counts=counts,hash_checks=checked,training_plan=frozen['plan'],fitted_qids=len(fitted),runtime_expected=cfg['python_libraries'],issues=issues,status='FAIL' if issues else 'PASS')
    return result

def compare(old,new):
    a,b=read(old),read(new); issues=[]; maxima={}; checked=Counter()
    def walk(x,y,path,group):
        if isinstance(x,bool) or isinstance(y,bool):
            if type(x)!=type(y) or x!=y: issues.append(path)
        elif isinstance(x,(float,int)) and isinstance(y,(float,int)):
            checked[group]+=1; diff=abs(x-y);maxima[group]=max(maxima.get(group,0),diff)
            if not math.isfinite(diff) or diff>1e-6: issues.append(path)
        elif isinstance(x,dict) and isinstance(y,dict):
            if set(x)!=set(y): issues.append(path+' keys')
            for k in x.keys() & y.keys(): walk(x[k],y[k],path+'/'+k,group)
        elif isinstance(x,list) and isinstance(y,list):
            if len(x)!=len(y): issues.append(path+' length')
            for i,(u,v) in enumerate(zip(x,y)): walk(u,v,f'{path}/{i}',group)
        elif x!=y: issues.append(path)
    walk(a['plan'],b['plan'],'plan','plan');walk({k:v for k,v in a['config'].items() if k!='runtime'},{k:v for k,v in b['config'].items() if k!='runtime'},'config','config')
    if [x['seed'] for x in a['runs']]!=[x['seed'] for x in b['runs']]: issues.append('seed order')
    for x,y in zip(a['runs'],b['runs']):
        if set(x)!=set(y): issues.append('run keys')
        for k in x.keys() & y.keys(): walk(x[k],y[k],f'seed{x["seed"]}/{k}',k)
    return dict(status='FAIL' if issues else 'PASS',difference_count=len(issues),first_differences=issues[:30],max_abs_diff=maxima,numeric_checks=dict(checked),tolerance=1e-6,old_runtime=a['config'].get('runtime'),new_runtime=b['config'].get('runtime'))

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    s=sub.add_parser('audit');s.add_argument('--root',type=Path,default=Path.cwd());s.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('compare');s.add_argument('--old',type=Path,required=True);s.add_argument('--new',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): p.error('output already exists; use a new filename')
    try: result=audit(a.root.resolve()) if a.mode=='audit' else compare(a.old,a.new)
    except Exception as e: result={'status':'FAIL','error_type':type(e).__name__,'error':str(e)}
    with a.output.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2));return 0 if result['status']=='PASS' else 1
if __name__=='__main__': sys.exit(main())
