#!/usr/bin/env python3
"""A3/A4 historical validation Gold post-selection evaluation (1205).
No API, no training, no test, no change of policy or environment.
Reads frozen A3 scores and the original verified raw responses. Gold only in scoring.
HotpotQA sentence recall: complete whitespace-normalized gold sentence in visible
unit of same document; MuSiQue paragraph-ID recall: verified visible quote from
annotated support paragraph. Also report document presence separately for both.
These retrieval metrics are not entailment or independent chain sufficiency.
"""
import argparse, hashlib, itertools, json, math, random, re, statistics, string
from pathlib import Path
from collections import Counter
DS=('hotpotqa','musique'); SEEDS=(42,43,44); AGENTS=('B','C','D'); TOL=1e-8
A3='advanced_v1/A3-C/offline_rank_1205_v1/1a0de0097b364f36/report.json'
BATCH='validation_supervision_batch/b5ba970ccabb2046'
RAW='validation_raw/5ec7d2506cffa2f7/report.json'
INPUT='advanced_v1/A0-D/inputs_v1'
VERSION='advanced-a3c-gold-historical-1205-v1'
PAIRS=(('V3-Joint','V3-Ind'),('V3-Joint','V2-A2T-F'),('V2-A2T-F','V1-Matrix17-F'),('V2-A2T-F','V1-MatrixAug-F'),('V3-Joint','V1-MatrixAug-F'))

def need(x,msg):
    if not x: raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def index(rr,key):
    out={}
    for r in rr:
        k=key(r);need(k not in out,'duplicate '+str(k));out[k]=r
    return out
def checked(p,h):need(sha(p)==h,'SHA mismatch: '+str(p));return p
def mean(x):return statistics.mean(x) if x else None
def pick(s):
    need(s and set(s)<=set(AGENTS) and all(math.isfinite(v) for v in s.values()),'invalid scores');m=max(s.values());return next(a for a in AGENTS if a in s and m-s[a]<=TOL)
def norm(x):return ' '.join(re.sub(r'\b(a|an|the)\b',' ',x.lower().translate(str.maketrans('','',string.punctuation))).split())
def match(pred,gold):
    if pred is None:return 0.,0.
    a,b=norm(pred),norm(gold);em=float(a==b)
    if a!=b and (a in ('yes','no','noanswer') or b in ('yes','no','noanswer')):return em,0.
    x,y=a.split(),b.split();n=sum((Counter(x)&Counter(y)).values());return em,2*n/(len(x)+len(y)) if n else float(not x and not y)
def ws(x):return ' '.join(x.split())

def gold_units(g,a,c):
    mapping=a['original_to_environment_doc_id'];docs=index(c['documents'],lambda d:d['doc_id']);need(set(mapping)==set(docs) and len(set(mapping.values()))==len(mapping),'doc mapping')
    support=set(g['supporting_doc_ids']);ids={mapping[d] for d in support};need(ids and ids==set(a['support_doc_ids']),'support mismatch')
    gold={}
    if g['dataset']=='hotpotqa':
        for f in g['supporting_facts']:
            d=f['doc_id'];i=f['sent_id'];need(d in support and 0<=i<len(docs[d]['sentences']),'gold sentence index');t=ws(docs[d]['sentences'][i]);need(t,'empty gold sentence');gold[(mapping[d],i)]=t
        need({d for d,i in gold}==ids,'sentence/doc support mismatch')
    else:
        need(g['dataset']=='musique','dataset');gold={(d,None):None for d in ids}
    return gold,ids,{mapping[k]:v for k,v in docs.items()}

def covered(us,gu,ids,docs):
    by={}
    for u in us:
        d=u['doc_id'];need(d in docs and u['title']==docs[d]['title'] and u['text'].strip() and ws(u['text']) in ws(docs[d]['text']),'unverified visible text');need(u['unit_id']=='u'+digest({k:u[k] for k in ('doc_id','title','text')})[:24],'unit identity');by.setdefault(d,[]).append(ws(u['text']))
    found={k for k,t in gu.items() if k[0] in by and (t is None or any(t in s for s in by[k[0]]))}
    return found,ids&set(by)

def trajectory(raw,a,b):
    br=next(x for x in raw['branches'] if x['agent_id']==a);p=None if b is None else next(x for x in br['paths'] if x['agent_id']==b)
    need(br['feedback']['status'] in ('ok','no_evidence') and br['query']['status']=='ok','invalid first feedback')
    if p is not None:need(p['feedback']['status'] in ('ok','no_evidence') and p['query']['status']=='ok' and p['feedback']['observation_before']==br['feedback']['observation_after'],'invalid second feedback/history')
    return br,p

def score(raw,a,b,g,au,c):
    gu,ids,docs=gold_units(g,au,c);br,p=trajectory(raw,a,b);s0,d0=covered(raw['initial_units'],gu,ids,docs);s1,d1=covered(br['evidence_after'],gu,ids,docs);need(s0<=s1 and d0<=d1,'nonmonotone evidence')
    out=dict(qid=raw['qid'],dataset=raw['dataset'],first=a,second=b,R0=len(s0)/len(gu),R1=len(s1)/len(gu),doc_R0=len(d0)/len(ids),doc_R1=len(d1)/len(ids),new_gold_R1=len(s1-s0),full_support_R1=float(s1==set(gu)))
    calls=[br['query'],br['feedback']]
    if p is not None:
        s2,d2=covered(p['evidence_after'],gu,ids,docs);need(s1<=s2 and d1<=d2,'nonmonotone evidence');ans=p.get('answer');status=(ans or {}).get('status','missing');pred=ans['result']['answer'] if status=='ok' else None
        if status=='ok':
            need(pred is None or isinstance(pred,str),'answer type');expected=[{k:u[k] for k in ('unit_id','title','text')} for u in p['evidence_after']];need(ans['input']['visible_evidence']==expected and ans['input']['question']==raw['initial_observation']['question'],'answer evidence mismatch')
        refs=[g['answer']]+g.get('answer_aliases',[]);need(all(isinstance(x,str) for x in refs),'answer reference');em,f1=zip(*(match(pred,x) for x in refs));out.update(R2=len(s2)/len(gu),doc_R2=len(d2)/len(ids),new_gold_R2=len(s2-s0),full_support_R2=float(s2==set(gu)),EM=max(em),F1=max(f1),answer_status=status,nonabstain=float(pred is not None),invalid_answer=float(status!='ok'));calls.extend([p['query'],p['feedback'],ans])
    tokens=[((x or {}).get('usage') or {}).get('total_tokens') for x in calls];out['partial_logical_tokens']=sum(tokens) if all(type(t)==int and t>=0 for t in tokens) else None;out['missing_usage']=float(out['partial_logical_tokens'] is None)
    return out

def selected(gs,policies,two):
    # No gold or silver truth is consulted. Cohort uses complete predictions only.
    if 't0' not in gs or 'choices' not in gs['t0']:return None
    if two and (set(gs)!={'t0',*('R1_'+a for a in AGENTS)} or not all('choices' in g for g in gs.values())):return None
    out={}
    for m in policies:
        a=gs['t0']['choices'][m];need(a==pick(gs['t0']['scores'][m]),'first score/choice mismatch');b=None
        if two:
            g=gs['R1_'+a];b=g['choices'][m];need(b!=a and b==pick(g['scores'][m]),'second score/choice mismatch')
        out[m]=(a,b)
    return out

def summarize(rr):
    keys=('R0','R1','R2','doc_R0','doc_R1','doc_R2','new_gold_R1','new_gold_R2','full_support_R1','full_support_R2','EM','F1','nonabstain','invalid_answer','partial_logical_tokens','missing_usage')
    return {k:mean([r[k] for r in rr if r.get(k) is not None]) for k in keys if any(k in r for r in rr)}
def stat(rs):
    keys=set().union(*(r.keys() for r in rs));out={}
    for k in sorted(keys):
        v=[r[k] for r in rs if r.get(k) is not None];out[k]=dict(mean=mean(v),sample_std=statistics.stdev(v) if len(v)>1 else None,valid_seeds=len(v))
    return out
def quantile(v,p):
    a=sorted(v);i=(len(a)-1)*p;j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
def bootstrap(rr,a,b,k):
    z=[]
    for s in SEEDS:
        x=index(rr[s][a],lambda r:r['qid']);y=index(rr[s][b],lambda r:r['qid']);need(set(x)==set(y),'pair cohort');z.append({q:x[q][k]-y[q][k] for q in x})
    ids=sorted(z[0]);need(all(set(x)==set(ids) for x in z),'seed cohort');n=len(ids)
    if not n:return dict(n_qids=0,delta=None,ci95=None,replicates=2000)
    d=[mean([x[q] for x in z]) for q in ids];rng=random.Random(42);v=[mean(rng.choices(d,k=n)) for _ in range(2000)];return dict(n_qids=n,delta=mean(d),ci95=[quantile(v,.025),quantile(v,.975)],replicates=2000)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:
        assert match('The New York','New York')==(1.,1.) and match(None,'x')==(0.,0.) and match('no','yes')==(0.,0.)
        g=dict(dataset='hotpotqa',supporting_doc_ids=['d1'],supporting_facts=[dict(doc_id='d1',sent_id=0)]);a=dict(original_to_environment_doc_id={'d1':'e1'},support_doc_ids=['e1']);c=dict(documents=[dict(doc_id='d1',title='T',text='A full sentence. Other words.',sentences=['A full sentence.','Other words.'])]);gu,ids,docs=gold_units(g,a,c)
        def unit(t):
            u=dict(doc_id='e1',title='T',text=t);return dict(**u,unit_id='u'+digest(u)[:24])
        assert covered([unit('Other words.')],gu,ids,docs)==(set(),{'e1'}) and covered([unit('A full sentence.')],gu,ids,docs)[0]=={('e1',0)}
        assert selected({'t0':{'choices':{'m':'B'},'scores':{'m':{'B':1.,'C':1.,'D':0.}}}},['m'],False)=={'m':('B',None)}
        rr={s:{'a':[dict(qid='q',F1=1.)],'b':[dict(qid='q',F1=0.)]} for s in SEEDS};assert bootstrap(rr,'a','b','F1')['ci95']==[1.,1.]
        print('GOLD_REPLAY_SELF_TEST_PASS');return
    root=args.root.resolve();rp=root/A3;report=read(rp);cfg=report['config'];need(report['status']=='A3C_OFFLINE_DIAGNOSTIC_PASS' and cfg['seeds']==list(SEEDS) and cfg['historical_protocol'] is True and cfg['eta']==0 and cfg['tie_order']==list(AGENTS) and cfg['tie_tolerance']==TOL,'A3 config')
    policies=list(cfg['policies']);need(all(a in policies and b in policies for a,b in PAIRS),'policy coverage');tracked={A3:sha(rp)}
    def track(p):tracked[str(p.relative_to(root))]=sha(p);return p
    groups={};paths={}
    for s in SEEDS:
        def load(n):
            f=f'{n}_seed_{s}.json';return read(track(checked(rp.parent/f,report['output_sha256'][f])))
        groups[s]=index(load('decision_rows'),lambda r:(r['dataset'],r['qid'],r['before_stage']));paths[s]=index(load('two_round_rows'),lambda r:(r['dataset'],r['qid']))
    a0=read(track(root/INPUT/'report.json'));bc=read(track(root/BATCH/'config.json'));need(bc['split']=='val','wrong batch');rawp=track(checked(root/RAW,bc['source_raw_sha256']));raw=read(rawp);derived=read(track(checked(root/BATCH/'derived_raw/report.json',bc['derived_raw_sha256'])));need(a0['source_sha256'][BATCH+'/derived_raw/report.json']==bc['derived_raw_sha256'],'A0 lineage');need(raw['config']['split']==derived['config']['split']=='val','raw split');ri=index(raw['records'],lambda r:r['qid']);di=index(derived['records'],lambda r:r['qid']);need(set(ri)==set(di) and len(ri)==60,'raw cohort')
    questions=rows(track(checked(root/INPUT/'val/questions.jsonl',a0['output_sha256']['val/questions.jsonl'])));need({r['qid'] for r in questions}==set(ri) and all(r['split']=='val' for r in questions),'fixed cohort')
    # Freeze all choices and cohort membership BEFORE opening gold or corpus.
    planned={};cohorts={}
    for ds in DS:
        ids=sorted(q for q,r in ri.items() if r['dataset']==ds);need(len(ids)==30,'fixed dataset count');cohorts[ds]={}
        for two in (False,True):
            name='two_round' if two else 'first_round';allplans={s:{} for s in SEEDS}
            for s in SEEDS:
                for q in ids:
                    gg={st:v for (d,qq,st),v in groups[s].items() if (d,qq)==(ds,q)};ch=selected(gg,policies,two)
                    if ch is None:continue
                    need(ri[q]==di[q],'selected path differs from source raw');allplans[s][q]=ch
            need(all(set(allplans[s])==set(allplans[42]) for s in SEEDS),'seed coverage mismatch')
            silver={q for q in allplans[42] if ((ds,q) in paths[42] if two else groups[42][ds,q,'t0']['eligible'])}
            if two:
                need(silver=={q for d,q in paths[42] if d==ds},'silver path coverage')
                for s in SEEDS:
                    need(silver=={q for d,q in paths[s] if d==ds},'silver seed coverage')
                    for q in silver:
                        for m,(a,b) in allplans[s][q].items():need((a,b)==tuple(paths[s][ds,q]['policies'][m][k] for k in ('first','second')),'stored path choice mismatch')
            planned[ds,name]=allplans;cohorts[ds][name]=dict(fixed_val_qids=30,prediction_complete=sorted(allplans[42]),silver_complete=sorted(silver),excluded=sorted(set(ids)-set(allplans[42])))
    dm=read(track(root/'data_processed_v2/manifest.json'));em=read(track(root/'environments_v2_1/manifest.json'));need(sha(root/'environments_v2_1/manifest.json')==raw['config']['environment_manifest_sha256'] and sha(root/'data_processed_v2/manifest.json')==em['config']['stage01_manifest_sha256']==a0['source_sha256']['data_processed_v2/manifest.json'],'gold lineage')
    result={};records={}
    for ds in DS:
        e=dm['datasets'][ds]['splits']['val'];base=root/'data_processed_v2'/ds/'val';ar=f'{ds}/val/audit_offline_only.jsonl';gold=index(rows(track(checked(base/'gold_offline_only.jsonl',e['files_sha256']['gold_offline_only.jsonl']))),lambda r:r['qid']);corp=index(rows(track(checked(base/'corpus_env_only.jsonl',e['files_sha256']['corpus_env_only.jsonl']))),lambda r:r['qid']);audit=index(rows(track(checked(root/'environments_v2_1'/ar,em['files_sha256'][ar]))),lambda r:r['qid']);need(set(gold)==set(corp)==set(audit)==set(e['qids'])=={q for q,r in ri.items() if r['dataset']==ds} and all(r['split']=='val' and r['dataset']==ds for r in list(gold.values())+list(audit.values())),'gold qid/split mismatch');result[ds]={};records[ds]={}
        for name,cv in cohorts[ds].items():
            result[ds][name]={};records[ds][name]={};two=name=='two_round';allplans=planned[ds,name];keys=('R1','doc_R1') if not two else ('R2','doc_R2','EM','F1')
            for cohort in ('prediction_complete','silver_complete'):
                ids=cv[cohort];rr={s:{m:[] for m in policies} for s in SEEDS};rnd=[];oracles={s:{'Oracle-Full-silver':[],'Greedy-Oracle-silver':[],**{'Oracle-Last-silver:'+m:[] for m in policies}} for s in SEEDS}
                for q in ids:
                    cache={ab:score(ri[q],*ab,gold[q],audit[q],corp[q]) for ab in (list(itertools.permutations(AGENTS,2)) if two else [(a,None) for a in AGENTS])};rnd.append(summarize(list(cache.values())))
                    for s in SEEDS:
                        for m,ab in allplans[s][q].items():rr[s][m].append(cache[ab])
                        if two and cohort=='silver_complete':
                            z=paths[s][ds,q]
                            for m,k in [('Oracle-Full-silver','oracle_full'),('Greedy-Oracle-silver','greedy_oracle')]:oracles[s][m].append(cache[z[k]['first'],z[k]['second']])
                            for m,(a,b) in allplans[s][q].items():
                                last=max((x for x in z['paths'] if x['first']==a),key=lambda x:x['cumulative_new_S']);need(last['cumulative_new_S']==z['policies'][m]['oracle_last_new_S'],'oracle last mismatch');oracles[s]['Oracle-Last-silver:'+m].append(cache[a,last['second']])
                result[ds][name][cohort]=dict(n_qids=len(ids),coverage=len(ids)/30,models={m:stat([summarize(rr[s][m]) for s in SEEDS]) for m in policies},random_exact_expected=summarize(rnd),paired_bootstrap={a+' minus '+b:{k:bootstrap(rr,a,b,k) for k in keys} for a,b in PAIRS},silver_selected_oracles={m:stat([summarize(oracles[s][m]) for s in SEEDS]) for m in oracles[42]} if two and cohort=='silver_complete' else {})
                records[ds][name][cohort]=dict(policies=rr,silver_selected_oracles=oracles if two and cohort=='silver_complete' else {})
    config=dict(version=VERSION,script_sha256=sha(Path(__file__)),source_sha256=tracked,seeds=list(SEEDS));dest=root/'advanced_v1/A3-C/gold_replay_1205_v1'/digest(config)[:16];dest.mkdir(parents=True,exist_ok=True)
    def save(p,o):
        if p.exists():need(read(p)==json.loads(json.dumps(o,allow_nan=False)),'immutable output conflict');return
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
    # Verify source files still unchanged before writing.
    need(all(sha(root/k)==h for k,h in tracked.items()),'source changed');save(dest/'per_qid.json',records)
    rep=dict(status='A3C_GOLD_REPLAY_PASS',api_calls=0,fit_calls=0,config=config,cohorts=cohorts,datasets=result,output_sha256={'per_qid.json':sha(dest/'per_qid.json')},notes=['Historical validation replay only; query protocol not unified. No independent test; no fallback executed. All fixed qids accounted for. Prediction-complete primary historical cohort; silver-complete companion cohort for prior diagnostic comparison.','HotpotQA Gold Recall is full gold sentence exact whitespace-normalized substring within same document visible unit; conservative textual coverage, not semantic entailment. MuSiQue Gold Recall is annotated supporting paragraph ID with verified visible quote; not whole paragraph or semantic sufficiency. Document presence reported separately.','First-round answer not cached: no EM/F1 claimed for one round. Two-round invalid/missing/abstaining answers score zero. No Gold used in action or oracle selection; oracle paths from previous silver diagnostic only.','Partial logical tokens include selected historical query, reply and terminal answer only; NOT full online cost. No equal-budget claims.'])
    save(dest/'report.json',rep);print(json.dumps(rep,ensure_ascii=False,indent=2,allow_nan=False));print('REPORT:',dest/'report.json')
if __name__=='__main__':main()
