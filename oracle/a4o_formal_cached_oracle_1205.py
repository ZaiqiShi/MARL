#!/usr/bin/env python3
'''A4-O validation-only diagnostic with frozen common-query six paths.
No API, no fitting, no test trajectories. Silver newly-S reward, gold QA/recall
only after oracle selection. Predeclared MuSiQue val50 reported separately.
'''
import argparse, collections, itertools, json
from pathlib import Path
import a3c_formal_cached_rollout_1205 as r

g=r.gr; need=g.need; read=g.read; sha=g.sha; idx=g.index
FULL='advanced_v1/A3-C/formal_full_rollout_1205_v1/63803abddf7e77ce/report.json'
EVENT='advanced_v1/A0-D/formal_events_1205_v1/9b7556cb85a3f1be/report.json'
PATHS=tuple(itertools.permutations(r.AGENTS,2)); STAGES=tuple('R1_'+a for a in r.AGENTS)+tuple('R2_'+a+'_'+b for a,b in PATHS)
POLICIES=('primary_dev','conservative'); BASES=('V0-original-frozen','V3-Joint')
METRICS=('new_S','B_M_S','Recall','EM','F1','full_support','completed')

def select_oracles(p):
    need(set(p)==set(PATHS),'six paths required')
    for a in r.AGENTS:need(len({p[a,b]['first_new_S'] for b in r.AGENTS if b!=a})==1,'first reward mismatch')
    full=max(PATHS,key=lambda ab:p[ab]['new_S']);best=max(x['first_new_S'] for x in p.values());greedy=max((ab for ab in PATHS if p[ab]['first_new_S']==best),key=lambda ab:p[ab]['new_S'])
    return full,greedy

def state_pair(e,pol):
    f=e['policies'][pol]['facts'];need(f and len({x['id'] for x in f})==len(f),'fact order')
    return ({x['id']:x['before_state'] for x in f},{x['id']:x['after_state'] for x in f})

def rewards(es,pol):
    if set(es)!=set(STAGES):return None,'missing_silver_event'
    pairs={s:state_pair(e,pol) for s,e in es.items()};base=pairs['R1_B'][0]
    for a in r.AGENTS:
        s='R1_'+a;pre,mid=pairs[s];need(pre==base and set(mid)==set(base),'initial state mismatch')
        for b in r.AGENTS:
            if a==b:continue
            t='R2_'+a+'_'+b;pp,fin=pairs[t];need(pp==mid and set(fin)==set(base) and es[s]['after_snapshot_id']==es[t]['before_snapshot_id'],'shared first state mismatch')
    if any(v is None for x in pairs.values() for z in x for v in z.values()):return None,'unknown_silver_state'
    need(all(v in ('B','M','S') for x in pairs.values() for z in x for v in z.values()),'bad state')
    p={}
    for a,b in PATHS:
        mid=pairs['R1_'+a][1];fin=pairs['R2_'+a+'_'+b][1];s1={i for i in base if base[i]!='S' and mid[i]=='S'};s2={i for i in base if base[i]!='S' and fin[i]=='S'}
        p[a,b]=dict(first_new_S=len(s1),new_S=len(s1|s2),B_M_S=sum(base[i]=='B' and mid[i]=='M' and fin[i]=='S' for i in base),new_S_ids=sorted(s1|s2))
    return p,None

def six_paths(raw):
    # Each forced path is replayed through the same public-history checks as A3.
    if raw['status']!='attempted':return None,raw['status']
    out={}
    for a,b in PATHS:
        gs={'t0':{'choices':{'forced':a}},'R1_'+a:{'choices':{'forced':b}}}
        for stage in gs:
            own,br=r.get_group(raw,stage)
            if own is None:return None,'unavailable_public_group'
            if any((x.get('feedback') or {}).get('status') not in r.GOOD for x in br.values()):return None,'incomplete_feedback'
        out[a,b]=r.replay(raw,gs,'forced',2)
        # Missing answer is not a missing trajectory; answer scores zero.
        need(len(out[a,b]['trace'])==2 and not out[a,b]['status'].startswith('feedback_'),'path replay failure')
    return out,None

def aggregate(rr,n):
    keys=METRICS
    models=list(rr[42]);count=len(rr[42][models[0]])
    return dict(fixed_qids=n,eligible_qids=count,coverage=count/n if n else None,models={m:g.stat([{k:g.mean([x[k] for x in rr[s][m]]) for k in keys} for s in r.SEEDS]) for m in models},paired_bootstrap={a+' minus '+b:{k:g.bootstrap(rr,a,b,k) for k in keys} for a,b in [('Oracle-Full','Greedy-Oracle')]+([('Oracle-Full','Original'),('Oracle-Last','Original'),('Oracle-Full','Oracle-Last')] if 'Original' in models else [])},positive_full_minus_greedy_qids=sum(x['new_S']>y['new_S'] for x,y in zip(rr[42]['Oracle-Full'],rr[42]['Greedy-Oracle'])),positive_full_minus_greedy_rate=g.mean([float(x['new_S']>y['new_S']) for x,y in zip(rr[42]['Oracle-Full'],rr[42]['Greedy-Oracle'])]))

def main(root):
    hashes={}
    def track(p,h=None):
        p=p.resolve();v=sha(p);need(h is None or v==h,'hash mismatch '+str(p));hashes[str(p.relative_to(root))]=v;return p
    def export(p,rep,n):return track(p.parent/n,rep['output_sha256'][n])
    vp=track(root/r.VAL);vr=read(vp);need(vr['status']=='FORMAL_VAL_COLLECT_COMPLETE' and vr['complete'],'val incomplete');fp=track(root/r.FORMAL/'report.json',vr['config']['formal_report_sha256']);fr=read(fp);need(fr['summary']['status']=='FORMAL_DATA_FREEZE_PASS','freeze')
    pre=read(export(fp,fr,'oracle_qids.json'));need({k:len(set(v)) for k,v in pre.items()}=={'train':150,'val':50,'test':100},'oracle frozen IDs');need(not set(pre['train'])&set(pre['val']) and not set(pre['test'])&(set(pre['train'])|set(pre['val'])),'oracle overlap')
    raw={}
    for i in vr['checkpoint_index']:
        z=read(track(vp.parent/i['checkpoint'],i['sha256']));x=z['row'];q=x['qid'];need(q==z['qid']==i['qid'] and x['dataset']==i['dataset'] and x['split']=='val' and q not in raw,'raw identity');raw[q]=x
    need(collections.Counter(x['dataset'] for x in raw.values())=={d:200 for d in r.DS} and set(pre['val'])<={q for q,x in raw.items() if x['dataset']=='musique'},'val cohort')
    pp=track(root/FULL);pr=read(pp);need(pr['status']=='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE' and pr['config']['seeds']==list(r.SEEDS),'A3 identity');paths=read(export(pp,pr,'paths.json'))
    ep=track(root/EVENT);er=read(ep);need(er['status']=='FORMAL_EVENTS_COMPLETE','event identity');ev=idx(g.rows(export(ep,er,'offline_events.jsonl')),lambda x:(x['split'],x['qid'],x['stage']));co=g.rows(export(ep,er,'cohort.jsonl'));tr={x['qid'] for x in co if x['split']=='train' and x['dataset']=='musique'};need(len(tr)==250,'fixed train250')
    train_overlap=set(pre['train'])&tr;tc=dict(frozen_train_oracle_ids=150,within_current_train250=len(train_overlap),all_nine_joint_events=sum(all(('train',q,s) in ev for s in STAGES) for q in train_overlap),outside_current_train250=150-len(train_overlap),frozen_test_oracle_ids=100,test_trajectories_read=0)
    # Oracle decisions depend exclusively on complete silver state paths; no answer or gold tie-break.
    cases={};fail={};frozen={}
    for q,x in raw.items():
        sp,why=six_paths(x);cases[q]=sp;fail[q]=why;frozen[q]={}
        if sp is None:continue
        es={s:ev['val',q,s] for s in STAGES if ('val',q,s) in ev}
        for pol in POLICIES:
            rr,reason=rewards(es,pol)
            if rr is None:frozen[q][pol]={'reason':reason};continue
            f,gg=select_oracles(rr);item=dict(rewards=rr,full=f,greedy=gg,original={})
            for base in BASES:
                ab={s:tuple(paths[str(s)][base]['2'][q]['trace']) for s in r.SEEDS}
                if all(a in PATHS and paths[str(s)][base]['2'][q]['successful_rounds']==2 for s,a in ab.items()):item['original'][base]={s:(a,max((p for p in PATHS if p[0]==a[0]),key=lambda p:rr[p]['new_S'])) for s,a in ab.items()}
            frozen[q][pol]=item
    print('FORMAL_A4_CACHED_ORACLE_PREFLIGHT_PASS api_calls=0',flush=True)
    gold={}
    for d in r.DS:
        gold[d]=[idx(g.rows(export(fp,fr,n)),lambda x:x['qid']) for n in (f'data_processed/{d}/val/gold_offline_only.jsonl',f'environments/{d}/val/audit_offline_only.jsonl',f'data_processed/{d}/val/corpus_env_only.jsonl')];need(all(set(z)=={q for q,x in raw.items() if x['dataset']==d} for z in gold[d]),'gold cohort')
    cfg=dict(version='formal-a4-cached-oracle-1205-v1',sources=hashes,script_sha256=sha(Path(__file__)),helpers={Path(m.__file__).name:sha(Path(m.__file__)) for m in (r,g)},reward='union of newly S facts across two rounds, excluding initial S',seeds=list(r.SEEDS),tie_order=[list(p) for p in PATHS],scope='validation only; fixed existing data')
    out=root/'advanced_v1/A4-O/formal_cached_oracle_1205_v1'/g.digest(cfg)[:16];results={};details={}
    for name,ids in [('hotpotqa_val200',sorted(q for q,x in raw.items() if x['dataset']=='hotpotqa')),('musique_val200',sorted(q for q,x in raw.items() if x['dataset']=='musique')),('musique_predeclared_val50',sorted(pre['val']))]:
        results[name]={};details[name]={}
        for pol in POLICIES:
            reasons=collections.Counter();eligible=[];detail=[]
            for q in ids:
                item=frozen[q].get(pol,{})
                if 'rewards' not in item:reasons[fail[q] or item['reason']]+=1;continue
                d=raw[q]['dataset'];p={a:dict(item['rewards'][a],**{k:v for k,v in r.score(cases[q][a],raw[q],*(z[q] for z in gold[d])).items() if k in ('Recall','EM','F1','full_support','completed')},qid=q,path=list(a)) for a in PATHS};eligible.append((q,item,p));detail.append(dict(qid=q,paths=list(p.values()),full=list(item['full']),greedy=list(item['greedy']),gap=p[item['full']]['new_S']-p[item['greedy']]['new_S'],original=item['original']))
            dd=dict(excluded_by_reason=dict(reasons));rr={s:{m:[] for m in ('Oracle-Full','Greedy-Oracle')} for s in r.SEEDS}
            for q,item,p in eligible:
                for s in r.SEEDS:rr[s]['Oracle-Full'].append(p[item['full']]);rr[s]['Greedy-Oracle'].append(p[item['greedy']])
            dd['strict_long_horizon']=aggregate(rr,len(ids));dd['by_original_policy']={}
            for base in BASES:
                rrr={s:{m:[] for m in ('Oracle-Full','Greedy-Oracle','Original','Oracle-Last')} for s in r.SEEDS}
                for q,item,p in eligible:
                    if base not in item['original']:continue
                    for s in r.SEEDS:
                        a,b=item['original'][base][s]
                        for m,ab in [('Oracle-Full',item['full']),('Greedy-Oracle',item['greedy']),('Original',a),('Oracle-Last',b)]:rrr[s][m].append(p[ab])
                dd['by_original_policy'][base]=aggregate(rrr,len(ids))
            results[name][pol]=dd;details[name][pol]=detail
            zz=dd['strict_long_horizon'];print(name,pol,'eligible',zz['eligible_qids'],'/',len(ids),'Full-Greedy',json.dumps(zz['paired_bootstrap']['Oracle-Full minus Greedy-Oracle']['new_S']),'positive',zz['positive_full_minus_greedy_qids'],flush=True)
            for base,x in dd['by_original_policy'].items():print(base,'eligible',x['eligible_qids'],'models',json.dumps(x['models'],ensure_ascii=False),flush=True)
    r.atomic(out/'per_qid.json',details);rep=dict(status='FORMAL_A4_CACHED_ORACLE_COMPLETE',api_calls=0,config=cfg,train_oracle_coverage=tc,results=results,output_sha256={'per_qid.json':sha(out/'per_qid.json')},notes=['Automatic silver, both label policies; complete six-path known-state cases only; excluded fixed IDs counted, no success-based resampling.','Oracle chooses solely cumulative newly-S reward, ties fixed B/C/D; first ties for Greedy resolved by maximum cumulative continuation. Gold metrics evaluated afterwards.','No independent test, no original31 replication claim, no expanded training cohort. Train coverage counts joint events only, not complete known states.'])
    r.atomic(out/'report.json',rep);print('TRAIN_ORACLE_COVERAGE',json.dumps(tc));print(rep['status'],'api_calls=0');print('REPORT:',out/'report.json')

def selftest():
    base={'f':'B','g':'M','h':'M'};mid={'B':{'f':'M','g':'S','h':'M'},'C':{'f':'M','g':'M','h':'M'},'D':base};fin={a:dict(mid[a]) for a in r.AGENTS};fin['C']={'f':'S','g':'S','h':'S'}
    def e(a,b,x,y):return dict(before_snapshot_id=x,after_snapshot_id=y,policies={p:dict(facts=[dict(id=k,before_state=a[k],after_state=b[k]) for k in a]) for p in POLICIES})
    es={'R1_'+a:e(base,mid[a],'t0',a) for a in r.AGENTS};es.update({'R2_'+a+'_'+b:e(mid[a],fin[a],a,a+b) for a,b in PATHS});p,why=rewards(es,'primary_dev');f,gg=select_oracles(p);assert why is None and f==('C','B') and gg==('B','C') and p[f]['new_S']-p[gg]['new_S']==2 and p[f]['B_M_S']==1
    # Immediate tie chooses the strongest continuation, not arbitrary first agent.
    pp={ab:dict(v,first_new_S=0) for ab,v in p.items()};assert select_oracles(pp)==(f,f)
    es['R2_C_B']['policies']['primary_dev']['facts'][0]['after_state']=None;assert rewards(es,'primary_dev')[1]=='unknown_silver_state';assert rewards({},'primary_dev')[1]=='missing_silver_event'
    rr={s:{'Oracle-Full':[dict(qid='q',**{k:1 for k in METRICS})],'Greedy-Oracle':[dict(qid='q',**{k:0 for k in METRICS})]} for s in r.SEEDS};assert aggregate(rr,2)['positive_full_minus_greedy_qids']==1;print('FORMAL_A4_CACHED_ORACLE_SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest() if a.self_test else main(a.root.resolve())
