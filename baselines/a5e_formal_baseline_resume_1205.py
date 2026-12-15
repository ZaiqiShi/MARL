#!/usr/bin/env python3
"""Complete B5/SE on frozen validation public snapshots; no training/test.
Default plan only; --live --max-new-calls N explicitly enables bounded sampling.
Separate SQLite cache per sample; terminal invalid samples remain unknown.
"""
import argparse, collections, fcntl, json, math, os
from pathlib import Path
import numpy as np
import a5e_formal_baselines_1205 as b
c=b.c; need=b.need; DS=b.DS; SEEDS=b.SEEDS; Z=b.Z
BASE='advanced_v1/A5-E/formal_baselines_1205_v1/1e86c53e95e0807c/report.json'
MODEL='qwen3.8-flash'; ENDPOINT='https://dashscope.aliyuncs.com/compatible-mode/v1'

def make_jobs(step,plan,old,base):
    pp=plan['public_payload'];sid=plan['snapshot_id'];q=plan['qid'];ds=plan['dataset'];ids=base['fact_order'];need(ids==[f['fact_id'] for f in pp['facts']],'fact identity')
    old=old or {};same=bool(old) and old['qid']==q and old['dataset']==ds and old['payload']['question']==pp['question'] and old['payload']['visible_evidence']==pp['visible_evidence']
    j={'payload':dict(question=pp['question'],visible_evidence=pp['visible_evidence'],graph=plan['feature_graph'])};tasks=[];reuse={};first={};local={};global_keys=[]
    def add(kind,key,p,**kw):
        t=dict(snapshot_id=sid,qid=q,dataset=ds,kind=kind,key=key,payload=p,**kw);tasks.append(t);return key
    for f,p1 in zip(ids,base['B1']):
        need(len(p1)==3 and sum(p1)==1 and set(p1)<=set([0,1]),'B1 not one-hot');first[f]=int(np.argmax(p1));n=plan['fact_to_feature_node'][f];p=step.payload(j,n);exact=False
        if same and plan['route']=='verified_legacy13':
            z=b.validated(step,old,'local_'+n+'_0','local',p);exact=z is not None and Z[z['state']]==first[f]
        local[f]=[]
        for i in range(1,5):
            k='local_'+n+'_'+str(i);local[f].append(k);z=b.validated(step,old,k,'local',p) if exact else None
            if z is None:add('local',k,p,fact_id=f,sample_index=i)
            else:reuse[k]=z
    p=step.payload(j)
    for i in range(5):
        k='global_'+str(i);global_keys.append(k);z=b.validated(step,old,k,'global',p) if same else None
        if z is None:add('global',k,p,sample_index=i)
        else:reuse[k]=z
    if all(k in reuse for k in global_keys):
        cp=dict(question=pp['question'],answers=[reuse[k]['answer'] for k in global_keys]);z=b.validated(step,old,'cluster','cluster',cp) if same else None
        if z is None:add('cluster','cluster',cp)
        else:reuse['cluster']=z
    else:add('cluster','cluster',None,depends_on_global_samples=True)
    job=dict(snapshot_id=sid,qid=q,dataset=ds,question=pp['question'],first=first,local=local,global_keys=global_keys,reuse=reuse,base=base,tasks=tasks)
    return job

def realized(job,records,step):
    values=dict(job['reuse']);terminal=set(values)
    for t in job['tasks']:
        k=t['key'];r=records.get(task_id(t))
        if r is not None:
            terminal.add(k)
            if r['status']=='ok':values[k]=r['parsed']
    b5={}
    for f,keys in job['local'].items():
        if all(k in values for k in keys):b5[f]=(np.bincount([job['first'][f]]+[Z[values[k]['state']] for k in keys],minlength=3)/5).tolist()
    se=float(step.entropy(values['cluster']['clusters'])/math.log(5)) if 'cluster' in values else None
    return values,terminal,b5,se

def task_id(t):return c.digest([t['snapshot_id'],t['key']])

def payload_for(t,job,values,terminal):
    if t['kind']!='cluster':return t['payload'],'ready'
    keys=job['global_keys']
    if not all(k in terminal for k in keys):return None,'waiting_global'
    if not all(k in values for k in keys):return None,'blocked_invalid_global'
    p=dict(question=job['question'],answers=[values[k]['answer'] for k in keys]);need(t['payload'] is None or t['payload']==p,'cluster dependency drift');return p,'ready'

def request(step,out,t,p):
    # Distinct database per sample, including temperature-0 cluster. Resumption
    # may reuse a successfully received response after an interrupted export.
    key=task_id(t);client=step.SamplingClient(out/'cache'/(key+'.sqlite'),ENDPOINT,MODEL,MODEL,os.environ['MARL_API_KEY'],max_tokens=2048,temperature=0 if t['kind']=='cluster' else .7)
    try:r=step.ref.call(client,step.PROMPTS[t['kind']],p,MODEL)
    finally:client.close()
    if r['status']=='response_received':
        try:r.update(status='ok',parsed=step.valid(json.loads(r['raw_reply']),t['kind'],p))
        except (ValueError,TypeError,KeyError,AttributeError) as e:r.update(status='invalid_output',reason=type(e).__name__)
    return r

def verify(step,t,p,r):
    need(r['input']==p and r['prompt_sha256']==step.pilot.digest(step.ref.messages(step.PROMPTS[t['kind']],p)),'stored request mismatch')
    if r['status']=='ok':need(r['served_model']==MODEL and r['finish_reason']=='stop' and r['parsed']==step.valid(json.loads(r['raw_reply']),t['kind'],p),'stored response mismatch')
    else:need(r['status'] in ('invalid_output','invalid_response','provider_filtered'),'unexpected terminal response')

def estimate(tasks,legacy):
    u=collections.defaultdict(list)
    for j in legacy.values():
        for k,r in j['calls'].items():
            n=(r.get('usage') or {}).get('total_tokens');kind=k.split('_')[0]
            if r.get('status')=='ok' and type(n)==int and n>0:u[j['dataset'],kind].append(n)
    ans={};total=0.;missing=False
    for (ds,kind),n in sorted(collections.Counter((t['dataset'],t['kind']) for t in tasks).items()):
        v=u[ds,kind];m=float(np.mean(v)) if v else None;est=n*m if m is not None else None
        ans[ds+'/'+kind]=dict(calls=n,legacy_usage_samples=len(v),mean_tokens=m,estimated_tokens=est)
        if est is None:missing=True
        else:total+=est
    return dict(by_group=ans,total_estimated_tokens=None if missing else int(round(total)),note='Legacy mean usage, not a hard token bound; includes planned clusters even if blocked.')

def evaluate(rows,labels,preds):
    node=collections.defaultdict(list);whole=collections.defaultdict(list)
    for r in rows:
        ds,q,sid=r['dataset'],r['qid'],r['snapshot_id'];p=labels[sid]['policies']['primary_dev'];ids=r['fact_order'];lab={x['fact_id']:Z[x['state']] for x in p['states']};need(set(ids)==set(lab),'label alignment')
        joint={s:preds[s][sid] for s in SEEDS}
        for s,x in joint.items():need(x['qid']==q and x['fact_order']==ids,'joint prediction alignment')
        for i,k in enumerate(ids):
            y=lab[k]
            if y<0:continue
            mm={'B1':r['B1'][i],'B1_rule':r['B1_rule'][i],**{f'A1_joint_seed{s}':joint[s]['p_BMS'][i] for s in SEEDS}}
            for m,x in mm.items():node[ds,'all_B1',m].append((q,y,x))
            if k in r['B5']:
                for m,x in {**mm,'B5':r['B5'][k]}.items():node[ds,'matched_B5',m].append((q,y,x))
        if p['chain_label'] is None:continue
        y=1-p['chain_label'];mm={'B1_max_risk':max(1-x[2] for x in r['B1']),'B1_rule_max_risk':max(1-x[2] for x in r['B1_rule'])}
        for s,x in joint.items():mm[f'A1_max_risk_seed{s}']=1-min(z[2] for z in x['p_BMS']);mm[f'A1_1_minus_C_seed{s}']=1-x['C']
        for m,x in mm.items():whole[ds,'all_B1',m].append((q,y,x))
        has_b5=len(r['B5'])==len(ids);has_se=r['semantic_entropy'] is not None
        if has_b5:
            bb={**mm,'B5_max_risk':max(1-x[2] for x in r['B5'].values())}
            for m,x in bb.items():whole[ds,'matched_B5',m].append((q,y,x))
        if has_se:
            for m,x in {**mm,'Semantic_Entropy':r['semantic_entropy']}.items():whole[ds,'matched_SE',m].append((q,y,x))
        if has_b5 and has_se:
            for m,x in {**bb,'Semantic_Entropy':r['semantic_entropy']}.items():whole[ds,'matched_all',m].append((q,y,x))
    report={d:dict(node={},whole_graph_risk={},paired_baseline_minus_A1={}) for d in DS}
    for (d,co,m),rr in node.items():report[d]['node'].setdefault(co,{})[m]=b.scores(rr)
    for (d,co,m),rr in whole.items():report[d]['whole_graph_risk'].setdefault(co,{})[m]=b.risk(rr)
    for d in DS:
        for co,mm in report[d]['node'].items():
            names=[f'A1_joint_seed{s}' for s in SEEDS];mm['A1_joint_mean_std']={k:dict(mean=float(np.mean([mm[n][k] for n in names])),sample_std=float(np.std([mm[n][k] for n in names],ddof=1))) for k in ('brier','macro_f1','accuracy')}
            rr=[node[d,co,n] for n in names];report[d]['paired_baseline_minus_A1'][co]={m:b.pair_ci(node[d,co,m],rr[0],rr) for m in ('B1','B1_rule','B5') if m in mm}
    return report

def main(a):
    import a0d_events_features_1205 as ef
    root=a.root.resolve();rp=root/BASE;rep=c.read(rp);need(rep['status']=='FORMAL_A5_CACHED_BASELINES_COMPLETE' and rep['pending_logical_calls']==11793,'wrong frozen baseline report')
    for rel,h in rep['config']['sources'].items():need(c.sha(root/rel)==h,'baseline source hash '+rel)
    need(c.sha(Path(b.__file__))==rep['config']['script_sha256'],'baseline script hash')
    for name,h in rep['output_sha256'].items():need(c.sha(rp.parent/name)==h,'baseline output hash '+name)
    saved=c.read(rp.parent/'predictions.json');original_tasks=c.read(rp.parent/'pending_sample_plan.json');need(len(saved)==864 and len(original_tasks)==11793,'frozen size')
    step=ef.load_step09(root);legacy,_=ef.legacy_jobs(root,step);fp=root/b.FEATURE;fr=c.read(fp);plans=c.index(c.rows(fp.parent/'feature_plans.jsonl'),lambda x:x['snapshot_id']);jobs={};tasks=[]
    for row in saved:
        sid=row['snapshot_id'];p=plans[sid];need(p['split']=='val' and row['split']=='val' and p['qid']==row['qid'] and p['dataset']==row['dataset'],'frozen public validation identity');j=make_jobs(step,p,legacy.get(sid),row);jobs[sid]=j;tasks.extend(j['tasks']);_,_,b5,se=realized(j,{},step);need(b5==row['B5'] and se==row['semantic_entropy'],'legacy reconstruction mismatch '+sid)
    need(len(jobs)==864 and tasks==original_tasks,'pending plan reconstruction mismatch');ti=c.index(tasks,task_id)
    cfg=dict(version='formal-a5-baseline-resume-1205-v1',source_report_sha256=c.sha(rp),script_sha256=c.sha(Path(__file__)),tasks_sha256=c.digest(tasks),model=MODEL,endpoint=ENDPOINT,temperature=.7,cluster_temperature=0,max_tokens=2048)
    out=root/'advanced_v1/A5-E/formal_baseline_resume_1205_v1'/c.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    for n in ('records','failures','cache'):(out/n).mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or c.read(cp)==cfg,'resume config mismatch');c.atomic(cp,cfg)
        records={};failures=collections.defaultdict(list)
        for p in (out/'records').glob('*.json'):
            z=c.read(p);t=ti[p.stem];need(z['task']==t,'record task mismatch');records[p.stem]=z['response']
        for p in (out/'failures').glob('*.json'):
            z=c.read(p);k=task_id(z['task']);need(ti[k]==z['task'],'failure task mismatch');failures[k].append(z['response'])
        # Verify stored records against the reconstructed global sample sequence.
        for j in jobs.values():
            v,term,_,_=realized(j,records,step)
            for t in j['tasks']:
                k=task_id(t)
                if k in records:
                    p,state=payload_for(t,j,v,term);need(state=='ready','stored cluster without valid globals');verify(step,t,p,records[k])
        selected=lambda t:a.kind=='all' or (a.kind=='b5' and t['kind']=='local') or (a.kind=='se' and t['kind'] in ('global','cluster'))
        def remaining():
            pending=[];blocked=[]
            for j in jobs.values():
                v,term,_,_=realized(j,records,step)
                for t in j['tasks']:
                    if task_id(t) in records:continue
                    _,state=payload_for(t,j,v,term)
                    (blocked if state=='blocked_invalid_global' else pending).append(t)
            return pending,blocked
        pending,blocked=remaining();picked=[t for t in pending if selected(t)]
        print(json.dumps(dict(status='FORMAL_A5_BASELINE_RESUME_PREFLIGHT_PASS',api_calls=0,kind=a.kind,remaining_all=len(pending),remaining_selected=len(picked),blocked_clusters=len(blocked),estimate=estimate(picked,legacy),output=str(out)),ensure_ascii=False,indent=2),flush=True)
        new=0;stop=None
        if a.live:
            need(a.max_new_calls>0,'live requires positive --max-new-calls');need(os.environ.get('MARL_API_KEY') and os.environ.get('MARL_BASE_URL')==ENDPOINT and os.environ.get('MARL_MODEL')==MODEL and os.environ.get('MARL_MODEL_REVISION')==MODEL,'configure frozen API endpoint/model/revision')
            for t in tasks:
                k=task_id(t)
                if not selected(t) or k in records:continue
                j=jobs[t['snapshot_id']];v,term,_,_=realized(j,records,step);p,state=payload_for(t,j,v,term)
                if state=='blocked_invalid_global':continue
                need(state=='ready','task order: cluster before globals')
                if new>=a.max_new_calls:stop='max_new_calls';break
                if failures[k] and not a.retry_transport:stop='previous_transport_failure_use_retry_transport_after_repair';break
                r=request(step,out,t,p);new+=1
                if r['status']=='transport_error' and 'content_filter' in str(r.get('reason','')).lower():r['status']='provider_filtered'
                if r['status'] in ('transport_error','model_mismatch'):
                    c.atomic(out/'failures'/(k+'_'+str(len(failures[k]))+'.json'),dict(task=t,response=r));failures[k].append(r);stop=r['status'];break
                verify(step,t,p,r);c.atomic(out/'records'/(k+'.json'),dict(task=t,response=r));records[k]=r
                if new%100==0:print('PROGRESS',a.kind,new,'/',a.max_new_calls,flush=True)
        pending,blocked=remaining();outrows=[];coverage={d:collections.Counter() for d in DS}
        for j in jobs.values():
            _,_,bb,se=realized(j,records,step);r=dict(j['base'],B5=bb,semantic_entropy=se);outrows.append(r);cv=coverage[j['dataset']];cv['snapshots']+=1;cv['facts']+=len(j['first']);cv['B5_facts']+=len(bb);cv['B5_complete_snapshots']+=int(len(bb)==len(j['first']));cv['SE_complete_snapshots']+=int(se is not None)
        labels=c.index(c.rows(root/c.LAB),lambda x:x['snapshot_id']);preds={s:c.index(c.rows(root/c.A1/f'joint19/seed_{s}/validation_predictions.jsonl'),lambda x:x['snapshot_id']) for s in SEEDS};metrics=evaluate(outrows,labels,preds)
        led=collections.defaultdict(collections.Counter)
        for k,r in records.items():
            t=ti[k];z=led[t['dataset']+'/'+t['kind']];z[r['status']]+=1;z['recorded_calls']+=1;n=(r.get('usage') or {}).get('total_tokens');z['reported_tokens']+=n if type(n)==int else 0;z['missing_usage']+=int(type(n)!=int);z['cache_hits']+=int(r.get('cache_hit') is True)
        c.atomic(out/'predictions.json',outrows);c.atomic(out/'remaining_tasks.json',pending);c.atomic(out/'blocked_clusters.json',blocked)
        result=dict(status='FORMAL_A5_BASELINE_RESUME_COMPLETE' if not pending else 'FORMAL_A5_BASELINE_RESUME_PARTIAL',complete_protocol=not pending,all_valid_baselines=all(x['B5_facts']==x['facts'] and x['SE_complete_snapshots']==x['snapshots'] for x in coverage.values()),api_calls_this_run=new,stop_reason=stop,remaining_all=len(pending),remaining_b5=sum(t['kind']=='local' for t in pending),remaining_se=sum(t['kind']!='local' for t in pending),blocked_clusters=len(blocked),transport_or_model_failures=sum(map(len,failures.values())),coverage={d:dict(x) for d,x in coverage.items()},ledger={k:dict(v) for k,v in led.items()},metrics=metrics,config=cfg,output_sha256={n:c.sha(out/n) for n in ('predictions.json','remaining_tasks.json','blocked_clusters.json')},notes=['Same 864 frozen validation public snapshots; exact pending plan; no test or training.','Invalid outputs retained, no imputation, no automatic format retries; clusters with invalid global draws excluded.','Whole-graph risk target is silver fact chain, not independent whole-question sufficiency.','Logical attempts this run are not certified provider billable requests; transport costs may be unknown.'])
        c.atomic(out/'report.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','config','output_sha256')},ensure_ascii=False,indent=2),flush=True)
        for d,m in metrics.items():
            for co,mm in m['node'].items():print(d,co,{k:{i:x.get(i) for i in ('n','brier','macro_f1','accuracy')} for k,x in mm.items()},flush=True)
            for co,mm in m['whole_graph_risk'].items():print(d,co,mm,flush=True)
        print('REPORT:',out/'report.json',flush=True)

def selftest():
    from types import SimpleNamespace
    step=SimpleNamespace(entropy=lambda gs:-sum(len(g)/5*math.log(len(g)/5) for g in gs))
    sid='s';ts=[dict(snapshot_id=sid,key='local_'+str(i),kind='local') for i in range(4)];gs=[dict(snapshot_id=sid,key='global_'+str(i),kind='global') for i in range(5)];ct=dict(snapshot_id=sid,key='cluster',kind='cluster',payload=None);job=dict(reuse={},first={'f':0},local={'f':[x['key'] for x in ts]},global_keys=[x['key'] for x in gs],tasks=ts+gs+[ct],question='Q')
    rs={task_id(t):dict(status='ok',parsed={'state':'M'}) for t in ts};v,term,bb,se=realized(job,rs,step);need(bb=={'f':[.2,.8,0.]} and se is None and payload_for(ct,job,v,term)[1]=='waiting_global','B5/cluster waiting')
    rs.update({task_id(t):dict(status='ok',parsed={'answer':'A'}) for t in gs});v,term,_,_=realized(job,rs,step);need(payload_for(ct,job,v,term)==({'question':'Q','answers':['A']*5},'ready'),'cluster order');rs[task_id(ct)]=dict(status='ok',parsed={'clusters':[[0,1,2,3,4]]});need(realized(job,rs,step)[3]==0,'entropy');del rs[task_id(ct)];rs[task_id(gs[0])]=dict(status='invalid_output');v,term,_,_=realized(job,rs,step);need(payload_for(ct,job,v,term)[1]=='blocked_invalid_global','invalid draw block')
    print('FORMAL_A5_BASELINE_RESUME_SELFTEST_PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--kind',choices=('all','b5','se'),default='all');p.add_argument('--live',action='store_true');p.add_argument('--max-new-calls',type=int,default=0);p.add_argument('--retry-transport',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest() if a.self_test else main(a)
