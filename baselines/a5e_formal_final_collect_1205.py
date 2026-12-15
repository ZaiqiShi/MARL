#!/usr/bin/env python3
"""Frozen validation forced-answer and independent-sufficiency acquisition.
Bounded concurrent offline requests; post-hoc cached budget feasibility only.
No live hard cap certification, no policy reranking, no model training/test.
"""
import argparse, collections, fcntl, json, os, statistics, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import a5e_formal_final_preflight_1205 as p

need=p.need; read=p.read; sha=p.sha; atomic=p.atomic
MODEL='qwen3.8-flash'; ENDPOINT='https://dashscope.aliyuncs.com/compatible-mode/v1'
KINDS=('forced_answer','sufficiency'); CAPS={'forced_answer':512,'sufficiency':1024}
PROMPTS={'forced_answer':p.FORCE_PROMPT,'sufficiency':p.SUFF_PROMPT}

def parse(t,raw):
    z=json.loads(raw);need(isinstance(z,dict),'object required')
    ids={x['unit_id'] for x in t['payload']['visible_evidence']};s=z.get('support_ids')
    need(isinstance(s,list) and all(isinstance(x,str) for x in s) and len(s)==len(set(s)) and set(s)<=ids,'invalid support ids')
    if t['kind']=='forced_answer':
        need(set(z)=={'answer','support_ids'} and isinstance(z['answer'],str) and z['answer'].strip() and z['answer'].strip().lower() not in ('null','none','unknown','i don\'t know','insufficient evidence','cannot answer','n/a','no answer','abstain'),'invalid forced answer')
    else:
        need(set(z)=={'sufficient','support_ids','missing_premises'} and (z['sufficient'] is None or type(z['sufficient']) is bool),'invalid sufficiency')
        m=z['missing_premises'];need(isinstance(m,list) and all(isinstance(x,str) and x.strip() for x in m),'invalid missing premises')
        need(z['sufficient'] is not True or (bool(s) and not m),'sufficient requires support')
        need(z['sufficient'] is not False or bool(m),'insufficient requires premise')
    return z

def request(step,out,t):
    k=t['task_id'];kind=t['kind'];client=step.SamplingClient(out/'cache'/(k+'.sqlite'),ENDPOINT,MODEL,MODEL,os.environ['MARL_API_KEY'],max_tokens=CAPS[kind],temperature=0)
    try:r=step.ref.call(client,PROMPTS[kind],t['payload'],MODEL)
    finally:client.close()
    if r['status']=='response_received':
        try:r.update(status='ok',parsed=parse(t,r['raw_reply']))
        except (ValueError,TypeError,KeyError,AttributeError):r.update(status='invalid_output',reason='schema')
    if r['status']=='transport_error' and 'content_filter' in str(r.get('reason','')).lower():r['status']='provider_filtered'
    return r

def verify(step,t,r):
    need(r['input']==t['payload'] and r['prompt_sha256']==step.pilot.digest(step.ref.messages(PROMPTS[t['kind']],t['payload'])),'request drift')
    need(r['status'] in ('ok','invalid_output','invalid_response','provider_filtered'),'terminal status')
    if r['status']=='ok':need(r['served_model']==MODEL and r['finish_reason']=='stop' and r['parsed']==parse(t,r['raw_reply']),'response drift')

def feasible(path,r):
    # Offline accounting: no prompt tokenizer is assumed before requests.
    if not path['forced_task_id']:return 'excluded',None
    if r is None:return 'pending',None
    u=r.get('usage') or {};pt=u.get('prompt_tokens');tt=u.get('total_tokens')
    if type(pt) is not int or type(tt) is not int or not 0<=pt<=tt:return 'usage_unknown',None
    n=path['pre_answer_tokens']+tt
    if pt+CAPS['forced_answer']>path['remaining_answer_budget'] or n>path['budget'] or tt>pt+CAPS['forced_answer']:return 'budget_infeasible',n
    if r['status']!='ok':return 'invalid_answer',n
    return 'valid',n

def evaluate(root,pre,records,tasks,paths,snaps,out):
    import a5e_formal_baselines_1205 as base
    import a5e_formal_calibration_1205 as cal
    from a3c_formal_cached_rollout_1205 import gr, FORMAL
    # Open gold only after all paid requests have finished. No gold in prompts.
    f=root/FORMAL;fr=read(f/'report.json');need(fr['summary']['status']=='FORMAL_DATA_FREEZE_PASS','freeze incomplete')
    gold={}
    for ds in p.DS:
        rel=f'data_processed/{ds}/val/gold_offline_only.jsonl';gp=f/rel;need(sha(gp)==fr['output_sha256'][rel],'gold hash');gg=p.rows(gp);need(len(gg)==200,'gold size');gold.update({z['qid']:z for z in gg})
    need(len(gold)==400 and all(t['qid'] in gold for t in tasks.values()),'cohort')
    # Unique answer quality for all returned answers, even if no cached budget fits.
    scores={}
    for k,t in tasks.items():
        r=records[k]
        if t['kind']=='forced_answer' and r['status']=='ok':
            g=gold[t['qid']];refs=[g['answer']]+g.get('answer_aliases',[]);em,f1=zip(*(gr.match(r['parsed']['answer'],x) for x in refs));scores[k]=(max(em),max(f1))
    by=collections.defaultdict(list);stops=collections.defaultdict(collections.Counter);outpaths=[]
    for x in paths:
        k=x['forced_task_id'];state,n=feasible(x,records.get(k));em,f1=scores[k] if state=='valid' else (0.,0.)
        by[x['budget'],x['dataset'],x['policy'],x['seed']].append(dict(qid=x['qid'],state=state,EM=em,F1=f1,valid=float(state=='valid'),tokens=n if state=='valid' else None))
        if x['policy']=='V3-Joint':
            c=stops[x['budget'],x['dataset'],x['seed']];c['paths']+=1;v=records.get(x['sufficiency_task_id'],{});y=v.get('parsed',{}).get('sufficient') if v.get('status')=='ok' else None
            if y is not None:c['known_sufficiency']+=1;c['sufficient']+=int(y)
            if x['stop_reason']=='sufficient':
                c['confidence_stops']+=1
                if y is not None:c['confidence_stops_known']+=1;c['false_sufficient']+=int(not y)
        outpaths.append(dict(budget=x['budget'],dataset=x['dataset'],policy=x['policy'],seed=x['seed'],qid=x['qid'],state=state,EM=em,F1=f1,posthoc_tokens=n))
    force={}
    for (B,ds,pol,s),rs in by.items():
        need(len(rs)==200 and len({r['qid'] for r in rs})==200,'fixed denominator');vs=[r for r in rs if r['state']=='valid'];d=dict(n=200,n_valid=len(vs),status_counts=dict(collections.Counter(r['state'] for r in rs)),EM=statistics.mean(r['EM'] for r in rs),F1=statistics.mean(r['F1'] for r in rs),mean_tokens_valid=statistics.mean(r['tokens'] for r in vs) if vs else None)
        force.setdefault(str(B),{}).setdefault(ds,{}).setdefault(pol,{})[str(s)]=d
    for B,dd in force.items():
        for ds,pp in dd.items():
            for pol,ss in pp.items():
                vv=[ss[str(s)] for s in p.SEEDS];ss['aggregate']={m:dict(mean=statistics.mean(v[m] for v in vv),sample_std=statistics.stdev(v[m] for v in vv)) for m in ('EM','F1','n_valid')}
                if B=='48000':print('FORCED_POSTHOC',ds,pol,ss['aggregate'],flush=True)
    bp=root/p.BASE;br=read(bp);fp=bp.parent/'predictions.json';need(sha(fp)==br['output_sha256'][fp.name],'baseline export hash');pred=p.index(read(fp),lambda z:z['snapshot_id']);cp=read(root/base.CAL);h=cp['config']['sources'];joint={}
    for s in p.SEEDS:
        rel=cal.A1+f'/joint19/seed_{s}/validation_predictions.jsonl';need(sha(root/rel)==h[rel],'A1 predictions hash');joint[s]=p.index(p.rows(root/rel),lambda z:z['snapshot_id'])
    risks=collections.defaultdict(list);cov=collections.Counter();known=[]
    for x in snaps:
        sid=x['snapshot_id'];q=x['qid'];ds=x['dataset'];r=records[x['task_id']];v=pred[sid];cov[ds,'snapshots']+=1;need(v['qid']==q and all(joint[s][sid]['qid']==q for s in p.SEEDS),'snapshot identity')
        y=r.get('parsed',{}).get('sufficient') if r['status']=='ok' else None
        if y is None:cov[ds,'unknown_or_invalid']+=1;continue
        cov[ds,'known']+=1;y=int(not y);mm={'B1':max(1-z[2] for z in v['B1']),'B1_rule':max(1-z[2] for z in v['B1_rule'])}
        for s in p.SEEDS:
            a=joint[s][sid];mm[f'A1_1_minus_C_seed{s}']=1-a['C'];mm[f'A1_max_risk_seed{s}']=1-min(z[2] for z in a['p_BMS'])
        if len(v['B5'])==len(v['fact_order']):mm['B5']=max(1-z[2] for z in v['B5'].values())
        if v['semantic_entropy'] is not None:mm['Semantic_Entropy']=v['semantic_entropy']
        for m,z in mm.items():risks[ds,'available',m].append((q,y,z))
        if 'B5' in mm and 'Semantic_Entropy' in mm:
            cov[ds,'matched_all']+=1
            for m,z in mm.items():risks[ds,'matched_all',m].append((q,y,z))
        known.append(dict(snapshot_id=sid,qid=q,dataset=ds,insufficient=y,scores=mm))
    sr={}
    for (ds,co,m),rr in risks.items():
        z=base.risk(rr)
        if m.startswith('A1_1_minus_C'):z['binary_brier']=statistics.mean((y-v)**2 for _,y,v in rr)
        sr.setdefault(ds,{}).setdefault(co,{})[m]=z
    for ds,dd in sr.items():
        for co,mm in dd.items():
            for m in ('A1_1_minus_C','A1_max_risk'):
                vv=[mm[f'{m}_seed{s}'] for s in p.SEEDS];mm[m+'_mean_std']={k:dict(mean=statistics.mean(v[k] for v in vv),sample_std=statistics.stdev(v[k] for v in vv)) for k in ('auroc','auprc','binary_brier') if all(v.get(k) is not None for v in vv)}
        print('INDEPENDENT_SUFFICIENCY',ds,dd.get('matched_all',{}),flush=True)
    sc={}
    for (B,ds,s),c in stops.items():sc.setdefault(str(B),{}).setdefault(ds,{})[str(s)]={**c,'false_sufficient_rate':c['false_sufficient']/c['confidence_stops_known'] if c['confidence_stops_known'] else None}
    atomic(out/'forced_path_results.json',outpaths);atomic(out/'sufficiency_snapshot_results.json',known)
    return dict(forced_budget_posthoc=force,independent_sufficiency_risk=sr,sufficiency_coverage={'/'.join(k):v for k,v in cov.items()},V3_stop_diagnostics=sc,output_sha256={n:sha(out/n) for n in ('forced_path_results.json','sufficiency_snapshot_results.json')})

def main(a):
    import a0d_events_features_1205 as ef
    root=a.root.resolve();pp= [root/a.preflight_report] if a.preflight_report else sorted((root/'advanced_v1/A5-E/formal_final_preflight_1205_v1').glob('*/report.json'));pp=[z for z in pp if read(z)['status']=='FORMAL_A5_FINAL_PREFLIGHT_COMPLETE'];need(len(pp)==1,'select --preflight-report');rp=pp[0];r=read(rp)
    need(r['validation_qids']==400 and r['unique_forced_answer_tasks']==996 and r['unique_independent_sufficiency_tasks']==987,'frozen counts')
    need(r['config']['force_prompt']==PROMPTS['forced_answer'] and r['config']['sufficiency_prompt']==PROMPTS['sufficiency'] and r['config']['force_cap']==512 and r['config']['sufficiency_cap']==1024,'protocol drift')
    for rel,h in r['config']['sources'].items():need(sha(root/rel)==h,'source drift '+rel)
    def export(n):z=rp.parent/n;need(sha(z)==r['output_sha256'][n],'plan drift '+n);return read(z)
    tasklist=export('forced_answer_plan.json')+export('sufficiency_plan.json');tasks=p.index(tasklist,lambda t:t['task_id']);paths=export('budget_path_task_map.json');snaps=export('snapshot_task_map.json');need(len(tasks)==1983 and len(paths)==84000 and len(snaps)==864,'plan sizes')
    for k,t in tasks.items():
        need(k==p.digest(dict(kind=t['kind'],qid=t['qid'],payload=t['payload'])) and t['kind'] in KINDS and set(t['payload'])==({'question','visible_evidence','graph'} if t['kind']=='forced_answer' else {'question','visible_evidence'}),'task identity')
    need(all(x['forced_task_id'] is None or x['forced_task_id'] in tasks for x in paths) and all(x['task_id'] in tasks for x in snaps),'mapping')
    cfg=dict(version='formal-final-collect-1205-v1',preflight_sha256=sha(rp),script_sha256=sha(Path(__file__)),step09_sha256=sha(root/'09_collect_uncertainty_features.py'),model=MODEL,endpoint=ENDPOINT,temperature=0,caps=CAPS,prompts=PROMPTS)
    out=root/'advanced_v1/A5-E/formal_final_collect_1205_v1'/p.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    for n in ('records','failures','cache'):(out/n).mkdir(exist_ok=True)
    step=ef.load_step09(root)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or read(cp)==cfg,'config drift');atomic(cp,cfg);records={};fails=collections.Counter()
        for f in (out/'records').glob('*.json'):
            z=read(f);t=tasks[f.stem];need(z['task']==t,'record task mismatch');verify(step,t,z['response']);records[f.stem]=z['response']
        for f in (out/'failures').glob('*.json'):
            z=read(f);k=z['task']['task_id'];need(tasks[k]==z['task'],'failure task mismatch');fails[k]+=1
        def pending():return [t for t in tasklist if t['task_id'] not in records and (a.kind=='all' or t['kind']==a.kind)]
        todo=pending();print(json.dumps(dict(status='FORMAL_A5_FINAL_COLLECT_PREFLIGHT_PASS',api_calls=0,remaining_selected=len(todo),remaining_all=len(tasks)-len(records),output=str(out)),indent=2),flush=True);new=0;stop=None
        if a.live:
            need(a.max_new_calls>0 and os.environ.get('MARL_API_KEY'),'live cap and key required')
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                for i in range(0,len(todo),a.workers):
                    batch=todo[i:i+min(a.workers,a.max_new_calls-new)]
                    if not batch:stop='max_new_calls';break
                    if any(fails[t['task_id']] and not a.retry_transport for t in batch):stop='previous_transport_failure';break
                    fs={ex.submit(request,step,out,t):t for t in batch};new+=len(fs)
                    for fut in as_completed(fs):
                        t=fs[fut];k=t['task_id'];z=fut.result()
                        if z['status'] in ('transport_error','model_mismatch'):
                            atomic(out/'failures'/f'{k}_{fails[k]}.json',dict(task=t,response=z));fails[k]+=1;stop=z['status']
                        else:verify(step,t,z);atomic(out/'records'/(k+'.json'),dict(task=t,response=z));records[k]=z
                    if new%100<a.workers or stop:print('PROGRESS',new,'/',len(todo),'stop',stop,flush=True)
                    if stop:break
                    if new>=a.max_new_calls and new<len(todo):stop='max_new_calls';break
        ledger=collections.defaultdict(collections.Counter)
        for k,z in records.items():
            t=tasks[k];c=ledger[t['dataset']+'/'+t['kind']];c[z['status']]+=1;c['recorded_calls']+=1;u=(z.get('usage') or {}).get('total_tokens');c['reported_tokens']+=u if type(u) is int else 0;c['missing_usage']+=int(type(u) is not int)
        complete=len(records)==len(tasks);rep=dict(status='FORMAL_A5_FINAL_COLLECT_COMPLETE' if complete else 'FORMAL_A5_FINAL_COLLECT_PARTIAL',complete_protocol=complete,api_calls_this_run=new,stop_reason=stop,remaining_all=len(tasks)-len(records),remaining_by_kind={k:sum(t['kind']==k and t['task_id'] not in records for t in tasklist) for k in KINDS},historical_failures=sum(fails.values()),ledger={k:dict(v) for k,v in ledger.items()},config=cfg,notes=['Offline acquisition outside simulated per-question budgets; actual usage checked afterwards, NOT certified live hard budget.','All original trajectories fixed; no reranking or new answer reservation during original decisions.','Forced-answer path metrics count excluded/infeasible/invalid paths as zero, report valid counts; no invented answer.','Independent sufficiency is automatic silver, not human gold. Unknown/invalid masked.','No test/training; gold only used after all planned requests terminate.'])
        if complete:rep['results']=evaluate(root,r,records,tasks,paths,snaps,out)
        atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k not in ('config','results')},indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)

def selftest():
    t=dict(kind='forced_answer',payload=dict(visible_evidence=[{'unit_id':'u1'}]));assert parse(t,'{"answer":"Paris","support_ids":["u1"]}')['answer']=='Paris'
    for raw in ('{"answer":"unknown","support_ids":[]}','{"answer":"x","support_ids":["u2"]}'):
        try:parse(t,raw)
        except ValueError:pass
        else:raise AssertionError('invalid answer accepted')
    t['kind']='sufficiency';assert parse(t,'{"sufficient":false,"support_ids":[],"missing_premises":["bridge"]}')['sufficient'] is False
    try:parse(t,'{"sufficient":true,"support_ids":[],"missing_premises":[]}')
    except ValueError:pass
    else:raise AssertionError('unsupported sufficiency')
    x=dict(forced_task_id='x',pre_answer_tokens=100,budget=1000,remaining_answer_budget=900);z=dict(status='ok',usage=dict(prompt_tokens=200,total_tokens=220));assert feasible(x,z)==('valid',320);x['remaining_answer_budget']=700;assert feasible(x,z)[0]=='budget_infeasible';assert feasible(x,None)[0]=='pending'
    print('FORMAL_A5_FINAL_COLLECT_SELFTEST_PASS')
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--root',type=Path,default=Path.cwd());q.add_argument('--preflight-report',type=Path);q.add_argument('--kind',choices=('all',)+KINDS,default='all');q.add_argument('--workers',type=int,default=4);q.add_argument('--live',action='store_true');q.add_argument('--max-new-calls',type=int,default=0);q.add_argument('--retry-transport',action='store_true');q.add_argument('--self-test',action='store_true');a=q.parse_args();need(1<=a.workers<=8,'workers 1..8');selftest() if a.self_test else main(a)
