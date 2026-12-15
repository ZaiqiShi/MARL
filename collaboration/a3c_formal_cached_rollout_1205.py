#!/usr/bin/env python3
'''A3-C cached fixed-round validation replay. No LLM, no fitting, no test.
Common complete-prediction groups are diagnostic only: unavailable branches
were excluded during A2 feature acquisition. Never rank a partial candidate set,
never invent a fallback, never use gold before all choices are frozen.
'''
import argparse, collections, json, math, random, re, statistics, tempfile, os
from pathlib import Path
import a3c_gold_replay_1205 as gr

SEEDS=(42,43,44); DS=('hotpotqa','musique'); AGENTS=('B','C','D'); GOOD=('ok','no_evidence')
FORMAL='advanced_v1/A0-D/formal_data_1205_v1/3f896f9b23512f58'
VAL='advanced_v1/A0-D/formal_val_collect_1205_v1/f864b40760276f6d/report.json'
A2='advanced_v1/A2-T/formal_fit_1205_v1'
MODES=('persistence','matrix17','matrix_aug','direct_aug','joint_no_match','joint_no_event','joint_no_share','joint_full')
POLICIES=('Random','Keyword','Persistence-F','Matrix17-F-adapted','MatrixAug-F','DirectAug-F','NoMatch-F','NoEvent-F','NoShare-F','V2','V3-Ind','V3-Joint')
SPECS={'Persistence-F':('persistence','F'),'Matrix17-F-adapted':('matrix17','F'),'MatrixAug-F':('matrix_aug','F'),'DirectAug-F':('direct_aug','F'),'NoMatch-F':('joint_no_match','F'),'NoEvent-F':('joint_no_event','F'),'NoShare-F':('joint_no_share','F'),'V2':('joint_full','F'),'V3-Ind':('joint_full','C_ind'),'V3-Joint':('joint_full','C')}
PAIRS=(('V3-Joint','V2'),('V3-Joint','V3-Ind'),('V3-Joint','MatrixAug-F'),('V3-Joint','Matrix17-F-adapted'),('V3-Joint','NoShare-F'),('V3-Joint','Random'),('V3-Joint','Keyword'))
need=gr.need; read=gr.read; sha=gr.sha; rows=gr.rows; digest=gr.digest

def atomic(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,t=tempfile.mkstemp(prefix='.partial_',dir=p.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
        os.replace(t,p)
    finally:
        if os.path.exists(t):os.unlink(t)

def expected(stage):return AGENTS if stage=='t0' else tuple(a for a in AGENTS if a!=stage[3:])
def child(stage,a):return 'R1_'+a if stage=='t0' else 'R2_'+stage[3:]+'_'+a
def parent(stage):
    need(re.fullmatch(r'R1_[BCD]|R2_[BCD]_[BCD]',stage),'bad stage '+stage)
    return 't0' if stage.startswith('R1') else 'R1_'+stage[3]
def get_group(raw,stage):
    if raw['status']!='attempted':return None,None
    owner=raw if stage=='t0' else next((b for b in raw['branches'] if b['agent_id']==stage[3:]),None)
    if owner is None:return None,None
    if stage!='t0' and (owner.get('feedback') or {}).get('status') not in GOOD:return None,None
    qr=owner.get('query_common');br=owner.get('branches' if stage=='t0' else 'paths',[])
    if not qr or qr.get('status')!='ok':return None,None
    need([x['agent_id'] for x in br]==list(expected(stage)),'candidate identity')
    return owner,{b['agent_id']:b for b in br}

def keyword(query,candidate):
    # Explicit title-only lexical baseline, not the original M0/Keyword implementation.
    ts=set(re.findall(r'\w+',query.casefold()));
    return max((len(ts&set(re.findall(r'\w+',d['title'].casefold())))/max(1,len(ts)) for d in candidate['documents']),default=0.)

def choose_group(raw,stage,preds,seed):
    owner,branches=get_group(raw,stage)
    if owner is None:return None,'unavailable_public_state_or_query'
    keys=[(raw['qid'],child(stage,a)) for a in expected(stage)]
    missing=[f'{m}:{k[1]}' for m in MODES for k in keys if k not in preds[m]]
    if missing:return None,'missing_candidate_prediction'
    # The entire group must be available before any choice; never inspect the
    # candidate's reply/answer or gold when calculating scores.
    ref=[preds['joint_full'][k] for k in keys];base=ref[0]
    for m in MODES:
        for k in keys:
            x=preds[m][k];need(x['agent']==k[1][-1] and x['before_snapshot_id']==base['before_snapshot_id'] and x['fact_order']==base['fact_order'] and x['prior_BMS']==base['prior_BMS'],'prediction state drift')
    obs=raw['initial_observation'] if stage=='t0' else owner['feedback']['observation_after'];need(list(obs['legal_agents'])==list(expected(stage)),'public legal set mismatch')
    cd={x['agent_id']:x for x in obs['candidates']};q=owner['query_common']['query'];scores={}
    for policy,(m,kind) in SPECS.items():
        v={}
        for a,k in zip(expected(stage),keys):
            x=preds[m][k];F=float(x['F']);need(0<=F<=1.000003 and abs(F-statistics.mean(y[2] for y in x['p_BMS']))<3e-6,'invalid F')
            C=float(x[kind]) if kind!='F' else 0.;need(0<=C<=1.000003,'invalid C');v[a]=F if kind=='F' else .5*(F+C)
        scores[policy]=v
    rng=random.Random(f'{seed}|{raw["qid"]}|{stage}|random');scores['Random']={a:rng.random() for a in expected(stage)}
    scores['Keyword']={a:keyword(q,cd[a]) for a in expected(stage)}
    return {'choices':{m:gr.pick(v) for m,v in scores.items()},'scores':scores},None

def replay(raw,groups,policy,rd):
    stage='t0';owner=raw;units=raw['initial_units'];answer=None;trace=[]
    for _ in range(rd):
        g=groups.get(stage);need(g is not None,'replay group missing');a=g['choices'][policy];need(a in expected(stage),'illegal selected agent')
        br=next(x for x in owner['branches' if stage=='t0' else 'paths'] if x['agent_id']==a);f=br.get('feedback');qr=owner['query_common'];link=br.get('query') or {}
        trace.append(a)
        if not f or f.get('status') not in GOOD:return dict(trace=trace,units=units,answer=None,status='feedback_'+(f or {}).get('status','missing'))
        need(link.get('query')==qr['query']==f['query'] and link.get('common_prompt_sha256')==qr['prompt_sha256'],'selected common query mismatch')
        obs=raw['initial_observation'] if stage=='t0' else owner['feedback']['observation_after'];need(f['observation_before']==obs,'selected feedback history mismatch')
        units=br['evidence_after'];answer=br.get('answer');stage=child(stage,a);owner=br
    status=(answer or {}).get('status','missing')
    if status=='ok':need(answer['input']['question']==raw['initial_observation']['question'] and answer['input']['visible_evidence']==[{k:u[k] for k in ('unit_id','title','text')} for u in units],'answer evidence mismatch')
    return dict(trace=trace,units=units,answer=answer if status=='ok' else None,status='complete' if status=='ok' else 'answer_'+status)

def score(r,raw,g,au,c):
    gu,ids,docs=gr.gold_units(g,au,c);s0,d0=gr.covered(raw['initial_units'],gu,ids,docs);ss,dd=gr.covered(r['units'],gu,ids,docs);need(s0<=ss and d0<=dd,'nonmonotonic evidence');ans=r['answer'];pred=ans['result']['answer'] if ans else None
    ref=[g['answer']]+g.get('answer_aliases',[]);em,f1=zip(*(gr.match(pred,x) for x in ref));return dict(qid=raw['qid'],Recall=len(ss)/len(gu),R0=len(s0)/len(gu),DocumentRecall=len(dd)/len(ids),EM=max(em),F1=max(f1),full_support=float(ss==set(gu)),full_support_correct=float(ss==set(gu))*max(em),completed=float(r['status']=='complete'),nonabstain=float(pred is not None),status=r['status'],trace=r['trace'])

def show(rep,path):
    print(rep['status'],'api_calls=0',flush=True)
    for ds,dd in rep['results'].items():
        print(ds,'missing_groups',dd['missing_groups_by_reason'])
        for rd in ('1','2'):
            r=dd[rd];print('R'+rd,'eligible',r['eligible_qids'],'/',r['fixed_qids'])
            for m,mm in r['metrics'].items():
                vals=[]
                for k in ('Recall','EM','F1','completed'):
                    x=mm[k];vals.append(k+'='+('NA' if x['mean'] is None else f'{x["mean"]:.6f}±{x["sample_std"]:.6f}'))
                print(m,' '.join(vals))
            for key in ('V3-Joint minus V2','V3-Joint minus V3-Ind','V3-Joint minus MatrixAug-F'):
                print(key,json.dumps(r['paired_bootstrap'][key],ensure_ascii=False))
    print('REPORT:',path,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--a2-report',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest();return
    root=a.root.resolve();rp=[root/a.a2_report] if a.a2_report else [p for p in sorted((root/A2).glob('*/report.json')) if read(p).get('status')=='FORMAL_A2_TRAIN_COMPLETE'];need(len(rp)==1,'expected one A2 report; use --a2-report');rp=rp[0];fit=read(rp);need(fit['status']=='FORMAL_A2_TRAIN_COMPLETE' and fit['config']['seeds']==list(SEEDS) and set(fit['config']['models'])==set(MODES),'A2 identity')
    vr=root/VAL;v=read(vr);need(v['complete'] and v['status']=='FORMAL_VAL_COLLECT_COMPLETE','validation collection incomplete');fdir=root/FORMAL;fr=read(fdir/'report.json');need(fr['summary']['status']=='FORMAL_DATA_FREEZE_PASS' and v['config']['formal_report_sha256']==sha(fdir/'report.json'),'formal cohort identity');hashes={str(x.relative_to(root)):sha(x) for x in (rp,vr,fdir/'report.json')}
    raw={}
    for i in v['checkpoint_index']:
        z=read(gr.checked(vr.parent/i['checkpoint'],i['sha256']));r=z['row'];need(r['qid']==i['qid']==z['qid'] and r['split']=='val' and r['dataset']==i['dataset'] and r['qid'] not in raw,'checkpoint identity');raw[r['qid']]=r
    need(collections.Counter(r['dataset'] for r in raw.values())=={d:200 for d in DS},'fixed cohort')
    pred={};identity=None
    for s in SEEDS:
        pred[s]={}
        for m in MODES:
            rel=f'{m}/seed_{s}/validation_predictions.jsonl';pp=gr.checked(rp.parent/rel,fit['output_sha256'][rel]);xx=gr.index(rows(pp),lambda r:(r['qid'],r['stage']));need(len(xx)==2916 and all(r['split']=='val' and r['qid'] in raw and r['dataset']==raw[r['qid']]['dataset'] for r in xx.values()),'prediction cohort')
            if identity is None:identity=set(xx)
            need(set(xx)==identity,'model/seed action mismatch');pred[s][m]=xx
    # Freeze score choices and missing coverage BEFORE opening gold.
    stages=('t0','R1_B','R1_C','R1_D');groups={};missing=[]
    for s in SEEDS:
        groups[s]={}
        for q,r in raw.items():
            gs={}
            for st in stages:
                g,reason=choose_group(r,st,pred[s],s)
                if g is None:
                    if s==SEEDS[0]:missing.append(dict(qid=q,dataset=r['dataset'],stage=st,reason=reason,missing_agents=[a for a in expected(st) if (q,child(st,a)) not in identity]))
                else:gs[st]=g
            groups[s][q]=gs
    cfg=dict(version='formal-a3c-cached-joint-replay-1205-v1',sources=hashes,script_sha256=sha(Path(__file__)),helper_sha256=sha(Path(gr.__file__)),seeds=list(SEEDS),policies=list(POLICIES),scope='diagnostic complete candidate groups, not full fixed cohort',tie='B/C/D fixed, historical tolerance',eta=0)
    out=root/'advanced_v1/A3-C/formal_cached_rollout_1205_v1'/digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():
        prior=read(out/'report.json');need(prior['config']==cfg,'prior config mismatch');[gr.checked(out/k,h) for k,h in prior['output_sha256'].items()];show(prior,out/'report.json');return
    atomic(out/'choices.json',groups);atomic(out/'missing_groups.json',missing)
    # Evaluation only; restricted to validation paths, no test files opened.
    result={};per={};
    for ds in DS:
        ids=sorted(q for q,r in raw.items() if r['dataset']==ds);gold=[]
        for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl'):
            gold.append(gr.index(rows(gr.checked(fdir/rel,fr['output_sha256'][rel])),lambda r:r['qid']))
        need(all(set(x)==set(ids) for x in gold),'gold cohort mismatch');result[ds]={};per[ds]={}
        for rd in (1,2):
            req=stages[:1] if rd==1 else stages;common=[q for q in ids if all(all(st in groups[s][q] for st in req) for s in SEEDS)]
            rr={s:{m:[score(replay(raw[q],groups[s][q],m,rd),raw[q],*(x[q] for x in gold)) for q in common] for m in POLICIES} for s in SEEDS}
            keys=('Recall','R0','DocumentRecall','EM','F1','full_support','full_support_correct','completed','nonabstain');agg={m:gr.stat([{k:gr.mean([x[k] for x in rr[s][m]]) for k in keys} for s in SEEDS]) for m in POLICIES};ci={a+' minus '+b:{k:gr.bootstrap(rr,a,b,k) for k in ('Recall','EM','F1')} for a,b in PAIRS}
            changes={a+' vs '+b:gr.stat([{'path_change_rate':gr.mean([float(x['trace']!=y['trace']) for x,y in zip(rr[s][a],rr[s][b])])} for s in SEEDS]) for a,b in PAIRS}
            result[ds][str(rd)]=dict(fixed_qids=200,eligible_qids=len(common),coverage=len(common)/200,excluded_qids=[q for q in ids if q not in common],metrics=agg,paired_bootstrap=ci,path_changes=changes);per[ds][str(rd)]=rr
        result[ds]['missing_groups_by_reason']=dict(collections.Counter(x['reason'] for x in missing if x['dataset']==ds))
    atomic(out/'per_qid.json',per);rep=dict(status='FORMAL_A3_CACHED_DIAGNOSTIC_COMPLETE',api_calls=0,config=cfg,results=result,output_sha256={n:sha(out/n) for n in ('choices.json','missing_groups.json','per_qid.json')},notes=['Only complete prediction groups; eligibility depends on cached path availability; not unbiased full-cohort A3.','All candidates scored before accessing chosen reply; all choices frozen before gold. Missing/failed candidates not silently ranked over.','Fixed rounds, eta=0. No fallback, V0, strict V1, static, semantic routing, iterative retrieval, forced answers or full online budget; no hard budget claim. Keyword is explicit query/title overlap diagnostic, not original baseline.','Source data, model weights and previous outputs unchanged.'])
    atomic(out/'report.json',rep);show(rep,out/'report.json')

def selftest():
    q='test';ob={'legal_agents':list(AGENTS),'candidates':[{'agent_id':a,'documents':[{'title':a}]} for a in AGENTS],'question':'Q'};raw={'qid':q,'status':'attempted','initial_observation':ob,'initial_units':[],'query_common':{'status':'ok','query':'B','prompt_sha256':'p'},'branches':[]}
    pred={m:{} for m in MODES}
    for i,a in enumerate(AGENTS):
        raw['branches'].append({'agent_id':a,'query':{'query':'B','common_prompt_sha256':'p'},'feedback':{'status':'ok','query':'B','observation_before':ob},'evidence_after':[],'answer':{'status':'ok','input':{'question':'Q','visible_evidence':[]},'result':{'answer':'a'}}})
        for m in MODES:pred[m][q,'R1_'+a]=dict(agent=a,before_snapshot_id='s',fact_order=['f'],prior_BMS=[[.2,.3,.5]],p_BMS=[[.1,.8-i*.2,.1+i*.2]],F=.1+i*.2,C=.9-i*.4,C_ind=.1+i*.2)
    g,e=choose_group(raw,'t0',pred,42);assert not e and g['choices']['V2']=='D' and g['choices']['V3-Joint']=='B' and g['choices']['Keyword']=='B';assert replay(raw,{'t0':g},'V2',1)['status']=='complete';del pred['matrix17'][q,'R1_B'];assert choose_group(raw,'t0',pred,42)==(None,'missing_candidate_prediction');assert parent('R2_B_C')=='R1_B';print('FORMAL_A3_CACHED_REPLAY_SELFTEST_PASS')
if __name__=='__main__':main()
