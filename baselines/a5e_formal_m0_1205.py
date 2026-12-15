#!/usr/bin/env python3
'''Original M0-G and current-cohort matched M0-G, fixed and cached budget validation.
No API/test/main model training. Exact original 12 lexical features, 12-16-1
architecture, complete known-pair support-count delta target for matched refit.
Both score-only routing baselines use common query/answer and same replay rules as
Keyword. Historical and refitted versions are separate; no future reply in scores.
'''
import argparse, collections, copy, importlib, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import joblib
import a3c_formal_budget_replay_1205 as budget

full=budget.full; roll=budget.roll; gr=budget.gr; fa=budget.fa; v1=budget.v1
need=gr.need; read=gr.read; rows=gr.rows; sha=gr.sha
DS=roll.DS; SEEDS=roll.SEEDS; MODELS=('M0-G-original-frozen','M0-G-matched')
BR='advanced_v1/A3-C/formal_budget_replay_1205_v1/9fc0a9f9a3462024/report.json'

def base(lex,q,query,titles):
    # The first 12 features of original Lexical.node are graph-independent.
    # Dummy node supplies only the unused final 12 features, with no UQ calls.
    if not titles:return None
    a=dict(question=q,query=query,titles=titles,nodes=[dict(id='s1',question='',depends_on=[])])
    x=lex.node(a,{'s1':[0.,0.,1.]},{})[0,:12]
    need(x.shape==(12,) and np.isfinite(x).all(),'M0 feature invalid')
    return x.astype(np.float32)

def target(e,ids):
    pre,post=v1.targets(e,ids)
    if not bool(((pre>=0)&(post>=0)).all()):return None
    return float((post==2).sum()-(pre==2).sum())

class M0(nn.Module):
    def __init__(self,mu,sd):
        super().__init__();self.register_buffer('mu',mu.clone());self.register_buffer('sd',sd.clone());self.net=nn.Sequential(nn.Linear(12,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.net((x-self.mu)/self.sd).squeeze(-1)

def fit(tr,va,seed,epochs=100):
    need(tr and va and not {a['qid'] for a in tr}&{a['qid'] for a in va},'M0 train/val split')
    xx=torch.tensor(np.stack([a['x'] for a in tr]));mu=xx.mean(0);sd=xx.std(0,unbiased=False);sd=torch.where(sd<1e-6,torch.ones_like(sd),sd)
    torch.manual_seed(seed);net=M0(mu,sd);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);rng=random.Random(seed)
    def groups(aa):
        g=collections.defaultdict(list)
        for a in aa:g[a['qid']].append(a)
        return g
    g=groups(tr);vg=groups(va);qs=sorted(g)
    def tensor(batch):
        aa=[a for q in batch for a in q];x=torch.tensor(np.stack([a['x'] for a in aa]));y=torch.tensor([a['y'] for a in aa]);w=torch.tensor([1/(len(batch)*len(q)) for q in batch for _ in q]);return x,y,w
    vx,vy,vw=tensor(list(vg.values()));best=None;bv=math.inf;be=0;hist=[]
    for ep in range(1,epochs+1):
        rng.shuffle(qs);net.train()
        for start in range(0,len(qs),16):
            x,y,w=tensor([g[q] for q in qs[start:start+16]]);loss=((net(x)-y)**2*w).sum();need(bool(torch.isfinite(loss)),'M0 loss');opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():val=float(((net(vx)-vy)**2*vw).sum())
        hist.append(val)
        if val<bv:bv=val;be=ep;best=copy.deepcopy(net.state_dict())
        if ep-be>=10:break
    need(best is not None,'M0 empty fit');net.load_state_dict(best);net.eval();return net,dict(epoch=be,val_qid_weighted_mse=bv,history=hist,train_actions=len(tr),val_actions=len(va),train_qids=len(g),val_qids=len(vg))

def main(root):
    d=budget.load(root);hashes=d['hashes']
    def track(p,h=None):
        a=sha(p);need(h is None or a==h,'hash mismatch '+str(p));hashes[str(p.relative_to(root))]=a;return p
    def export(p,r,n,lines=False):
        f=track(p.parent/n,r['output_sha256'][n]);return rows(f) if lines else read(f)
    bp=track(root/BR);br=read(bp);need(br['status']=='FORMAL_A3_CACHED_BUDGET_REPLAY_COMPLETE','budget source');need(br['config']['sources']=={k:v for k,v in hashes.items() if k!=BR},'budget source drift')
    pp=track(root/v1.PREVIOUS);pr=read(pp);need(pr['status']=='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE','fixed source')
    ap=track(root/full.AF,pr['config']['sources'][full.AF]);ar=read(ap);need(ar['status']=='FORMAL_A2_ACTION_FEATURES_COMPLETE','action source');plans=export(ap,ar,'public_action_plans.jsonl',True);need(len(plans)==6668,'action coverage')
    ep=track(root/fa.ER,ar['config']['source_sha256'][fa.ER]);er=read(ep);events=gr.index(export(ep,er,'offline_events.jsonl',True),lambda e:(e['qid'],e['stage']))
    sys.path.insert(0,str(root));m=importlib.import_module('11_train_transition_models');op=track(root/full.old.OLD);o=read(op);oc=o['config'];need(op.parent.name==m.pilot.digest(oc)[:16] and oc['seeds']==list(SEEDS) and oc['base_features']==list(m.BASE),'original M0 source')
    for n,h in oc['code_sha256'].items():track(root/n,h)
    tq={q for f in oc['folds'] for q in f['held_qids']};need(not tq&set(d['raw']),'old training leakage')
    old={}
    for r in o['runs']:
        s=r['seed'];p=op.parent/f'seed{s}';need(r['config_sha256']==m.pilot.digest(oc),'old fit seed');w=read(track(p/'weights.json',r['artifacts_sha256']['weights.json']));pre=joblib.load(track(p/'preprocessors.joblib',r['artifacts_sha256']['preprocessors.joblib']));z=w['transition']['M0-G'];need(w['seed']==s and set(z['training_qids'])<=tq,'M0 weight provenance');net=m.Net('M0-G');net.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in z['state_dict'].items()});net.eval();lex=m.Lexical.__new__(m.Lexical);lex.w=pre['word_tfidf'];lex.c=pre['char_tfidf'];old[s]=(net,lex,pre['base_scaler'])
    need(set(old)==set(SEEDS),'old seed set')
    train_public=[dict(question=p['payload']['question'],query=p['payload']['query'],titles=[a['title'] for a in p['payload']['candidate']['documents']]) for p in plans if p['split']=='train'];lex=m.Lexical(train_public)
    dat={'train':[],'val':[]};excluded=collections.Counter()
    for p in plans:
        e=events[p['qid'],p['stage']];need(all(p[k]==e[k] for k in fa.IDENTITY),'event identity');x=p['payload'];ids=[z['fact_id'] for z in x['facts']];y=target(e,ids);v=base(lex,x['question'],x['query'],[z['title'] for z in x['candidate']['documents']]);sp=p['split'];need(sp in dat,'test access')
        if y is None or v is None:excluded[(sp,p['dataset'],'unknown_pair' if y is None else 'empty_titles')]+=1;continue
        dat[sp].append(dict(qid=p['qid'],dataset=p['dataset'],x=v,y=y))
    need(not {a['qid'] for a in dat['train']}&set(d['raw']) and {a['qid'] for a in dat['val']}<=set(d['raw']),'matched split')
    track(pp.parent/'per_qid.json',pr['output_sha256']['per_qid.json'])
    for b in budget.BUDGETS:
        n=f'per_qid_{b}.json';track(bp.parent/n,br['output_sha256'][n])
    cfg=dict(version='formal-m0-1205-v1',sources=hashes,script_sha256=sha(Path(__file__)),seeds=list(SEEDS),optimizer='AdamW .001 wd .0001 batch16 qids patience10 max100; val qid-weighted MSE',target='sum post S minus sum pre S; all facts known before/after',routing='rank only; no value-based stop; empty candidate catalog makes entire group unavailable',budget='same locked validation eta/tau; M0 plain baseline like Keyword')
    out=root/'advanced_v1/A5-E/formal_m0_1205_v1'/gr.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);print('FORMAL_A5_M0_PREFLIGHT_PASS api_calls=0',flush=True)
    if (out/'report.json').exists():
        r=read(out/'report.json');need(r['config']==cfg,'report identity');[gr.checked(out/n,h) for n,h in r['output_sha256'].items()];show(r,out/'report.json');return
    fits={};ns={}
    for s in SEEDS:
        net,h=fit(dat['train'],dat['val'],s);fits[str(s)]=h;ns[s]=net;torch.save(net.state_dict(),out/f'm0_seed_{s}.pt');print('M0 FIT',s,h['epoch'],h['val_qid_weighted_mse'],flush=True)
    for (q,stage),g in d['groups'].items():
        raw=d['raw'][q];owner,branches=roll.get_group(raw,stage);need(owner is not None and owner['query_common']['query']==g['query'],'public query mismatch');obs=raw['initial_observation'] if stage=='t0' else owner['feedback']['observation_after'];cd={a['agent_id']:a for a in obs['candidates']};legal=g['legal_agents'];need(set(legal)==set(roll.expected(stage)),'legal candidate set')
        for s in SEEDS:
            ss=d['scores'][str(s)][q][stage];on,ol,os=old[s]
            for name in MODELS:
                sc={}
                for a in legal:
                    titles=[x['title'] for x in cd[a]['documents']];v=base(ol if name==MODELS[0] else lex,obs['question'],g['query'],titles)
                    if v is None:sc=None;break
                    with torch.no_grad():
                        if name==MODELS[0]:
                            x=torch.tensor(os.transform(v[None]).astype(np.float32))[None];val=on(x,torch.zeros(1,1,3),torch.ones(1,1,dtype=torch.bool))[0].item()
                        else:val=ns[s](torch.tensor(v[None])).item()
                    need(math.isfinite(val),'M0 score');sc[a]=val
                ss['scores'][name]=sc;ss['routes'][name]='public_baseline';ss['reasons'][name]='empty_candidate_catalog'
    roll.atomic(out/'scores.json',d['scores']);fixed={s:{p:{rd:{q:full.replay(r,d['scores'][str(s)][q],p,rd) for q,r in d['raw'].items()} for rd in (1,2)} for p in MODELS} for s in SEEDS}
    # Freeze all policy choices before reading offline gold. Budget paths are
    # selected using only current public scores and the prior budget protocol.
    budget.PLAIN=set(budget.PLAIN)|set(MODELS);bpaths={}
    for b in budget.BUDGETS:
        z=br['results'][str(b)];bpaths[b]={s:{p:{q:budget.replay(d,q,s,p,b,z['eta'],z['tau']) for q in d['raw']} for p in MODELS} for s in SEEDS}
    ids={ds:sorted(q for q,r in d['raw'].items() if r['dataset']==ds) for ds in DS};gold={}
    for ds in DS:
        gg=[gr.index(rows(gr.checked(d['freeze']/rel,d['fz']['output_sha256'][rel])),lambda r:r['qid']) for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl')];need(all(set(x)==set(ids[ds]) for x in gg),'gold cohort');gold.update({q:tuple(g[q] for g in gg) for q in ids[ds]})
    prior=export(pp,pr,'per_qid.json');results={'fixed':{},'budget':{}};per={'fixed':{},'budget':{}}
    def evalpaths(paths,oldper,isbudget):
        agg={};allper={}
        for ds in DS:
            rr={s:{p:oldper[ds][str(s)][p] for p in ('Keyword','V3-Joint')} for s in SEEDS}
            for s in SEEDS:
                for p in MODELS:
                    rr[s][p]=[]
                    for q in ids[ds]:
                        x=paths[s][p][q];z=roll.score(x,d['raw'][q],*gold[q]);z.update(successful_rounds=x['successful_rounds'])
                        if isbudget:z.update(tokens=x['tokens'],ledger_complete=float(x['ledger_complete']),stop_reason=x['stop_reason'])
                        rr[s][p].append(z)
            keys=('Recall','EM','F1','completed','successful_rounds')+ (('tokens','ledger_complete') if isbudget else ())
            agg[ds]=dict(fixed_qids=200,metrics={p:gr.stat([{k:gr.mean([a[k] for a in rr[s][p]]) for k in keys} for s in SEEDS]) for p in MODELS},paired_bootstrap={f'{a} minus {p}':{k:gr.bootstrap(rr,a,p,k) for k in ('Recall','EM','F1')} for a in ('V3-Joint','Keyword') for p in MODELS},status_counts={p:{s:dict(collections.Counter(x['status'] for x in rr[s][p])) for s in SEEDS} for p in MODELS});allper[ds]=rr
        return agg,allper
    for rd in (1,2):
        results['fixed'][str(rd)],per['fixed'][str(rd)]=evalpaths({s:{p:fixed[s][p][rd] for p in MODELS} for s in SEEDS},{ds:prior[ds][str(rd)] for ds in DS},False)
    for b in budget.BUDGETS:
        p=export(bp,br,f'per_qid_{b}.json');results['budget'][str(b)],per['budget'][str(b)]=evalpaths(bpaths[b],p,True)
    roll.atomic(out/'per_qid.json',per);r=dict(status='FORMAL_A5_M0_COMPLETE',api_calls=0,config=cfg,fit=fits,excluded_training_and_validation={'/'.join(k):v for k,v in excluded.items()},results=results,output_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='report.json'},notes=['M0-G frozen original and matched refit are separate. Matched uses same 250 train pool, complete known fact pairs only, original 12 features and original MSE target.','No UQ state features or candidate semantic checks in M0. Shared original decomposition/query/feedback/answer costs counted as for Keyword.','Fixed results retain all 400 questions; budget replay uses cached prompt+cap gate, not certified live hard budget. M0 is a rank-only routing control; no C or nonpositive-gain stopping.','No independent test, LLM semantic routing, or same-permission iterative retrieval implemented by this script.']);roll.atomic(out/'report.json',r);show(r,out/'report.json')

def show(r,path):
    for typ,dd in r['results'].items():
        for k,ds in dd.items():
            for name,a in ds.items():
                for p,m in a['metrics'].items():print(typ,k,name,p,' '.join(f'{v}={x["mean"]:.5f}±{x["sample_std"]:.5f}' for v,x in m.items()),flush=True)
    print(r['status'],'api_calls=0\nREPORT:',path,flush=True)

def selftest():
    class Lex:
        def node(self,a,p,f):assert p=={'s1':[0.,0.,1.]} and a['nodes'][0]['question']=='';return np.arange(24,dtype=np.float32)[None]
    assert np.array_equal(base(Lex(),'q','query',['title']),np.arange(12)) and base(Lex(),'q','query',[]) is None
    e={'policies':{'primary_dev':{'facts':[{'id':'f','before_state':'B','after_state':'S','after_state_ce_mask':True}]}}};assert target(e,['f'])==1.;e['policies']['primary_dev']['facts'][0]['before_state']=None;assert target(e,['f']) is None
    tr=[dict(qid='tr'+str(i),x=np.ones(12,dtype=np.float32)*i,y=float(i%2)) for i in range(20)];va=[dict(qid='val',x=np.ones(12,dtype=np.float32),y=1.)];net,h=fit(tr,va,42,epochs=3);assert h['train_qids']==20 and torch.isfinite(net(torch.ones(1,12))).all();print('FORMAL_A5_M0_SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:selftest()
    else:main(a.root.resolve())
