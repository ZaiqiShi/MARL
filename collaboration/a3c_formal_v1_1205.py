#!/usr/bin/env python3
'''Zero-API controlled V0/V1: original 24->16->9 M2-Matrix architecture,
common necessary facts, common public protocol and train-only normalization.
C-Dual OOF on the already frozen A1 folds; A1-U OOF reused unchanged.
Original known-row CE with unknown pairs masked; mentor optimizer/val Brier.
Full fixed 400-qid validation replay with exactly the previous fallback.
No test access, no modification to previous reports, no expanded data.
'''
import argparse, collections, copy, fcntl, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import a3c_formal_full_rollout_1205 as full
import a1u_formal_train_1205 as a1
import a2t_formal_action_features_1205 as fa

roll=full.roll;gr=full.gr;need=gr.need;read=gr.read;rows=gr.rows;sha=gr.sha;idx=fa.index;v2=fa.v2
SEEDS=roll.SEEDS;DS=roll.DS;B=a1.b;Z={'B':0,'M':1,'S':2,None:-1}
PREVIOUS='advanced_v1/A3-C/formal_full_rollout_1205_v1/63803abddf7e77ce/report.json'
NAMES=('V0-matched','V1');PAIRS=(('V1','V0-matched'),('V2','V1'),('V3-Joint','V2'),('V3-Joint','V1'),('V0-matched','V0-original-frozen'))

class Matrix(nn.Module):
    def __init__(self,mean,scale):
        super().__init__();self.register_buffer('mean',mean.clone());self.register_buffer('scale',scale.clone());self.net=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,9))
    def forward(self,x,p):
        log=self.net((x-self.mean)/self.scale).reshape(-1,3,3).log_softmax(-1)
        return (p[:,None,:]@log.exp()).squeeze(1),log

def public24(plan,f,post,lex):
    p=plan['payload'];facts=p['facts'];ids=[z['fact_id'] for z in facts];need(ids==f['fact_order']==post['fact_order'],'fact order drift');need(all(plan[k]==f[k]==post[k] for k in ('qid','split','dataset')) and plan['before_snapshot_id']==f['snapshot_id']==post['snapshot_id'],'state identity')
    texts=f['lexical_node_texts'];need(len(texts)==len(ids)>0,'node text coverage');prior=np.asarray(post['p_BMS'],np.float32);need(prior.shape==(len(ids),3) and np.isfinite(prior).all() and (prior>=0).all() and np.max(abs(prior.sum(1)-1))<2e-6,'prior invalid')
    prod={s['slot_id']:s['producer_fact_ids'] for s in p['slots']};need(all(len(v)==1 and v[0] in ids for v in prod.values()),'single producer expected');ix={i:j for j,i in enumerate(ids)}
    parents={z['fact_id']:sorted({prod[s][0] for s in z['I']}) for z in facts};depth={}
    def dep(i,active):
        need(i not in active,'cycle in fact graph');ps=parents[i]
        if i not in depth:depth[i]=0 if not ps else 1+max(dep(j,active|{i}) for j in ps)
        return depth[i]
    base,gap=lex.compute(p,texts);titles=v2.titles(p);sim=(lex.w.transform(texts)@lex.w.transform(titles).T).toarray().max(1) if titles else np.zeros(len(ids))
    x=[]
    for j,i in enumerate(ids):
        ps=parents[i];pp=prior[[ix[k] for k in ps]].mean(0) if ps else np.zeros(3)
        x.append([*base,*prior[j],*pp,float(not ps),math.log1p(len(ps)),math.log1p(dep(i,set())),sim[j],*gap[j]])
    x=torch.tensor(np.asarray(x,np.float32));pr=torch.from_numpy(prior);need(x.shape==(len(ids),24) and bool(torch.isfinite(x).all()),'24d invalid');return x,pr

def targets(e,ids):
    fs=idx(e['policies']['primary_dev']['facts'],lambda z:z['id']);need(set(fs)==set(ids),'label fact order');pre=torch.tensor([Z[fs[i]['before_state']] for i in ids]);y=torch.tensor([Z[fs[i]['after_state']] for i in ids]);need(all(bool(y[j]>=0)==bool(fs[i]['after_state_ce_mask']) for j,i in enumerate(ids)),'target mask');return pre,y

def pack(plan,f,post,lex,event=None):
    x,p=public24(plan,f,post,lex);d=dict(qid=plan['qid'],dataset=plan['dataset'],stage=plan['stage'],x=x,p=p)
    if event is not None:
        need(all(plan[k]==event[k] for k in fa.IDENTITY),'event identity');d['pre'],d['y']=targets(event,f['fact_order'])
    return d

@torch.no_grad()
def metric(net,ds):
    out={}
    for name in (*DS,'all'):
        y=[];p=[];pair=0
        for d in ds:
            if name!='all' and d['dataset']!=name:continue
            v=d['y']>=0;pair+=int((v&(d['pre']>=0)).sum());z,_=net(d['x'],d['p']);y.extend(d['y'][v].tolist());p.extend(z[v].tolist())
        yy=np.array(y);pp=np.array(p).reshape(-1,3);need(len(y)>0,'no validation states '+name);out[name]=dict(n_states=len(y),known_pairs=pair,post_brier=float(((pp-np.eye(3)[yy])**2).sum(1).mean()),accuracy=float((pp.argmax(1)==yy).mean()))
    return out

def fit(tr,va,seed,epochs=100):
    xx=torch.cat([d['x'][(d['pre']>=0)&(d['y']>=0)] for d in tr]);need(len(xx)>0,'no paired train labels');mu=xx.mean(0);sd=xx.std(0,unbiased=False);sd=torch.where(sd<1e-6,torch.ones_like(sd),sd)
    torch.manual_seed(seed);net=Matrix(mu,sd);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);rng=random.Random(seed);groups=collections.defaultdict(list)
    for d in tr:
        m=(d['pre']>=0)&(d['y']>=0)
        if bool(m.any()):groups[d['qid']].append((d['x'][m],d['p'][m],d['pre'][m],d['y'][m]))
    qs=sorted(groups);best=None;bestv=math.inf;be=0;history=[]
    for ep in range(1,epochs+1):
        net.train();rng.shuffle(qs);losses=[]
        for start in range(0,len(qs),16):
            batch=[groups[q] for q in qs[start:start+16]];aa=[d for a in batch for d in a];x,p,pre,y=(torch.cat([d[i] for d in aa]) for i in range(4));_,log=net(x,p);ll=-log[torch.arange(len(y)),pre,y];w=torch.cat([torch.full((len(d[3]),),1/(len(batch)*len(a)*len(d[3]))) for a in batch for d in a]);loss=(ll*w).sum();need(bool(torch.isfinite(loss)),'nonfinite matrix loss');opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        net.eval();m=metric(net,va);v=m['all']['post_brier'];history.append(dict(epoch=ep,train_loss=float(np.mean(losses)),validation=m))
        if v<bestv:bestv=v;be=ep;best=copy.deepcopy(net.state_dict())
        if ep==1 or ep%10==0:print('MATRIX',seed,ep,v,flush=True)
        if ep-be>=10:break
    need(best is not None,'no fit');net.load_state_dict(best);net.eval();return net,dict(selected_epoch=be,history=history,metrics=metric(net,va),train_qids=len(qs),paired_train_nodes=len(xx))

def dual_oof(tr,folds,seed,out):
    result=[];qids={d['qid'] for d in tr};need(len(folds)==5,'fold count')
    for f in folds:
        j=f['fold'];hold=set(f['heldout_qids']);pool=set(f['fit_qids']);inner=set(f['inner_selection_qids']);inside=set(f['inner_fit_qids']);need(pool|hold==qids and not pool&hold and inner|inside==pool and not inner&inside,'fold identity')
        def run(tmp):
            a=[d for d in tr if d['qid'] in inside];b=[d for d in tr if d['qid'] in inner];p=[d for d in tr if d['qid'] in pool];h=[d for d in tr if d['qid'] in hold]
            _,note=a1.fit('cdual13',a,b,seed);net,ref=a1.fit('cdual13',p,[],seed,max_epochs=note['selected_epoch']);_,rr=B.evaluate(net,h,'cdual13',True)
            for r in rr:r.update(seed=seed,fold=j)
            a1.core.atomic(tmp/'pred.json',rr);a1.core.atomic(tmp/'history.json',dict(fold=f['fold'],heldout_qids=sorted(hold),fit_qids=sorted(pool),selected_epoch=note['selected_epoch']));torch.save(net.state_dict(),tmp/'model.pt')
        sub=out/f'fold_{j}';a1.save_run(sub,run);rr=read(sub/'pred.json');need({r['snapshot_id'] for r in rr}=={d['snapshot_id'] for d in tr if d['qid'] in hold} and all(r['seed']==seed and r['fold']==j and r['qid'] in hold for r in rr),'C-Dual OOF coverage');result.extend(rr);print('CDUAL OOF',seed,j,len(rr),flush=True)
    need(len(result)==len(tr) and len(idx(result,lambda r:r['snapshot_id']))==len(tr),'C-Dual OOF total');return result

def main(root):
    hashes={}
    def track(p,h=None):
        s=sha(p);need(h is None or h==s,'hash mismatch '+str(p));hashes[str(p.relative_to(root))]=s;return p
    def export(rp,r,name,isrows=True):
        p=track(rp.parent/name,r['output_sha256'][name]);return rows(p) if isrows else read(p)
    rp=track(root/PREVIOUS);rep=read(rp);need(rep['status']=='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE','previous incomplete');scores=export(rp,rep,'scores.json',False);track(rp.parent/'per_qid.json',rep['output_sha256']['per_qid.json'])
    ip=track(root/full.INPUT,rep['config']['sources'][full.INPUT]);ir=read(ip);need(ir['complete'],'public inputs incomplete');groups=idx(export(ip,ir,'decision_groups.json',False),lambda z:(z['qid'],z['stage']));vp=idx(export(ip,ir,'public_action_plans.jsonl'),lambda p:(p['qid'],p['stage']));need(len(groups)==1584 and len(vp)==2924,'public coverage')
    ar=track(root/full.AF,rep['config']['sources'][full.AF]);afr=read(ar);need(afr['status']=='FORMAL_A2_ACTION_FEATURES_COMPLETE','action source');plans=export(ar,afr,'public_action_plans.jsonl');need(len(plans)==6668,'action coverage');ep=track(root/fa.ER,afr['config']['source_sha256'][fa.ER]);er=read(ep);events=idx(export(ep,er,'offline_events.jsonl'),lambda e:(e['qid'],e['stage']));need(len(events)==6683,'events coverage')
    fp=track(root/fa.FR,afr['config']['source_sha256'][fa.FR]);fr=read(fp);features=idx([r for r in export(fp,fr,'online_features.jsonl') if r['status']=='feature_ready'],lambda r:r['snapshot_id']);need(len(features)==1985,'feature coverage')
    a1dir=root/fa.A1;fitrep=read(track(a1dir/'fit_report.json'));oofrep=read(track(a1dir/'oof_report.json'));need(fitrep['status']=='FORMAL_A1_TRAIN_COMPLETE' and oofrep['status']=='FORMAL_A1_TRAIN_ONLY_OOF_COMPLETE' and fitrep['config']==oofrep['config'],'A1 identity')
    tr,va,prov=a1.load(root,'primary_dev');hashes.update(prov['source_sha256']);need(len(tr)==1121 and len(va)==864,'A1 snapshot coverage')
    post={};folds={};dualval={}
    for seed in SEEDS:
        sub=a1dir/'oof'/f'seed_{seed}';man=read(track(sub/'done.json'));tt=rows(track(sub/'oof_predictions.jsonl',man['oof_predictions.jsonl']));folds[seed]=read(track(sub/'folds.json',man['folds.json']));hold={q:f['fold'] for f in folds[seed] for q in f['heldout_qids']};need(len(tt)==1121 and all(r['split']=='train' and r['seed']==seed and r['fold']==hold[r['qid']] for r in tt),'joint OOF identity')
        val={}
        for name in ('joint19','cdual13'):
            d=a1dir/name/f'seed_{seed}';m=read(track(d/'done.json'));val[name]=rows(track(d/'validation_predictions.jsonl',m['validation_predictions.jsonl']));need(len(val[name])==864 and all(r['split']=='val' for r in val[name]),'validation identity')
        post[seed]=idx(tt+val['joint19'],lambda r:r['snapshot_id']);dualval[seed]=val['cdual13'];need(set(post[seed])==set(features),'A1 coverage')
        for sid,r in post[seed].items():v2.posterior_identity(r,features[sid],seed)
    lex=v2.Lexical([p['payload'] for p in plans if p['split']=='train']);need(lex.provenance()==afr['config']['lexical'],'lexical provenance')
    vrp=track(root/roll.VAL,rep['config']['sources'][roll.VAL]);vr=read(vrp);raw={}
    for i in vr['checkpoint_index']:
        r=read(track(vrp.parent/i['checkpoint'],i['sha256']))['row'];need(r['qid']==i['qid'] and r['split']=='val' and r['qid'] not in raw,'raw identity');raw[r['qid']]=r
    need(collections.Counter(r['dataset'] for r in raw.values())=={d:200 for d in DS},'fixed cohort')
    cfg=dict(version='formal-v0v1-original-matrix24-1205-v1',sources=hashes,script_sha256=sha(Path(__file__)),helpers={Path(x.__file__).name:sha(Path(x.__file__)) for x in (a1,B,full,roll,fa,v2,gr)},seeds=list(SEEDS),optimizer='AdamW .001 wd .0001 batch16 qids patience10 max100',matrix='24-16-9 original architecture; known transition-row CE; train-only standardization; original per-action then qid weight',adaptation='necessary facts and producer-parent dependencies, current public resolved node text; empty catalog lexical zeros; same fallback as V2; old frozen V0 retained separately')
    out=root/'advanced_v1/A3-C/formal_v1_1205_v1'/gr.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);print('FORMAL_A3_V1_PREFLIGHT_PASS api_calls=0',out,flush=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or read(cp)==cfg,'config drift');roll.atomic(cp,cfg)
        if (out/'report.json').exists():
            r=read(out/'report.json');need(r['config']==cfg,'report identity');[gr.checked(out/k,v) for k,v in r['output_sha256'].items()];show(r,out/'report.json');return
        matrix_metrics={};newpaths={};newsc={}
        for seed in SEEDS:
            dual=idx(dual_oof(tr,folds[seed],seed,out/'cdual_oof'/f'seed_{seed}')+dualval[seed],lambda r:r['snapshot_id']);need(set(dual)==set(features),'dual feature coverage')
            for sid,r in dual.items():v2.posterior_identity(r,features[sid],seed)
            newsc[seed]=copy.deepcopy(scores[str(seed)]);matrix_metrics[seed]={}
            for name,pp in [('V0-matched',dual),('V1',post[seed])]:
                dd=[pack(p,features[p['before_snapshot_id']],pp[p['before_snapshot_id']],lex,events[p['qid'],p['stage']]) for p in plans];train=[d for d,p in zip(dd,plans) if p['split']=='train'];val=[d for d,p in zip(dd,plans) if p['split']=='val'];need(len(train)==3752 and len(val)==2916,'matrix fit coverage')
                def run(tmp):
                    net,h=fit(train,val,seed);torch.save(net.state_dict(),tmp/'model.pt');roll.atomic(tmp/'history.json',h)
                sub=out/name/f'seed_{seed}';a1.save_run(sub,run);w=torch.load(sub/'model.pt',map_location='cpu',weights_only=True);net=Matrix(w['mean'],w['scale']);net.load_state_dict(w);net.eval();matrix_metrics[seed][name]=read(sub/'history.json')['metrics']
                for (q,stage),g in groups.items():
                    ss=newsc[seed][q][stage];need(g['route']==ss['source_route'],'route identity');sid=g['snapshot_id']
                    if g['route']!='auto_released_candidate':
                        ss['scores'][name]=ss['scores']['V2'];ss['routes'][name]=ss['routes']['V2'];ss['reasons'][name]=ss['reasons'].get('V2','fallback_unavailable');continue
                    sc={}
                    for a in g['legal_agents']:
                        p=vp[q,roll.child(stage,a)];need(p['before_snapshot_id']==sid and p['payload']['query']==g['query'],'candidate drift');d=pack(p,features[sid],pp[sid],lex)
                        with torch.no_grad():z,T=net(d['x'],d['p']);need(torch.allclose(z.sum(1),torch.ones(len(z)),atol=3e-6),'matrix stochasticity');sc[a]=float(z[:,2].mean())
                    ss['scores'][name]=sc;ss['routes'][name]='joint_fact_matrix24'
                print('MATRIX COMPLETE',name,seed,matrix_metrics[seed][name],flush=True)
            newpaths[seed]={name:{rd:{q:full.replay(r,newsc[seed][q],name,rd) for q,r in raw.items()} for rd in (1,2)} for name in NAMES}
        roll.atomic(out/'scores.json',newsc);roll.atomic(out/'paths.json',{s:{p:{rd:{q:{k:x[k] for k in ('trace','status','routes','successful_rounds')} for q,x in qq.items()} for rd,qq in rr.items()} for p,rr in ps.items()} for s,ps in newpaths.items()})
        # Offline gold and prior outcome metrics opened only after choices are frozen.
        oldper=export(rp,rep,'per_qid.json',False)
        fdir=root/roll.FORMAL;frz=read(gr.checked(fdir/'report.json',vr['config']['formal_report_sha256']));result={};per={}
        for ds in DS:
            ids=sorted(q for q,r in raw.items() if r['dataset']==ds);gold=[idx(rows(gr.checked(fdir/rel,frz['output_sha256'][rel])),lambda z:z['qid']) for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl')];need(all(set(x)==set(ids) for x in gold),'gold cohort');result[ds]={};per[ds]={}
            for rd in (1,2):
                rr={s:copy.deepcopy(oldper[ds][str(rd)][str(s)]) for s in SEEDS}
                for s in SEEDS:
                    for name in NAMES:
                        rr[s][name]=[]
                        for q in ids:
                            x=newpaths[s][name][rd][q];z=roll.score(x,raw[q],*(g[q] for g in gold));z.update(routes=x['routes'],successful_rounds=x['successful_rounds'],fallback_used=float('C-Flat/M2-Matrix-original' in x['routes']));rr[s][name].append(z)
                keys=('Recall','EM','F1','completed','fallback_used','successful_rounds');agg={p:gr.stat([{k:gr.mean([x[k] for x in rr[s][p]]) for k in keys} for s in SEEDS]) for p in rr[42]};ci={a+' minus '+b:{k:gr.bootstrap(rr,a,b,k) for k in ('Recall','EM','F1')} for a,b in PAIRS};result[ds][str(rd)]=dict(fixed_qids=200,metrics=agg,paired_bootstrap=ci);per[ds][str(rd)]=rr
        roll.atomic(out/'per_qid.json',per);outputs={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='run.lock' and not any(x.startswith('.partial_') for x in p.relative_to(out).parts)};r=dict(status='FORMAL_A3_V1_FIXED_ROLLOUT_COMPLETE',api_calls=0,config=cfg,matrix_metrics=matrix_metrics,results=result,output_sha256=outputs,notes=['V0-matched is C-Dual refit on the same necessary facts with original M2-Matrix architecture; V0-original-frozen retained for historical comparison.','V1 uses A1-U OOF/full-train posterior and newly trained original 24d M2-Matrix, with current structured facts adapted to original parent feature definitions. Unknown pre/post pair masks, original row CE, shared mentor optimizer.','No changes to A1/A2 main weights, no new API or test; adaptive budget and remaining baselines not evaluated.']);roll.atomic(out/'report.json',r);show(r,out/'report.json')

def show(r,p):
    print(r['status'],'api_calls=0',flush=True)
    for ds in DS:
        for rd,z in r['results'][ds].items():
            print(ds,'R'+rd,'fixed',z['fixed_qids'])
            for name in ('V0-original-frozen','V0-matched','V1','V2','V3-Joint'):
                print(name,' '.join(f'{k}={z["metrics"][name][k]["mean"]:.6f}±{z["metrics"][name][k]["sample_std"]:.6f}' for k in ('Recall','EM','F1','completed')))
            for k,v in z['paired_bootstrap'].items():print(k,v)
    print('REPORT:',p,flush=True)

def selftest():
    p=dict(qid='q',dataset='hotpotqa',split='val',stage='R1_B',round=1,agent='B',before_snapshot_id='s',payload=dict(question='Who directed X?',query='X',candidate=dict(agent_id='B',documents=[dict(doc_id='d',title='X')]),facts=[dict(fact_id='f1',I=[],O=['e']),dict(fact_id='f2',I=['e'],O=[])],slots=[dict(slot_id='e',producer_fact_ids=['f1'])]));f=dict(qid='q',dataset='hotpotqa',split='val',snapshot_id='s',fact_order=['f1','f2'],lexical_node_texts=['X director','birthplace']);post=dict(f,p_BMS=[[.1,.2,.7],[.5,.3,.2]]);lex=v2.Lexical([p['payload']]);x,pr=public24(p,f,post,lex);assert x.shape==(2,24) and torch.allclose(x[1,15:18],pr[0]) and x[0,18]==1 and x[1,18]==0
    dd=[dict(qid=str(i),dataset=DS[i%2],x=x,p=pr,pre=torch.tensor([1,-1]),y=torch.tensor([2,1])) for i in range(6)];net,h=fit(dd,dd,42,epochs=2);assert h['paired_train_nodes']==6 and h['metrics']['all']['n_states']==12;z,t=net(x,pr);assert torch.allclose(z.sum(1),torch.ones(2)) and torch.allclose(t.exp().sum(2),torch.ones(2,3));print('FORMAL_A3_V1_MATRIX24_SELFTEST_PASS (synthetic, zero API)')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');a=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:selftest()
    else:main(a.root.resolve())
