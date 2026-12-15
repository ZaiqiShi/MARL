#!/usr/bin/env python3
'''Formal-development A2-T fit: train250/val200, pooled train, separate evaluation.
Offline only. Exact replay of frozen public action exports, same reference masks.
Eight modes, including an A2-only independent-slot-copy coupling ablation.
'''
import argparse, collections, fcntl, json, time
from pathlib import Path
import numpy as np
import torch
import a2t_batch_train_1205 as b
import a2t_formal_action_features_1205 as formal
import a1u_formal_train_1205 as a1formal

core=b.core; v2=b.v2; ef=b.ef; need=core.need
REPORT='advanced_v1/A2-T/formal_action_features_1205_v1/7b004fbb825feed0/report.json'
VERSION='formal-a2t-train-1205-v1'
MODELS=(*b.MODELS,'joint_no_share')
SEEDS=b.SEEDS; DS=b.DS; GROUPS=b.GROUPS
old_predict=b.predict; old_predict_rows=b.predict_rows

def predict(net,d,name,full=False):
    if name!='joint_no_share':return old_predict(net,d,name,full)
    # Independent per-fact replicas of the current/post binding variables,
    # including ancestor closure, with identical marginal inputs and tied heads.
    # Summing the shared kernel over all unrelated slots gives exactly each
    # replica's local marginal and its 3x3 transition. Reuse these marginal
    # computations, not the shared joint-chain probability. The replicas have
    # independent cross-fact coupling. Original binding supervision counted once.
    z=old_predict(net,d,'joint_full',full)
    z['C']=z['C_ind']
    return z

def predict_rows(net,va,name):
    rows=old_predict_rows(net,va,name)
    if name=='joint_no_share':
        for r in rows:
            r['joint_kind']='independent_fact_copy_event_joint'
            r['chain_kind']='independent_product'
            r.pop('post_q',None) # no common graph-wide random variable in this ablation
    return rows

# Keep the existing optimizer, losses, full inference checks and reference metrics.
b.MODELS=MODELS;b.predict=predict;b.predict_rows=predict_rows

def load(root):
    rp=root/REPORT;rep=core.read(rp);cfg=rep['config'];out=rp.parent
    need(rep['status']=='FORMAL_A2_ACTION_FEATURES_COMPLETE' and rep['complete'] and rep['pending_actions']==0,'action acquisition incomplete')
    need(out.name==core.digest(cfg)[:16] and core.read(out/'config.json')==cfg,'action config identity')
    v2.validate_hashes(root,cfg['source_sha256']);v2.validate_hashes(out,rep['output_sha256'])
    # Rebuild exact plans, train-only lexical fit, OOF and val posteriors using
    # the same approved source loader. It does not create clients or call APIs.
    cfg2,plans,excluded,features,post,bg,reuse=formal.load(root)
    need(cfg2==cfg,'frozen feature configuration replay mismatch')
    need(core.rows(out/'public_action_plans.jsonl')==plans and core.rows(out/'excluded_actions.jsonl')==excluded,'plan replay mismatch')
    ix=formal.index(plans,v2.key);need(len(ix)==6668 and len(excluded)==15,'action cohort')
    records={};recordhash={}
    for p in sorted((out/'actions').glob('*.json')):
        i=p.stem;need(i in ix,'unexpected action cache');r=core.read(p);formal.verify_record(r,ix[i]);need(formal.terminal(r),'nonterminal action')
        if i in reuse:need(r==reuse[i],'history reuse changed')
        records[i]=r;recordhash[i]=core.sha(p)
    need(set(records)==set(ix),'action cache missing')
    er=root/formal.ER;erep=core.read(er);ep=er.parent/'offline_events.jsonl';need(core.sha(ep)==erep['output_sha256']['offline_events.jsonl'],'event export hash')
    events=formal.index(core.rows(ep),b.groupkey);need(len(events)==6683,'event cohort')
    data={};sources={**cfg['source_sha256'],REPORT:core.sha(rp),str(ep.relative_to(root)):core.sha(ep)}
    for rel,sha in rep['output_sha256'].items():sources[str((out/rel).relative_to(root))]=sha
    expected={('train','hotpotqa'):1891,('train','musique'):1861,('val','hotpotqa'):1525,('val','musique'):1391}
    for seed in SEEDS:
        path=out/f'seed_{seed}'/'online_action_features.jsonl';rows=formal.index(core.rows(path),lambda r:r['action_id']);need(set(rows)==set(ix),'seed feature coverage')
        dd=[]
        for p in plans:
            i=v2.key(p);r=rows[i];sid=p['before_snapshot_id'];rec=records[i]
            need(r['seed']==seed and r['public_match_status']==rec['call']['status'],'seed/cache identity')
            re=v2.vectors(p,features[sid],post[seed][sid],bg[i],rec['checks']);need(all(r[k]==v for k,v in re.items()),'feature export replay mismatch '+i)
            dd.append(b.convert(p,r,post[seed][sid],events[b.groupkey(p)]))
        need(collections.Counter((d['split'],d['dataset']) for d in dd)==expected,'split coverage')
        need(not {d['qid'] for d in dd if d['split']=='train'} & {d['qid'] for d in dd if d['split']=='val'},'qid leakage')
        data[seed]=dd
    cov=b.coverage(data[42]);need(all(b.coverage(data[s])==cov for s in SEEDS),'seed mask mismatch')
    v2.validate_hashes(root,sources)
    return data,cov,rep['summary'],sources,core.digest(recordhash)

def summarize_extra(data,rows):
    # Reference conditional binary event P/R with frozen .5 threshold, no label
    # used in inference. Predicted added supports vs true support-acquired count.
    idx={d['action_id']:d for d in data}; bb=[];ff=[];counts=[];rankgroups=collections.defaultdict(list)
    for r in rows:
        d=idx[r['action_id']];pol=d['policy'];fs={x['id']:x for x in pol['facts']};bs={x['id']:x for x in pol['bindings']};j=np.asarray(r['joint'])
        if 'tau' in r:
            for k,i in enumerate(d['bs']):
                x=bs[i]
                if x['binding_event_bce_mask']:bb.append((x['after'],r['tau'][k][x['before']][x['parent_after_ready']]))
            for k,i in enumerate(d['ids']):
                x=fs[i]
                if x['support_event_bce_mask']:ff.append((x['after_support'],r['g' if x['before_support']==0 else 'keep'][k]))
        # Marginal expected newly-supported facts, not necessarily gold evidence.
        # B/M both mean f=0 under the schema invariant. Full-pair labels only.
        if all(fs[i]['before_support'] in (0,1) and fs[i]['after_support'] in (0,1) and fs[i]['state_event'] is not None for i in d['ids']):
            y=sum(fs[i]['before_support']==0 and fs[i]['after_support']==1 for i in d['ids'])
            p=float(j[:,:2,2].sum());counts.append((y,p))
            rankgroups[(d['qid'],d['before_snapshot_id'],d['round'],d['stage'].rsplit('_',1)[0])].append((d['agent'],y,p))
    def binary(rr):
        if not rr:return None
        y,p=np.asarray(rr).T;z=p>=.5;tp=int(((y==1)&z).sum());pp=int(z.sum());pos=int(y.sum());return dict(n=len(y),positives=pos,predicted=pp,precision=tp/pp if pp else None,recall=tp/pos if pos else None,f1=2*tp/(pp+pos) if pp+pos else 0.)
    complete_groups=[rr for key,rr in rankgroups.items() if len({r[0] for r in rr})==len(rr)==(3 if key[2]==1 else 2)]
    informative=[rr for rr in complete_groups if len({r[1] for r in rr})>1]
    hits=[int(sorted(rr,key=lambda r:(-r[2],r[0]))[0][1]==max(r[1] for r in rr)) for rr in informative]
    return dict(binding_event_threshold_0_5=binary(bb),support_event_threshold_0_5=binary(ff),added_support=dict(n=len(counts),mae=float(np.abs(np.asarray(counts)[:,0]-np.asarray(counts)[:,1]).mean()) if counts else None,reference='automatic silver fact support acquisition, fully paired fact masks'),ranking=dict(complete_candidate_groups=len(complete_groups),informative_candidate_groups=len(hits),top1_hit=float(np.mean(hits)) if hits else None,scope='complete available supervised candidate groups; diagnostic silver support acquisition, not closed-loop'))

def extra_aggregate(runs):
    keys=('binding_event_threshold_0_5.precision','binding_event_threshold_0_5.recall','binding_event_threshold_0_5.f1','support_event_threshold_0_5.precision','support_event_threshold_0_5.recall','support_event_threshold_0_5.f1','added_support.mae','ranking.top1_hit')
    result={}
    for ds in GROUPS:
        result[ds]={}
        for name in MODELS:
            m={}
            for key in keys:
                vals=[]
                for r in runs:
                    if r['model']!=name:continue
                    v=r['metrics'][ds]['extra']
                    for k in key.split('.'):
                        v=v.get(k) if isinstance(v,dict) else None
                    vals.append(v)
                good=[x for x in vals if x is not None];m[key]=dict(mean=float(np.mean(good)) if good else None,sample_std=float(np.std(good,ddof=1)) if len(good)>1 else None,seeds=vals)
            result[ds][name]=m
    return result

def selftest():
    b.self_test()
    # Independent ancestor-closure replicas: explicitly project prior q, select
    # the relevant conditional r, and run the local kernel. Verify the exact
    # equivalence of the optimized marginal computation to independent copies.
    for k in (0,1,2,6):
        torch.manual_seed(42+k);n=k+1;I=torch.zeros(n,k,dtype=torch.bool);J=I.clone();Pa=torch.zeros(k,k,dtype=torch.bool)
        for j in range(k):I[j+1,j]=True;J[j,j]=J[j+1,j]=True
        for j in range(1,k):Pa[j,j-1]=True
        o=core.infer(torch.rand(k,2),torch.rand(n),I,J,Pa);tau=torch.rand(k,2,2);g=torch.rand(n);keep=torch.rand(n);shared=b.a2.infer(o,tau,g,keep,I,J,Pa);ps=[];js=[]
        for i in range(n):
            ancestors=set(torch.where(J[i])[0].tolist())
            for j in range(k-1,-1,-1):
                if j in ancestors:ancestors.update(torch.where(Pa[j])[0].tolist())
            ix=torch.tensor(sorted(ancestors),dtype=torch.long);bi=o['b'][:,ix];local=core.configurations(len(ix),o['q']);q=[];r=[]
            for c in local:
                match=(bi==c).all(-1);q.append(o['q'][match].sum());vals=o['r'][match,i];need(torch.allclose(vals,vals[0].expand_as(vals),atol=1e-7),'conditional support projection');r.append(vals[0])
            oo=dict(b=local,q=torch.stack(q),r=torch.stack(r)[:,None]);z=b.a2.infer(oo,tau[ix],g[i:i+1],keep[i:i+1],I[i:i+1,ix],J[i:i+1,ix],Pa[ix][:,ix]);ps.append(z['p'][0]);js.append(z['joint'][0])
        p=torch.stack(ps);j=torch.stack(js);need(torch.allclose(p,shared['p'],atol=2e-6) and torch.allclose(j,shared['joint'],atol=2e-6) and torch.allclose(p[:,2].prod(),shared['C_ind'],atol=2e-6),'local replica equivalence')
    print('FORMAL_A2_LOCAL_COPY_EQUIVALENCE_PASS (synthetic, zero API)')
    # Exercise the exact saved feature/event-to-trainer interface for K=0/1,
    # and all prediction/metric export paths with partial labels.
    for k in (0,1):
        n=2;I=torch.zeros(n,k,dtype=torch.bool);J=I.clone();Pa=torch.zeros(k,k,dtype=torch.bool)
        if k:I[1,0]=True;J[:,0]=True
        o=core.infer(torch.full((k,2),.4),torch.full((n,),.6),I,J,Pa);ids=['f1','f2'];bs=['e1'] if k else []
        p=dict(qid='q',split='val',dataset='hotpotqa',stage='R1_B',round=1,agent='B',before_snapshot_id='s',payload=dict(facts=[dict(fact_id=i,I=[e for j,e in enumerate(bs) if I[t,j]],J=[e for j,e in enumerate(bs) if J[t,j]]) for t,i in enumerate(ids)],bridge_slot_ids=bs,slots=[dict(slot_id=e,parent_slot_ids=[]) for e in bs]))
        u=torch.rand(n,19);v=torch.rand(k,19);x=torch.rand(n,17);x[:,12:15]=o['p'];ws,wf=b.a2.action_vectors(u,v,x,torch.zeros(n,4),torch.zeros(k,2),J)
        post=dict(qid='q',split='val',dataset='hotpotqa',snapshot_id='s',fact_order=ids,bridge_order=bs,feature_u=u.tolist(),feature_v=v.tolist(),b=o['b'].tolist(),q=o['q'].tolist(),r=o['r'].tolist(),p_BMS=o['p'].tolist(),C=float(o['C']))
        row=dict(**{t:p[t] for t in b.IDENTITY},action_id=v2.key(p),fact_order=ids,bridge_order=bs,w_slot=ws.tolist(),w_fact=wf.tolist(),x17=x.tolist())
        pol=dict(bindings=[dict(id=e,binding_event_bce_mask=1,before=0,after=1,parent_after_ready=1) for e in bs],facts=[dict(id=i,support_event_bce_mask=int(t==0),before_support=0 if t==0 else None,after_support=1,after_J_bound=1,after_state_ce_mask=1,after_state='S',before_state='M' if t==0 else 'B',state_event='M->S' if t==0 else 'B->S') for t,i in enumerate(ids)],after_chain_label=1)
        event=dict(**{t:p[t] for t in b.IDENTITY},after_snapshot_id='s2',same_evidence=False,policies={'primary_dev':pol})
        d=b.convert(p,row,post,event)
        for name in MODELS:
            net=b.make(name);rr=predict_rows(net,[d],name);mm,_=b.metrics([d],rr);ee=summarize_extra([d],rr);need(mm['n_states']==2 and ee['added_support']['n']==0,'unknown support should be masked')
            if name=='joint_no_share':need('post_q' not in rr[0] and rr[0]['C']==rr[0]['C_ind'],'independent export')
        # With complete support references, all models produce a valid support count metric.
        d['policy']['facts'][1]['before_support']=0
        rr=predict_rows(b.make('joint_full'),[d],'joint_full');need(summarize_extra([d],rr)['added_support']['n']==1,'known support count')
    print('FORMAL_A2_CONVERT_EXPORT_MASK_PASS (synthetic, zero API)')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if args.self_test:selftest();return
    root=args.root.resolve();data,cov,quality,sources,records_sha=load(root);print(json.dumps(dict(status='FORMAL_A2_TRAIN_PREFLIGHT_PASS',api_calls=0,coverage=cov,models=MODELS,seeds=SEEDS),indent=2),flush=True)
    if args.preflight_only:return
    cfg=dict(version=VERSION,source_sha256=sources,action_record_hashes_sha256=records_sha,script_sha256=core.sha(Path(__file__)),helpers={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (b,b.a2,core,b.a1,formal,v2,ef,a1formal)},policy='primary_dev',seeds=list(SEEDS),models=list(MODELS),lr=b.LR,wd=b.WD,batch_qids=b.BATCH,epochs=b.EPOCHS,patience=b.PATIENCE,torch=str(torch.__version__),numpy=np.__version__,device='cpu',threads=1,selection='pooled validation post-state Brier',training='pooled HotpotQA and MuSiQue; same actions and masks for all models',matrix='adapted 17/79 dims, marginal CE + known-row CE + independent chain BCE',no_share='A2-only independent per-fact copies of prior and posterior slot variables with ancestor closure, fixed shared A1 marginals and same action features; exact marginal computation reused; independent chain product; original binding supervision counted once',bootstrap='2000 qid pairs, mean same seeds, node-weighted Brier')
    out=root/'advanced_v1/A2-T/formal_fit_1205_v1'/core.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);t0=time.monotonic()
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or core.read(cp)==cfg,'run config mismatch');core.atomic(cp,cfg);core.atomic(out/'coverage.json',cov);core.atomic(out/'quality.json',quality);print('OUTPUT:',out,flush=True)
        if (out/'report.json').exists():
            rep=core.read(out/'report.json');need(rep['config']==cfg and rep['status']=='FORMAL_A2_TRAIN_COMPLETE','completed report mismatch');v2.validate_hashes(out,rep['output_sha256']);print(json.dumps(rep['headline'],indent=2),flush=True);print('REPORT:',out/'report.json',flush=True);return
        groups={};runs=[]
        for name in MODELS:
            for seed in SEEDS:
                dd=data[seed];tr=[d for d in dd if d['split']=='train'];va=[d for d in dd if d['split']=='val'];sub=out/name/f'seed_{seed}'
                def train(tmp):
                    net,h=b.fit(name,tr,va,seed);rows=predict_rows(net,va,name)
                    if net is not None:torch.save(net.state_dict(),tmp/'model.pt')
                    ef.atomic_lines(tmp/'validation_predictions.jsonl',rows);core.atomic(tmp/'history.json',h)
                    mm={}
                    for ds in GROUPS:
                        rr=b.subset(rows,ds);mm[ds]=b.metrics(va,rr)[0];mm[ds]['extra']=summarize_extra(va,rr)
                    core.atomic(tmp/'validation_metrics.json',mm)
                a1formal.save_run(sub,train);h=core.read(sub/'history.json');mm=core.read(sub/'validation_metrics.json');rows=core.rows(sub/'validation_predictions.jsonl')
                for ds in GROUPS:
                    rr=b.subset(rows,ds);m,g=b.metrics(va,rr);m['extra']=summarize_extra(va,rr);need(m==mm[ds],'metric replay mismatch');groups[ds,name,seed]=g
                runs.append(dict(model=name,seed=seed,parameters=h['parameters'],selected_epoch=h['selected_epoch'],metrics=mm));print('RESULT',name,seed,{ds:{k:mm[ds][k] for k in ('post_brier','macro_f1','changed_accuracy')} for ds in DS},flush=True)
        v2.validate_hashes(root,sources);agg=b.aggregate(runs);extra=extra_aggregate(runs);ci=b.bootstrap(groups,models=MODELS);headline=dict(status='FORMAL_A2_TRAIN_COMPLETE',api_calls=0,elapsed_seconds_this_run=time.monotonic()-t0,headline_by_dataset={ds:{m:{k:agg[ds][m][k] for k in ('post_brier','macro_f1','changed_accuracy','events.B->M.f1','events.M->S.f1','chain.brier','chain_ind.brier')} for m in MODELS} for ds in DS},paired_qid_bootstrap_by_dataset={ds:ci[ds] for ds in DS})
        outputs={str(p.relative_to(out)):core.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='run.lock' and not any(x.startswith('.partial_') for x in p.relative_to(out).parts)}
        core.atomic(out/'report.json',dict(status=headline['status'],config=cfg,headline=headline,aggregate_by_dataset=agg,extra_aggregate_by_dataset=extra,paired_qid_bootstrap_by_dataset=ci,runs=runs,output_sha256=outputs,notes=['Development validation, automatic silver, no test, no API.','Independent-slot-copy ablation isolates only A2 cross-fact probabilistic coupling under the fixed A1 posterior and identical action vectors; not an end-to-end no-sharing OOF model.','Original 24-dim matrix, strict V1, full online candidate and fallback, actual-feedback simple unlock rule, calibration and independent whole-question labels remain separate tasks.','All model weights and source caches immutable; no re-sampling.']));print(json.dumps(headline,indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)

if __name__=='__main__':main()
