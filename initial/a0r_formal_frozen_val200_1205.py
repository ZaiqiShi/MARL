#!/usr/bin/env python3
'''Evaluate historical frozen models on the exact formal validation 200+200.
No API, fitting, new data, test, or historical file mutation. Original graph
and scalers are retained for inference. Reference B/M/S is current independent
silver on unambiguously mapped necessary facts, never a new original-node label.
Fixed R1/R2 common-query replay (not a new live budget experiment).
'''
import argparse, collections, copy, importlib, json, math, re, sys
from pathlib import Path
import numpy as np
import torch
import joblib
import a3c_formal_full_rollout_1205 as full
import a3c_formal_complete_inputs_1205 as inp
import a5e_formal_calibration_1205 as c
import a5e_formal_baselines_1205 as b
import a5e_formal_final_preflight_1205 as pre
import a5e_formal_m0_1205 as m0
import a0d_prepare as prep
roll=full.roll;gr=full.gr;need=c.need;DS=c.DS;SEEDS=c.SEEDS
POLICIES=('M0-G-original-frozen','M1-original-frozen','M2-Direct-original-frozen','M2-Matrix-original-frozen','Matrix+unlock-original-frozen','Persistence-original-tie')
TRANS={'M1-original-frozen':'M1','M2-Direct-original-frozen':'M2','M2-Matrix-original-frozen':'M2-Matrix','Matrix+unlock-original-frozen':'M2-Matrix'}
LOCAL=('C-Flat-original-frozen','C-Dual-original-frozen','C-Flat-matched','C-Dual-matched','A1-Joint')
POST=('Persistence-original','M2-Direct-original-frozen','M2-Matrix-original-frozen','Persistence-matched','MatrixAug-matched','A2-Joint')

def local_map(label,orig_ids):
    # One-to-one subset only; no positional matching of changed graph IDs.
    f=label['payload']['facts'];n=collections.Counter(x['node_id'] for x in f)
    return {x['fact_id']:x['node_id'] for x in f if x['node_id'] in orig_ids and n[x['node_id']]==1}

def load_extra_features(snapshot,step,legacy,plan,shard):
    p=snapshot['payload'];nodes=p['graph']['nodes'] or []
    if not nodes:return None
    saved=[]
    if legacy:
        need(legacy['qid']==snapshot['qid'] and legacy['dataset']==snapshot['dataset'] and legacy['snapshot_id']==snapshot['snapshot_id'],'legacy identity')
        saved.extend((x,True) for k,x in legacy['calls'].items() if k.startswith('local_') and k.endswith('_0'))
    if shard is not None:
        need(plan is not None and shard['plan_sha256']==inp.h.digest(plan),'A1 shard identity')
        saved.extend((x,False) for k,x in shard['calls'].items() if k.startswith('local_'))
    draws={}
    for n in nodes:
        i=n['id'];payload=step.payload(snapshot,i)
        for z,leg in saved:
            if z.get('input')!=payload:continue
            if z.get('status')!='ok':continue
            x=inp.sr.parse_call('local_'+i,z,step.LOCAL,payload,step,legacy=leg)
            if x is not None:draws[i]=x;break
    if len(draws)!=len(nodes):return None
    base=step.feature_rows(p,draws)
    texts=[re.sub(r'\[\[(s\d+)\]\]',lambda m:draws[m[1]]['answer'] if m[1] in n['depends_on'] and draws[m[1]]['state']=='S' else ' ',n['question']) for n in nodes]
    return dict(qid=snapshot['qid'],dataset=snapshot['dataset'],split='val',snapshot_id=snapshot['snapshot_id'],status='ready',graph=p['graph'],base=[base[n['id']] for n in nodes],texts=texts,source='exact_cached_first_draws')

def predict_action(m,nets,lex,preproc,local,orig,question,query,titles,rd):
    out={}
    if titles:
        x=m0.base(lex,question,query,titles)
        t=torch.tensor(preproc['base_scaler'].transform(x[None]).astype(np.float32))[None]
        with torch.no_grad():g=nets['M0-G'](t,torch.zeros(1,1,3),torch.ones(1,1,dtype=torch.bool))[0].item()
        need(math.isfinite(g),'M0 finite');out['M0-G-original-frozen']=dict(G=g,score=g)
    if not orig or orig['status']!='ready':return out
    ids=[n['id'] for n in orig['graph']['nodes']];n=len(ids);need(n>0,'empty original graph')
    p=torch.tensor(local['C-Dual-original-frozen'],dtype=torch.float32);mask=torch.ones((1,n),dtype=torch.bool)
    out['Persistence-original-tie']=dict(G=0.,score=0.,post=p.tolist())
    if not titles:return out
    nodes=copy.deepcopy(orig['graph']['nodes'])
    for node,text in zip(nodes,orig['texts']):node['question']=text
    xx=lex.node(dict(question=question,query=query,titles=titles,nodes=nodes),dict(zip(ids,p.tolist())),{})
    need(xx.shape==(n,24) and np.isfinite(xx).all(),'original feature shape')
    x=torch.tensor(preproc['node_scaler'].transform(xx).astype(np.float32))[None]
    for name,key in TRANS.items():
        if name=='Matrix+unlock-original-frozen':continue
        with torch.no_grad():g,post,T,_=nets[key](x,p[None],mask)
        gg=float(g[0]);need(math.isfinite(gg),'gain nonfinite');z=dict(G=gg,score=gg)
        if post is not None:
            need(torch.allclose(post.sum(-1),torch.ones_like(post[...,0]),atol=2e-6,rtol=0),'post invalid');z['post']=post[0].tolist()
        if T is not None:
            need(torch.allclose(T.sum(-1),torch.ones_like(T[...,0]),atol=2e-6,rtol=0),'matrix invalid');D=float((p[:,0]*T[0,:,0,1]).sum());z['D']=D
        out[name]=z
    z=out['M2-Matrix-original-frozen'];out['Matrix+unlock-original-frozen']=dict(z,score=z['G']+(.5*z['D'] if rd==1 else 0.))
    return out

def compare_prob_rows(rr,methods):
    # rr: qid, true class, {method:[B,M,S]}; explicitly common mask.
    rr=[(q,y,p) for q,y,p in rr if all(k in p for k in methods)]
    res={k:b.scores([(q,y,p[k]) for q,y,p in rr]) for k in methods}
    return res,rr

def compact(r):
    return {k:r.get(k) for k in ('n','n_qids','brier','macro_f1','accuracy')}

def boot(rr,ours,other):
    return b.pair_ci([(q,y,p[ours]) for q,y,p in rr],[(q,y,p[other]) for q,y,p in rr])

def pooled_seed_ci(records,ours,other):
    # Each row in each seed has a fixed common-mask identity and target.
    rr=records[SEEDS[0]]
    # average per-seed paired squared error (not the Brier of mean posterior)
    sums=collections.defaultdict(lambda:[0.,0])
    for s in SEEDS:
        need([(q,y) for q,y,_ in records[s]]==[(q,y) for q,y,_ in rr],'seed mask drift')
        for q,y,p in records[s]:
            oh=np.eye(3)[y];sums[q][0]+=float(np.square(np.asarray(p[ours])-oh).sum()-np.square(np.asarray(p[other])-oh).sum());sums[q][1]+=1
    if not sums:return None
    d,n=np.asarray([sums[q] for q in sorted(sums)]).T;ix=np.random.default_rng(42).integers(0,len(d),(2000,len(d)));v=d[ix].sum(1)/n[ix].sum(1)
    return dict(delta=float(d.sum()/n.sum()),ci95=np.quantile(v,[.025,.975]).tolist(),n_qids=len(d),replicates=2000)

def main(root):
    sources={}
    def track(p,h=None):
        p=Path(p);a=c.sha(p);need(h is None or a==h,'source hash mismatch '+str(p));rel=str(p.relative_to(root));need(sources.setdefault(rel,a)==a,'source drift '+rel);return p
    def report(rel,status,h=None):
        p=track(root/rel,h);r=c.read(p);need(r['status']==status,'incomplete source '+rel);return p,r
    def exp(p,r,n,lines=False):
        f=track(p.parent/n,r['output_sha256'][n]);return c.rows(f) if lines else c.read(f)
    fp,fr=report(c.A3,'FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE');h=fr['config']['sources']
    vp,vr=report(roll.VAL,'FORMAL_VAL_COLLECT_COMPLETE',h[roll.VAL]);raw={}
    for i in vr['checkpoint_index']:
        z=c.read(track(vp.parent/i['checkpoint'],i['sha256']));r=z['row'];need(r['qid']==z['qid']==i['qid'] and r['split']=='val' and r['dataset']==i['dataset'] and r['qid'] not in raw,'val checkpoint');raw[r['qid']]=r
    need(collections.Counter(r['dataset'] for r in raw.values())=={d:200 for d in DS},'fixed 200 each')
    ip,ir=report(full.INPUT,'FORMAL_A3_PUBLIC_INPUTS_COMPLETE',h[full.INPUT]);groups=c.index(exp(ip,ir,'decision_groups.json'),lambda x:(x['qid'],x['stage']));orig=c.index(exp(ip,ir,'original_features.jsonl',True),lambda x:x['snapshot_id']);need(len(groups)==1584 and len(orig)==796,'public coverage')
    sp,sr=report(inp.VS,'FORMAL_VAL_SILVER_LABELS_COMPLETE',ir['config']['source_sha256'][inp.VS]);snap=c.index(exp(sp,sr,'snapshots.jsonl',True),lambda x:x['snapshot_id']);need(all(x['split']=='val' and x['qid'] in raw for x in snap.values()),'snapshot cohort')
    fep,fer=report(inp.fa.FR,'FORMAL_A1_FEATURES_COMPLETE',h[inp.fa.FR]);plans=c.index([x for x in exp(fep,fer,'feature_plans.jsonl',True) if x['split']=='val'],lambda x:x['snapshot_id']);step=inp.ef.load_step09(root);legacy,lh=inp.ef.legacy_jobs(root,step)
    for rel,hh in lh.items():track(root/rel,hh)
    # Rebuild only missing states using exact cached original prompt inputs.
    # Never borrow enhanced-graph features without exact original closure match.
    cov={d:collections.Counter() for d in DS};missing=[]
    for sid,z in sorted(snap.items()):
        ds=z['dataset'];cov[ds]['original_snapshots']+=1;old=orig.get(sid)
        if old and old['status']=='ready':
            need(old['qid']==z['qid'] and old['graph']==z['payload']['graph'],'original graph drift');cov[ds]['original_ready_decision_cache']+=1;continue
        if old is not None:
            # Existing terminal invalid records remain invalid; do not replace by alternate draw.
            cov[ds]['original_unavailable_existing']+=1;missing.append(dict(qid=z['qid'],dataset=ds,snapshot_id=sid,reason='existing_original_unavailable'));continue
        p=plans.get(sid);shard=c.read(track(fep.parent/'snapshots'/(sid+'.json'))) if p else None
        o=load_extra_features(z,step,legacy.get(sid),p,shard)
        if o is None:cov[ds]['original_unavailable_no_exact_cache']+=1;missing.append(dict(qid=z['qid'],dataset=ds,snapshot_id=sid,reason='no_complete_exact_original_draws'))
        else:orig[sid]=o;cov[ds]['original_ready_exact_reuse']+=1
    # Load original models and exact preprocessing; all weights remain immutable.
    def oldtrack(p,hh=None):
        rel=str(p.relative_to(root));need(rel in h,'old source not in full frozen replay '+rel);need(hh is None or hh==h[rel],'old source provenance');return track(p,h[rel])
    m,olds=full.old_models(root,oldtrack,raw);op=track(root/full.old.OLD,h[full.old.OLD]);rep=c.read(op);train={q for f in rep['config']['folds'] for q in f['held_qids']};need(not train&set(raw),'original train overlaps val')
    models={};local={};action={};scores={};old_scores=exp(fp,fr,'scores.json')
    mp,mr=report(pre.M0,'FORMAL_A5_M0_COMPLETE');m0scores=exp(mp,mr,'scores.json')
    for s in SEEDS:
        run=next(x for x in rep['runs'] if x['seed']==s);p=op.parent/f'seed{s}';w=c.read(oldtrack(p/'weights.json',run['artifacts_sha256']['weights.json']));pr=joblib.load(oldtrack(p/'preprocessors.joblib',run['artifacts_sha256']['preprocessors.joblib']));need(set(w['transition'])=={'M0-G','M1','M2','M2-Matrix'},'historical transition weight keys')
        nets={}
        for k,d in w['transition'].items():
            need(set(d['training_qids'])<=train and not set(d['training_qids'])&set(raw),'old transition provenance');net=m.Net(k);net.load_state_dict({n:torch.tensor(v,dtype=torch.float32) for n,v in d['state_dict'].items()},strict=True);net.eval();nets[k]=net
        lex=olds[s][2];local[s]={};action[s]={};scores[s]={q:{} for q in raw}
        for sid,o in orig.items():
            if o['status']!='ready':continue
            local[s][sid]={name:full.old.local_probs(w['local'],o['base'],kind,list(m.t.C)).tolist() for name,kind in zip(LOCAL[:2],('flat','dual'))}
        for (q,st),g in groups.items():
            owner,_=roll.get_group(raw[q],st);need(owner is not None and owner['query_common']['query']==g['query'],'group drift');obs=raw[q]['initial_observation'] if st=='t0' else owner['feedback']['observation_after'];cd={x['agent_id']:x for x in obs['candidates']};legal=g['legal_agents'];sid=g['snapshot_id'];o=orig[sid];rd=1 if st=='t0' else 2
            need(set(legal)==set(roll.expected(st)),'legal coverage');ss={};act={}
            for a in legal:
                z=predict_action(m,nets,lex,pr,local[s].get(sid),o,obs['question'],g['query'],[d['title'] for d in cd[a]['documents']],rd);key=(q,roll.child(st,a));action[s][key]=dict(qid=q,stage=key[1],dataset=raw[q]['dataset'],snapshot_id=sid,agent=a,pred=z);act[a]=z
            for name in POLICIES:ss[name]={a:act[a][name]['score'] for a in legal} if all(name in act[a] for a in legal) else None
            # Direct numerical regression checks against already completed full-cohort old M0/Matrix.
            v=old_scores[str(s)][q][st]['scores']['V0-original-frozen'];w0=m0scores[str(s)][q][st]['scores']['M0-G-original-frozen'];vnew=ss['M2-Matrix-original-frozen'];mnew=ss['M0-G-original-frozen']
            need((v is None)==(vnew is None) and (w0 is None)==(mnew is None),'old score coverage changed')
            if v is not None:need(all(abs(v[a]-vnew[a]/len(o['graph']['nodes']))<4e-6 for a in legal),'old Matrix score drift')
            if w0 is not None:need(all(abs(w0[a]-mnew[a])<4e-6 for a in legal),'old M0 score drift')
            # Use precisely the existing normalized Matrix score for tie and numeric consistency.
            ss['M2-Matrix-original-frozen']=v
            scores[s][q][st]=dict(scores=ss,routes={name:'frozen_original' for name in POLICIES},reasons={name:'original_features_or_catalog_unavailable' for name in POLICIES})
        print('FROZEN_INFERENCE_COMPLETE',s,'local',len(local[s]),'actions',len(action[s]),flush=True)
    cfg=dict(version='formal-original-frozen-val200-1205-v1',source_sha256=dict(sources),script_sha256=c.sha(Path(__file__)),seeds=list(SEEDS),scope='no API or training; fixed R1/R2 validation common query and original weights/scalers; matched necessary-fact silver labels only')
    out=root/'advanced_v1/A0-R/formal_frozen_val200_1205_v1'/c.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    paths={s:{p:{r:{q:full.replay(x,scores[s][q],p,r) for q,x in raw.items()} for r in (1,2)} for p in POLICIES} for s in SEEDS}
    c.atomic(out/'scores.json',scores);c.atomic(out/'paths.json',{s:{p:{rd:{q:{k:x[k] for k in ('trace','status','successful_rounds','routes')} for q,x in qq.items()} for rd,qq in r.items()} for p,r in pp.items()} for s,pp in paths.items()})
    c.atomic(out/'original_feature_coverage.json',dict(counts={d:dict(x) for d,x in cov.items()},missing=missing))
    # ONLY NOW read offline silver targets and gold answers. No re-ranking.
    labels=c.index(exp(sp,sr,'snapshot_labels.jsonl',True),lambda x:x['snapshot_id']);a2rels=[k for k in h if k.startswith(c.A2+'/') and k.endswith('/report.json')];need(len(a2rels)==1,'A2 identity');ap,ar=report(a2rels[0],'FORMAL_A2_TRAIN_COMPLETE',h[a2rels[0]])
    events=c.index([x for x in c.rows(track(root/c.EVENT,ar['config']['source_sha256'][c.EVENT])) if x['split']=='val'],lambda x:(x['qid'],x['stage']))
    fitp=track(root/c.A1/'fit_report.json',ar['config']['source_sha256'][c.A1+'/fit_report.json']);fit=c.read(fitp)
    al={};at={};node={d:{} for d in DS};post={d:{} for d in DS};gain={d:{} for d in DS};localrisk={d:{} for d in DS};pairs={d:{} for d in DS}
    bp,br=report(pre.BASE,'FORMAL_A5_BASELINE_RESUME_COMPLETE');bas=c.index(exp(bp,br,'predictions.json'),lambda x:x['snapshot_id'])
    for s in SEEDS:
        al[s]={};at[s]={}
        for k,name in zip(('cflat13','cdual13','joint19'),LOCAL[2:]):
            p=fitp.parent/k/f'seed_{s}';done=c.read(track(p/'done.json'));al[s][name]=c.index(c.rows(track(p/'validation_predictions.jsonl',done['validation_predictions.jsonl'])),lambda x:x['snapshot_id'])
        for k,name in zip(('persistence','matrix_aug','joint_full'),POST[3:]):at[s][name]=c.index(exp(ap,ar,f'{k}/seed_{s}/validation_predictions.jsonl',True),lambda x:(x['qid'],x['stage']))
        for d in DS:
            nr=[];initial_nr=[];rr=[];prr=[];grows=[]
            for sid,l in sorted(labels.items()):
                if l['dataset']!=d or sid not in local[s] or not all(sid in x for x in al[s].values()):continue
                o=orig[sid];ids=[x['id'] for x in o['graph']['nodes']];ix={x:i for i,x in enumerate(ids)};mapping=local_map(l,ids);ys={x['fact_id']:c.Z[x['state']] for x in l['policies']['primary_dev']['states']}
                for f,n in sorted(mapping.items()):
                    if ys[f]<0:continue
                    z={k:local[s][sid][k][ix[n]] for k in LOCAL[:2]}
                    for k in LOCAL[2:]:a=al[s][k][sid];need(a['qid']==l['qid'] and f in a['fact_order'],'A1 match');z[k]=a['p_BMS'][a['fact_order'].index(f)]
                    if sid in bas:
                        a=bas[sid];need(a['qid']==l['qid'] and f in a['fact_order'],'baseline match');z['B1']=a['B1'][a['fact_order'].index(f)]
                        if f in a['B5']:z['B5']=a['B5'][f]
                    nr.append((l['qid'],ys[f],z))
                    rawq=raw[l['qid']];initial_sid=prep.digest(dict(qid=l['qid'],graph_id=rawq['graph_id'],evidence_version_id=prep.digest(rawq['initial_units'])))
                    if sid==initial_sid:initial_nr.append((l['qid'],ys[f],z))
                # Whole chain comparisons require every necessary fact mapped, not a partial maximum.
                if set(mapping)!=set(ys) or l['policies']['primary_dev']['chain_label'] is None:continue
                cy=1-l['policies']['primary_dev']['chain_label'];z={k:max(1-local[s][sid][k][ix[n]][2] for n in mapping.values()) for k in LOCAL[:2]}
                for k in LOCAL[2:]:z[k]=max(1-p[2] for p in al[s][k][sid]['p_BMS'])
                z['A1-1-C']=1-al[s]['A1-Joint'][sid]['C'];rr.append((l['qid'],cy,z))
            for key,e in sorted(events.items()):
                if e['dataset']!=d or key not in action[s] or not all(key in x for x in at[s].values()):continue
                a=action[s][key];sid=a['snapshot_id'];need(sid==e['before_snapshot_id'],'action target snapshot drift');o=orig[sid];
                if o['status']!='ready' or not all(k in a['pred'] for k in (POLICIES[2],POLICIES[3],POLICIES[-1])):continue
                ids=[x['id'] for x in o['graph']['nodes']];ix={x:i for i,x in enumerate(ids)};mapping=local_map(labels[sid],ids);ys={x['id']:x for x in e['policies']['primary_dev']['facts']}
                for f,n in sorted(mapping.items()):
                    v=ys[f];y=c.Z[v['after_state']];before=c.Z[v['before_state']]
                    if y<0:continue
                    z={POST[0]:a['pred'][POLICIES[-1]]['post'][ix[n]],POST[1]:a['pred'][POLICIES[2]]['post'][ix[n]],POST[2]:a['pred'][POLICIES[3]]['post'][ix[n]]}
                    for k in POST[3:]:p=at[s][k][key];need(p['before_snapshot_id']==sid and f in p['fact_order'],'A2 match');z[k]=p['p_BMS'][p['fact_order'].index(f)]
                    prr.append((e['qid'],y,z,before))
                if set(mapping)==set(ys) and set(mapping.values())==set(ids) and all(v['before_state'] is not None and v['after_state'] is not None for v in ys.values()):
                    # Original total support-count gain is comparable ONLY if the full node sets coincide.
                    target=sum(v['after_state']=='S' for v in ys.values())-sum(v['before_state']=='S' for v in ys.values());grows.append((e['qid'],target,{k:v['G'] for k,v in a['pred'].items()}))
            mm,nr0=compare_prob_rows(nr,LOCAL);pm,pr0=compare_prob_rows([(q,y,z) for q,y,z,_ in prr],POST);node[d][s]=dict(common=mm,initial_common=compare_prob_rows(initial_nr,LOCAL)[0],common_B1_B5=compare_prob_rows(nr,(*LOCAL,'B1','B5'))[0]);post[d][s]=dict(common=pm,changed=compare_prob_rows([(q,y,z) for q,y,z,pre0 in prr if pre0>=0 and pre0!=y],POST)[0]);localrisk[d][s]={k:b.risk([(q,y,p[k]) for q,y,p in rr]) for k in (*LOCAL,'A1-1-C')}
            gain[d][s]={k:dict(n=len([1 for q,y,z in grows if k in z]),mae=gr.mean([abs(y-z[k]) for q,y,z in grows if k in z])) for k in POLICIES}
            pairs[d][s]=dict(node=nr0,post=pr0)
        print('FROZEN_SILVER_EVAL_COMPLETE',s,flush=True)
    # Gold fixed denominator, same answer protocol, same prior V3 path for paired comparisons.
    fzpath=track(root/roll.FORMAL/'report.json',vr['config']['formal_report_sha256']);fz=c.read(fzpath);prior=exp(fp,fr,'per_qid.json');oldm=exp(mp,mr,'per_qid.json');collab={};per={}
    for d in DS:
        qids=sorted(q for q,x in raw.items() if x['dataset']==d);gg=[]
        for rel in (f'data_processed/{d}/val/gold_offline_only.jsonl',f'environments/{d}/val/audit_offline_only.jsonl',f'data_processed/{d}/val/corpus_env_only.jsonl'):
            gg.append(c.index(c.rows(track(fzpath.parent/rel,fz['output_sha256'][rel])),lambda x:x['qid']))
        need(all(set(x)==set(qids) for x in gg),'gold cohort');collab[d]={};per[d]={}
        for rd in (1,2):
            rr={s:{k:[] for k in (*POLICIES,'V3-Joint')} for s in SEEDS}
            for s in SEEDS:
                rr[s]['V3-Joint']=prior[d][str(rd)][str(s)]['V3-Joint']
                for k in POLICIES:
                    for q in qids:
                        x=paths[s][k][rd][q];v=roll.score(x,raw[q],*(g[q] for g in gg));v['successful_rounds']=x['successful_rounds'];rr[s][k].append(v)
                    oldref=prior[d][str(rd)][str(s)]['V0-original-frozen'] if k==POLICIES[3] else oldm['fixed'][str(rd)][d][str(s)][POLICIES[0]] if k==POLICIES[0] else None
                    if oldref is not None:
                        a=c.index(rr[s][k],lambda x:x['qid']);bb=c.index(oldref,lambda x:x['qid']);need(a.keys()==bb.keys() and all(a[q]['trace']==bb[q]['trace'] and all(abs(a[q][t]-bb[q][t])<1e-7 for t in ('Recall','EM','F1')) for q in a),'old replay changed '+k)
            keys=('Recall','EM','F1','completed','successful_rounds','nonabstain');agg={k:gr.stat([{t:gr.mean([x[t] for x in rr[s][k]]) for t in keys} for s in SEEDS]) for k in (*POLICIES,'V3-Joint')}
            ci={k:{t:gr.bootstrap(rr,'V3-Joint',k,t) for t in ('Recall','EM','F1')} for k in POLICIES};collab[d][str(rd)]=dict(fixed_qids=200,metrics=agg,paired_V3_minus_original=ci,status_counts={k:{s:dict(collections.Counter(x['status'] for x in rr[s][k])) for s in SEEDS} for k in POLICIES});per[d][str(rd)]=rr
    def agg_stats(a):
        return {d:{k:{m:gr.stat([compact(a[d][s][k][m]) for s in SEEDS]) for m in a[d][SEEDS[0]][k]} for k in a[d][SEEDS[0]]} for d in DS}
    ci={d:{'A1-Joint minus '+k:pooled_seed_ci({s:pairs[d][s]['node'] for s in SEEDS},'A1-Joint',k) for k in LOCAL[:2]}|{'A2-Joint minus '+k:pooled_seed_ci({s:pairs[d][s]['post'] for s in SEEDS},'A2-Joint',k) for k in POST[:3]} for d in DS}
    exports={'local_metrics.json':dict(per_seed=node,aggregate=agg_stats(node),chain_risk=localrisk),'transition_metrics.json':dict(per_seed=post,aggregate=agg_stats(post),gain_mae_full_node_bijection=gain),'collaboration_metrics.json':collab,'per_qid.json':per,'paired_prediction_ci.json':ci,'existing_B1_B5_SE_metrics.json':dict(source=pre.BASE,coverage=br['coverage'],metrics=br['metrics']),'original_local_predictions.json':{s:{sid:dict(qid=orig[sid]['qid'],dataset=orig[sid]['dataset'],node_ids=[x['id'] for x in orig[sid]['graph']['nodes']],probabilities=z) for sid,z in local[s].items()} for s in SEEDS},'original_action_predictions.json':{s:list(action[s].values()) for s in SEEDS}}
    for n,z in exports.items():c.atomic(out/n,z)
    # Original score files may have used qid order different from current sorted order; comparisons above use IDs.
    need(all(c.sha(root/k)==v for k,v in sources.items()),'source changed during evaluation');result=dict(status='FORMAL_A0R_FROZEN_VAL200_COMPLETE',api_calls=0,training_runs=0,config=cfg,all_source_sha256=sources,fixed_qids={d:200 for d in DS},coverage={d:dict(x) for d,x in cov.items()},local=agg_stats(node),post=agg_stats(post),paired_prediction_ci=ci,collaboration=collab,output_sha256={n:c.sha(out/n) for n in (*exports,'scores.json','paths.json','original_feature_coverage.json')},notes=['Historical original weights and preprocessing only, common 200+200 validation replay, no independent test.','Node and successor metrics use common necessary-fact silver intersection mapped by original node ID, not original all-node annotation. Coverage/missing retained; no imputation.','Original node gain MAE only on exact full-node bijection with known pre/post.','Persistence candidate-independent zero-gain tie is a defined diagnostic; not a separate historical learned checkpoint. M0-G is original no-UQ lexical control; no independently verified historical w/o UQ checkpoint available.','Existing B1/B5/SE metrics copied with original coverage, not repeated sampling.','Matrix+unlock uses historical lambda=.5 first round and 0 second round; not joint V3.','Fixed rounds only; existing M0/Matrix budget reports remain unchanged.'])
    c.atomic(out/'report.json',result)
    for d in DS:
        print('LOCAL',d,json.dumps(result['local'][d]['common'],ensure_ascii=False));print('POST',d,json.dumps(result['post'][d]['common'],ensure_ascii=False))
        for rd,dd in collab[d].items():print('COLLAB',d,'R'+rd,json.dumps({k:{t:x[t] for t in ('Recall','EM','F1','completed')} for k,x in dd['metrics'].items()},ensure_ascii=False))
    print(result['status'],'api_calls=0 training_runs=0',flush=True);print('REPORT:',out/'report.json',flush=True)

def selftest():
    l={'payload':{'facts':[{'fact_id':'f1','node_id':'s1'},{'fact_id':'f2','node_id':'s2'},{'fact_id':'f3','node_id':'s2'}]}};assert local_map(l,['s1','s2'])=={'f1':'s1'}
    r=[('q',0,{'a':[1,0,0],'b':[0,1,0]}),('r',1,{'a':[0,1,0]})];m,rr=compare_prob_rows(r,['a','b']);assert len(rr)==1 and m['a']['brier']==0 and m['b']['brier']==2
    z=pooled_seed_ci({s:rr for s in SEEDS},'a','b');assert z['delta']==-2 and z['ci95']==[-2,-2]
    # Exercise actual original transition network interface if source is available via --root.
    print('FORMAL_A0R_FROZEN_VAL200_SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);selftest() if a.self_test else main(a.root.resolve())
