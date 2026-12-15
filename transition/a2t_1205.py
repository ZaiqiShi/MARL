#!/usr/bin/env python3
"""Mentor 1205 A2-T exact joint transition kernel and frozen input audit.
No API calls, no training, no test split. --write publishes public action plans
separate from offline supervision. Requires existing A1-U/A0-D scripts.
"""
import argparse, collections, json, math, os, tempfile
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import a1u_1205 as core
import a1u_batch_train_1205 as a1
import a0d_events_features_1205 as ef

VERSION='advanced-a2t-1205-kernel-v1'
EVENT_REPORT='advanced_v1/A0-D/batch_events_1205_v1/295be6e714315905/report.json'
KEYS=('binding_event_bce','support_event_bce','after_state_ce','after_chain_bce')
need=core.need

def infer(o,tau,g,keep,I,J,Pa):
    """tau[k,s,h], independent Bernoulli binding transitions in topo order.
    Axis order: current config, next config, fact. No true labels in inference.
    """
    b,q,r=o['b'],o['q'],o['r'];n,k=I.shape;L=2**k
    need(0<=k<=core.MAX_K and n>0 and b.shape==(L,k) and q.shape==(L,) and r.shape==(L,n),'invalid posterior shape')
    need(tau.shape==(k,2,2) and g.shape==keep.shape==(n,) and Pa.shape==(k,k) and J.shape==I.shape,'transition shape')
    need(all(x.dtype==torch.bool for x in (I,J,Pa)) and not bool((I&~J).any()) and not bool(Pa.triu().any()),'invalid graph')
    need(torch.equal(b,core.configurations(k,q)),'configuration order')
    for x in (q,r,tau,g,keep):need(bool(torch.isfinite(x).all() and ((x>=0)&(x<=1)).all()),'invalid probability')
    need(abs(float(q.sum().detach())-1)<2e-6,'current q normalization')
    a=core.gate(b,I);m=core.gate(b,J);h=core.gate(b,Pa)
    need(bool((r[~m]==0).all()),'current support violates J')
    T=q.new_ones((L,L))
    for j in range(k):
        prob=tau[j,b[:,j].long()[:,None],h[:,j].long()[None,:]]
        T=T*torch.where(b[None,:,j]==1,prob,1-prob)
    W=q[:,None]*T
    # Conditional support given previous and next binding configs.
    post_r=m[None,:,:]*((1-r[:,None,:])*g+r[:,None,:]*keep)
    post_q=W.sum(0);pB=(post_q[:,None]*(~a)).sum(0)
    pS=(W[:,:,None]*post_r).sum((0,1));pM=(W[:,:,None]*a[None,:,:]*(1-post_r)).sum((0,1))
    p=torch.stack((pB,pM,pS),-1);C=(W*post_r.prod(-1)).sum()
    # Jz[i,z,z'] integrates the same f and f' used by the support event model.
    # z=0 if input blocked, otherwise 1+f. Accumulate four f/f' combinations.
    joint=q.new_zeros((n,3,3))
    for f in (0,1):
        pf=r if f else 1-r
        z=torch.where(a,1+f,0);one=F.one_hot(z.long(),3).to(q.dtype)
        prob=m*(keep if f else g)
        for fp in (0,1):
            pfp=prob if fp else 1-prob
            zp=torch.where(a,1+fp,0);two=F.one_hot(zp.long(),3).to(q.dtype)
            joint=joint+torch.einsum('xy,xi,xiz,yi,yiw->izw',W,pf,one,pfp,two)
    prior=torch.stack(((q[:,None]*(~a)).sum(0),(q[:,None]*a*(1-r)).sum(0),(q[:,None]*r).sum(0)),-1)
    valid=prior>core.EPS;conditional=torch.where(valid[:,:,None],joint/prior.clamp_min(core.EPS)[:,:,None],torch.zeros_like(joint))
    return dict(T=T,W=W,post_q=post_q,post_r=post_r,p=p,C=C,C_ind=pS.prod(),F=pS.mean(),joint=joint,conditional=conditional,conditional_row_mask=valid,prior=prior,tau=tau,g=g,keep=keep)

class A2T(nn.Module):
    def __init__(self):
        super().__init__();self.binding=nn.Sequential(nn.Linear(38,64),nn.ReLU(),nn.Linear(64,4));self.fact=nn.Sequential(nn.Linear(40,64),nn.ReLU(),nn.Linear(64,2))
    def forward(self,o,w_slot,w_fact,I,J,Pa):
        n,k=I.shape;need(w_slot.shape==(k,38) and w_fact.shape==(n,40),'action feature shapes')
        need(bool(torch.isfinite(w_slot).all() and torch.isfinite(w_fact).all()),'nonfinite action feature')
        tau=self.binding(w_slot).sigmoid().reshape(k,2,2);s=self.fact(w_fact).sigmoid()
        return infer(o,tau,s[:,0],s[:,1],I,J,Pa)

def action_vectors(u,v,x17,checks_fact,checks_slot,J):
    """x17 = original routing12 + predicted current BMS3 + gap match2.
    Public checks already encoded value/known; no offline truth.
    """
    n,k=J.shape;need(u.shape==(n,19) and v.shape==(k,19) and x17.shape==(n,17) and checks_fact.shape==(n,4) and checks_slot.shape==(k,2),'feature dimensions')
    for x in (checks_fact,checks_slot):
        a,b=x[:,::2],x[:,1::2];need(bool(((a==0)|(a==1)).all() and ((b==0)|(b==1)).all() and (a<=b).all()),'invalid check encoding')
    means=torch.stack([x17[J[:,j]].mean(0) for j in range(k)]) if k else x17.new_empty((0,17))
    need(bool(torch.isfinite(means).all()),'unused shared slot')
    return torch.cat((v,means,checks_slot),1),torch.cat((x17,u,checks_fact),1)

def loss_terms(o,policy,ids,bs):
    """Four sums/counts, to be pooled by valid instance across question batch.
    Real before/after labels only select loss rows; never passed into forward.
    """
    bb=ef.index(policy['bindings'],lambda x:x['id']);ff=ef.index(policy['facts'],lambda x:x['id']);need(set(bb)==set(bs) and set(ff)==set(ids),'event label coverage')
    terms={k:[] for k in KEYS}
    def bce(p,y):
        need(y in (0,1),'invalid supervised binary target');return F.binary_cross_entropy(p.clamp(core.EPS,1-core.EPS),p.new_tensor(float(y)),reduction='none')
    for j,e in enumerate(bs):
        x=bb[e]
        if x['binding_event_bce_mask']:
            need(x['before'] in (0,1) and x['parent_after_ready'] in (0,1),'invalid binding supervision')
            terms[KEYS[0]].append(bce(o['tau'][j,x['before'],x['parent_after_ready']],x['after']))
    for i,f in enumerate(ids):
        x=ff[f]
        if x['support_event_bce_mask']:
            need(x['before_support'] in (0,1) and x['after_J_bound']==1,'invalid support supervision')
            terms[KEYS[1]].append(bce(o['g'][i] if x['before_support']==0 else o['keep'][i],x['after_support']))
        if x['after_state_ce_mask']:
            terms[KEYS[2]].append(-o['p'][i,('B','M','S').index(x['after_state'])].clamp_min(core.EPS).log())
    if policy['after_chain_label'] is not None:terms[KEYS[3]].append(bce(o['C'],policy['after_chain_label']))
    return {k:(torch.stack(v).sum() if v else o['C']*0,len(v)) for k,v in terms.items()}

def check(o,tol=3e-6):
    z=o['joint'].detach();p=o['p'].detach();q=o['prior'].detach();errs=dict(T=float((o['T'].detach().sum(1)-1).abs().max()),W=abs(float(o['W'].detach().sum())-1),p=float((p.sum(1)-1).abs().max()),joint_row=float((z.sum(2)-q).abs().max()),joint_column=float((z.sum(1)-p).abs().max()))
    need(max(errs.values())<tol and bool((p>=0).all() and (z>=0).all()) and float(o['C'].detach())<=float(p[:,2].min())+tol,'joint probability check '+str(errs));return errs

def self_test():
    torch.manual_seed(42);dt=torch.float64;I=torch.tensor([[0],[1]],dtype=torch.bool);J=torch.ones_like(I);Pa=torch.zeros((1,1),dtype=torch.bool)
    o=core.infer(torch.tensor([[.2,.3]],dtype=dt),torch.tensor([.8,.4],dtype=dt),I,J,Pa)
    tau=torch.tensor([[[0.,0.],[1.,1.]]],dtype=dt);z=infer(o,tau,torch.zeros(2,dtype=dt),torch.ones(2,dtype=dt),I,J,Pa);check(z);assert torch.allclose(z['p'],o['p']) and torch.allclose(z['C'],o['C'])
    # Certain unlocking, with first fact supported and downstream fact still missing.
    o=core.infer(torch.zeros((1,2),dtype=dt),torch.ones(2,dtype=dt),I,J,Pa);z=infer(o,torch.ones((1,2,2),dtype=dt),torch.tensor([1.,0.],dtype=dt),torch.ones(2,dtype=dt),I,J,Pa);check(z);assert z['p'].tolist()==[[0.,0.,1.],[0.,1.,0.]] and z['joint'][1,0,1]==1 and z['C']==0
    # No binding: fact-only Markov transition.
    I0=torch.zeros(2,0,dtype=torch.bool);P0=torch.zeros(0,0,dtype=torch.bool);o0=core.infer(torch.empty(0,2,dtype=dt),torch.tensor([.2,.7],dtype=dt),I0,I0,P0);z=infer(o0,torch.empty(0,2,2,dtype=dt),torch.tensor([.1,.3],dtype=dt),torch.tensor([.8,.9],dtype=dt),I0,I0,P0);check(z);assert torch.allclose(z['p'][:,2],torch.tensor([.24,.72],dtype=dt))
    # Max K and arbitrary independent parent-conditional parameters.
    for k in (0,1,2,6):
        n=k+1;I=torch.zeros(n,k,dtype=torch.bool);J=I.clone();Pa=torch.zeros(k,k,dtype=torch.bool)
        for j in range(k):I[j+1,j]=True;J[j,j]=J[j+1,j]=True
        for j in range(1,k):Pa[j,j-1]=True
        o=core.infer(torch.rand(k,2),torch.rand(n),I,J,Pa);net=A2T();assert sum(p.numel() for p in net.parameters())==5510
        u,v=torch.rand(n,19),torch.rand(k,19);x=torch.rand(n,17);ws,wf=action_vectors(u,v,x,torch.zeros(n,4),torch.zeros(k,2),J)
        z=net(o,ws,wf,I,J,Pa);check(z);assert torch.equal(z['p'],net(o,ws,wf,I,J,Pa)['p'])
        # independently construct joint by brute force for small configurations
        if k<=2:
            jj=torch.zeros_like(z['joint']);b=o['b'];aa=core.gate(b,I);mm=core.gate(b,J)
            for i in range(n):
                for x0 in range(len(b)):
                    for x1 in range(len(b)):
                        for f in (0,1):
                            for fp in (0,1):
                                t=z['keep'][i] if f else z['g'][i];t=t*mm[x1,i];r=o['r'][x0,i];j0=1+f if aa[x0,i] else 0;j1=1+fp if aa[x1,i] else 0
                                jj[i,j0,j1]+=z['W'][x0,x1]*(r if f else 1-r)*(t if fp else 1-t)
            assert torch.allclose(jj,z['joint'],atol=1e-6)
        ids=[str(i) for i in range(n)];bs=[str(i) for i in range(k)];pol=dict(bindings=[dict(id=e,binding_event_bce_mask=1,before=0,after=1,parent_after_ready=1) for e in bs],facts=[dict(id=i,support_event_bce_mask=1,before_support=0,after_support=1,after_J_bound=1,after_state_ce_mask=1,after_state='S') for i in ids],after_chain_label=1)
        loss,parts=core.average_losses([loss_terms(z,pol,ids,bs)]);loss.backward();assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    print('SELF-TEST PASS: persistence, B->M, K=0/6, all joint marginals, brute-force comparison, action shapes, 4 losses, gradients (synthetic; zero API)')

def select_report(root,kind,prov):
    folder='batch_oof_1205_v1' if kind=='oof' else 'batch_fit_1205_v1';paths=[]
    for p in sorted((root/'advanced_v1/A1-U'/folder).glob('*/report.json')):
        d=core.read(p);c=d['config']
        if c.get('stage')==kind and c.get('policy')=='primary_dev' and c.get('source_sha256')==prov['source_sha256'] and c.get('feature_shard_hashes_sha256')==prov['feature_shard_hashes_sha256']:paths.append((p,d))
    need(len(paths)==1,'expected unique matching '+kind+' report; found '+str([str(p) for p,d in paths]));p,d=paths[0];c=d['config'];need(p.parent.name==core.digest(c)[:16] and c['script_sha256']==core.sha(Path(a1.__file__)),'A1 run hash mismatch');need(d['summary']['status']==('TRAIN_ONLY_OOF_PASS' if kind=='oof' else 'BATCH_DEVELOPMENT_TRAIN_PASS'),'A1 incomplete')
    for name,digest in d['output_sha256'].items():need(core.sha(p.parent/name)==digest,'A1 artifact hash mismatch '+name)
    return p,d

def replay_rows(path,data,modelpath):
    rows=core.rows(path);idx=a1.index(rows,'snapshot_id');need(set(idx)=={d['snapshot_id'] for d in data},'posterior coverage');net=core.A1U();net.load_state_dict(torch.load(modelpath,map_location='cpu',weights_only=True));net.eval();out={};err=0.
    with torch.no_grad():
        for d in data:
            s=d['snapshot_id'];r=idx[s];need(all(r[k]==d[k] for k in ('qid','split','dataset','structure')) and r['fact_order']==d['ids'] and r['bridge_order']==d['bs'] and r['feature_u']==d['u'].tolist() and r['feature_v']==d['v'].tolist(),'posterior identity/features')
            z=net(d['u'],d['v'],d['I'],d['J'],d['Pa'])
            for k,name in [('b','b'),('q','q'),('r','r'),('p','p_BMS'),('theta','theta'),('s','s'),('binding_prob','binding_prob'),('C','C'),('C_ind','C_ind'),('F','F')]:
                x=z[k];y=x.new_tensor(r[name]).reshape(x.shape);err=max(err,float((x-y).abs().max()) if x.numel() else 0.)
            out[s]=z
    need(err<3e-6,'A1 weight replay mismatch '+str(err));return out,err

def audit(root):
    tr,va,prov=a1.load(root,'primary_dev');op,od=select_report(root,'oof',prov);vp,vd=select_report(root,'train',prov);trq={d['qid'] for d in tr};vaq={d['qid'] for d in va};need(not trq&vaq,'split leakage');dmap=a1.index(tr+va,'snapshot_id');errors=[];seednotes=[]
    for seed in a1.SEEDS:
        sub=op.parent/f'seed_{seed}';rows=core.rows(sub/'oof_predictions.jsonl');ix=a1.index(rows,'snapshot_id');need(set(ix)=={d['snapshot_id'] for d in tr},'OOF coverage');folds=core.read(sub/'folds.json');need(len(folds)==5 and {f['fold'] for f in folds}==set(range(5)),'fold IDs');seen=set()
        for f in folds:
            j=f['fold'];held=set(f['heldout_qids']);fit=set(f['fit_qids']);inner=set(f['inner_selection_qids']);innerfit=set(f['inner_fit_qids']);need(not held&fit and held|fit==trq and not seen&held and not inner&innerfit and inner|innerfit==fit and not (held|fit)&vaq,'OOF leakage');seen|=held
            ds=[d for d in tr if d['qid'] in held];rr=[ix[d['snapshot_id']] for d in ds];need(all(r['fold']==j and r['seed']==seed for r in rr),'OOF row fold mismatch')
            # Replay this fold using a temporary file; original artifacts untouched.
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'rows.jsonl';ef.atomic_lines(p,rr);_,err=replay_rows(p,ds,sub/f'fold_{j}.pt');errors.append(err)
        need(seen==trq,'fold partition coverage');sub=vp.parent/'joint19'/f'seed_{seed}';_,err=replay_rows(sub/'validation_predictions.jsonl',va,sub/'model.pt');errors.append(err);seednotes.append(dict(seed=seed,train_oof=len(tr),val_predictions=len(va)))
    pp,ll,cohort,data,hashes,recs=ef.source(root);events,cov=ef.build_events(ll,cohort,data);ep=root/EVENT_REPORT;er=core.read(ep);need(er['output_sha256']==core.sha(ep.parent/'offline_events.jsonl') and core.rows(ep.parent/'offline_events.jsonl')==events,'offline event replay mismatch');need(er['coverage']==cov,'event coverage mismatch');pack=a1.index(pp,'snapshot_id');eidx=ef.index(events,lambda r:(r['qid'],r['stage']));plans=[];excluded=[]
    for sp in ('train','val'):
        for a in data[sp]['actions']:
            key=(a['qid'],a['stage']);e=eidx.get(key)
            if e is None or a['before_snapshot_id'] not in dmap:
                excluded.append(dict(qid=a['qid'],split=sp,stage=a['stage'],reason='no_candidate_structure' if e is None else 'current_feature_unavailable'));continue
            sid=a['before_snapshot_id'];p=pack[sid]['payload'];need(a['agent']==a['candidate']['agent_id'] and a['agent'] in a['legal_agents'] and all(set(x)=={'doc_id','title'} for x in a['candidate']['documents']),'nonpublic candidate')
            public=dict(question=p['question'],facts=p['facts'],slots=p['slots'],bridge_slot_ids=p['bridge_slot_ids'],visible_evidence=p['visible_evidence'],query=a['query'],candidate=a['candidate'],remaining_budget=a['remaining_budget'],previous_communication=a['previous_communication'])
            plans.append(dict(qid=a['qid'],split=sp,dataset=a['dataset'],stage=a['stage'],round=a['round'],agent=a['agent'],before_snapshot_id=sid,payload=public))
    # Do not exclude action merely because AFTER features are unavailable: targets are labels, not post-feature vectors.
    need(len(plans)+len(excluded)==2187,'original action coverage');need(len(events)==1872,'event coverage');need(all(set(x['payload'])=={'question','facts','slots','bridge_slot_ids','visible_evidence','query','candidate','remaining_budget','previous_communication'} for x in plans),'public payload contract')
    unique={core.digest(x['payload']) for x in plans};summary=dict(status='A2T_INPUT_PREFLIGHT_PASS',api_calls=0,train_oof_snapshots=len(tr),val_snapshots=len(va),seeds=seednotes,max_posterior_replay_error=max(errors),all_event_actions=len(events),eligible_actions=len(plans),by_split=dict(collections.Counter(x['split'] for x in plans)),excluded_actions=dict(collections.Counter(x['split']+'/'+x['reason'] for x in excluded)),unique_public_match_payloads=len(unique),network_parameters=5510,action_fact_dim=40,action_slot_dim=38)
    cfg=dict(version=VERSION,script_sha256=core.sha(Path(__file__)),source_sha256={**prov['source_sha256'],str(op.relative_to(root)):core.sha(op),str(vp.relative_to(root)):core.sha(vp),EVENT_REPORT:core.sha(ep),str((ep.parent/'offline_events.jsonl').relative_to(root)):core.sha(ep.parent/'offline_events.jsonl')},public_plans_sha256=core.digest(plans),excluded_sha256=core.digest(excluded),a1_oof=str(op.relative_to(root)),a1_fit=str(vp.relative_to(root)))
    return summary,cfg,plans,excluded

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--write',action='store_true');a=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:self_test();return
    root=a.root.resolve();summary,cfg,plans,excluded=audit(root);print(json.dumps(summary,indent=2),flush=True)
    if a.write:
        out=root/'advanced_v1/A2-T/input_preflight_1205_v1'/core.digest(cfg)[:16];out.parent.mkdir(parents=True,exist_ok=True);need(not out.exists(),'immutable output already exists');tmp=Path(tempfile.mkdtemp(prefix='.run_',dir=out.parent));ef.atomic_lines(tmp/'public_action_plans.jsonl',plans);ef.atomic_lines(tmp/'excluded_actions.jsonl',excluded);core.atomic(tmp/'report.json',dict(config=cfg,summary=summary,output_sha256={p.name:core.sha(p) for p in tmp.iterdir()},notes=['Kernel and provenance audit only; no A2-T training or actual action feature acquisition.','Public candidate titles and actual historical query only; no post-state, offline labels or private evidence in public action plans.','Excluded actions retained; no actual fallback executed.','Historical queries are not yet a common-query closed-loop policy.']));tmp.rename(out);print('OUTPUT:',out)
if __name__=='__main__':main()
