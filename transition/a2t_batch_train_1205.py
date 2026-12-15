#!/usr/bin/env python3
"""A2-T frozen development training; no API, no test split. Default replay/preflight.
Joint train across datasets as A1-U; all primary reports/paired qid CI per dataset.
--write trains/resumes 3-seed adapted direct/matrix baselines, joint and ablations.
"""
import argparse, collections, copy, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import a2t_1205 as a2
import a2t_action_features_1205_v4 as v4
import a1u_batch_train_1205 as a1

v3,v2,core,ef=v4.v3,v4.v2,a2.core,a2.ef
need=core.need
SEEDS=(42,43,44); DS=('hotpotqa','musique'); GROUPS=(*DS,'all')
LR=1e-3; WD=1e-4; BATCH=16; EPOCHS=100; PATIENCE=10
VERSION='advanced-a2t-batch-fit-1205-v1'
REPORT='advanced_v1/A2-T/action_features_1205_v4/6cd09a983ae8bb78/report.json'
MODELS=('persistence','matrix17','matrix_aug','direct_aug','joint_no_match','joint_no_event','joint_full')
IDENTITY=('qid','split','dataset','stage','round','agent','before_snapshot_id')
Z={'B':0,'M':1,'S':2,None:-1}

def groupkey(d):return d['qid'],d['stage']
def subset(data,ds):return data if ds=='all' else [d for d in data if d['dataset']==ds]
def tensor(x,shape,dtype=torch.float32):
    t=torch.tensor(x,dtype=dtype).reshape(shape);need(bool(torch.isfinite(t).all()),'nonfinite tensor');return t

def convert(p,row,post,e):
    need(all(row[k]==p[k]==e[k] for k in IDENTITY),'action/event alignment')
    need(row['action_id']==v2.key(p),'action id mismatch')
    payload=p['payload'];ids=[f['fact_id'] for f in payload['facts']];bs=payload['bridge_slot_ids'];n,k=len(ids),len(bs)
    need(ids==row['fact_order']==post['fact_order'] and bs==row['bridge_order']==post['bridge_order'],'order mismatch')
    need(all(p[t]==post[t] for t in ('qid','split','dataset')) and p['before_snapshot_id']==post['snapshot_id'],'posterior identity')
    I,J=[tensor([[b in f[mask] for b in bs] for f in payload['facts']],(n,k),torch.bool) for mask in ('I','J')]
    ss={s['slot_id']:s for s in payload['slots']};Pa=tensor([[b in ss[s]['parent_slot_ids'] for b in bs] for s in bs],(k,k),torch.bool)
    o={t:tensor(post[t],shape) for t,shape in [('b',(2**k,k)),('q',(2**k,)),('r',(2**k,n))]};prior=tensor(post['p_BMS'],(n,3));o['p']=prior
    ws=tensor(row['w_slot'],(k,38));wf=tensor(row['w_fact'],(n,40));x=tensor(row['x17'],(n,17));need(torch.equal(x,wf[:,:17]) and torch.equal(x[:,12:15],prior),'current BMS or base features differ')
    need(torch.equal(wf[:,17:36],tensor(post['feature_u'],(n,19))) and torch.equal(ws[:,:19],tensor(post['feature_v'],(k,19))),'state feature mismatch')
    s2,f2=a2.action_vectors(wf[:,17:36],ws[:,:19],x,wf[:,36:],ws[:,36:],J);need(torch.equal(ws,s2) and torch.equal(wf,f2),'action feature reconstruction')
    need(torch.equal(o['b'],core.configurations(k,o['q'])) and abs(float(o['q'].sum())-1)<2e-6 and bool((o['r'][~core.gate(o['b'],J)]==0).all()),'invalid frozen posterior')
    a=core.gate(o['b'],I);m=core.gate(o['b'],J);h=core.gate(o['b'],Pa);r=o['r'];q=o['q'];re=torch.stack(((q[:,None]*(~a)).sum(0),(q[:,None]*a*(1-r)).sum(0),(q[:,None]*r).sum(0)),-1);need(torch.allclose(re,prior,atol=2e-6,rtol=0),'BMS marginal mismatch')
    pol=e['policies']['primary_dev'];fs=ef.index(pol['facts'],lambda x:x['id']);bb=ef.index(pol['bindings'],lambda x:x['id']);need(set(fs)==set(ids) and set(bb)==set(bs),'event supervision coverage')
    y=torch.tensor([Z[fs[i]['after_state']] for i in ids]);pre=torch.tensor([Z[fs[i]['before_state']] for i in ids]);need(all(bool(y[j]>=0)==bool(fs[i]['after_state_ce_mask']) for j,i in enumerate(ids)),'state mask mismatch')
    # Independent-node baselines see the same enhanced features in a fixed
    # node-local representation: mean of all related slot vectors + slot count.
    pooled=(J.float()@ws)/J.sum(1,keepdim=True).clamp_min(1);aug=torch.cat((wf,pooled,J.sum(1,keepdim=True).float()),1)
    return dict(**{t:p[t] for t in IDENTITY},action_id=row['action_id'],after_snapshot_id=e['after_snapshot_id'],same_evidence=e['same_evidence'],ids=ids,bs=bs,o=o,I=I,J=J,Pa=Pa,a=a,m=m,h=h,ws=ws,wf=wf,x=x,aug=aug,policy=pol,y=y,pre=pre,chain=pol['after_chain_label'],prior_C=float(post['C']))

def quality(plans,records):
    out={}
    for sp in ('train','val','all'):
        for ds in GROUPS:
            ps=[p for p in plans if (sp=='all' or p['split']==sp) and (ds=='all' or p['dataset']==ds)]
            aud=v4.audit_records(plans,records,[v2.key(p) for p in ps]);s=aud['raw'];n=len(ps);err=aud['final_effective_error_actions'];out[f'{sp}/{ds}']=dict(actions=n,questions=len({p['qid'] for p in ps}),fields=s['total_fields'],known_rate=s['known_rate'],explicit_null_rate=s['explicit_null_rate'],invalid_fields=s['invalid_required_fields'],invalid_field_rate=s['invalid_required_field_rate'],raw_error_actions=s['final_error_actions'],effective_error_actions=err,effective_error_action_rate=err/n if n else None,metadata_only_error_actions=aud['final_metadata_only_error_actions'],tokens=s['reported_tokens'],calls=s['logical_attempts'],retries=s['retries'],missing_usage=s['missing_usage_calls'],field_status=s['final_field_status'],by_check=s['by_check'],above_development_target=bool(n and (err/n>.01 or s['invalid_required_field_rate']>=.01)))
    return out

def coverage(data):
    out={}
    for sp in ('train','val'):
        for ds in GROUPS:
            dd=[d for d in subset(data,ds) if d['split']==sp];c=collections.Counter();distinct=collections.defaultdict(set);qids=collections.defaultdict(set)
            for d in dd:
                pol=d['policy'];c['binding_event_bce']+=sum(x['binding_event_bce_mask'] for x in pol['bindings']);c['support_event_bce']+=sum(x['support_event_bce_mask'] for x in pol['facts']);c['after_state_ce']+=sum(x['after_state_ce_mask'] for x in pol['facts']);c['after_chain_bce']+=int(d['chain'] is not None);c['same_evidence_actions']+=int(d['same_evidence'])
                for x in pol['facts']:
                    z=x['state_event'];c['fact_instances']+=1;c['paired_state_valid']+=int(z is not None)
                    if z is not None:c[z]+=1;distinct[z].add((d['before_snapshot_id'],d['after_snapshot_id'],x['id']));qids[z].add(d['qid'])
            out[sp+'/'+ds]=dict(actions=len(dd),questions=len({d['qid'] for d in dd}),before_snapshots=len({d['before_snapshot_id'] for d in dd}),distinct_snapshot_pairs=len({(d['before_snapshot_id'],d['after_snapshot_id']) for d in dd}),counts=dict(c),unique_fact_pairs={z:len(v) for z,v in sorted(distinct.items())},event_questions={z:len(v) for z,v in sorted(qids.items())})
    return out

def load(root):
    rp=root/REPORT;rep=core.read(rp);cfg=rep['config'];need(rep['complete'] and rep['confirmation_gate_pass'] and rep['amended_pilot_gate_pass'] and not rep['pilot_gate_pass'],'frozen v4 not accepted');need(rp.parent.name==core.digest(cfg)[:16] and core.read(rp.parent/'config.json')==cfg,'v4 config mismatch');need(cfg['script_sha256']==core.sha(Path(v4.__file__)) and cfg['v3_sha256']==core.sha(Path(v3.__file__)),'v4/v3 script mismatch')
    oldcfg,plans,features,post,bg,_=v3.config_for(root)
    for k,v in oldcfg.items():
        if k not in ('version','script_sha256'):need(cfg[k]==v,'v4 base config mismatch '+k)
    v2.validate_hashes(root,cfg['source_sha256']);v2.validate_hashes(rp.parent,rep['output_sha256']);need(core.sha(root/cfg['original_v3_report'])==cfg['original_v3_report_sha256'],'original pilot hash')
    ix={v2.key(p):p for p in plans};records={};shards={}
    for path in sorted((rp.parent/'actions').glob('*.json')):
        i=path.stem;need(i in ix,'unexpected action cache');r=core.read(path);v3.verify_record(r,ix[i]);need(v3.terminal(r),'unfinished action');records[i]=r;shards[i]=core.sha(path)
    need(set(records)==set(ix) and len(records)==1870,'action cache coverage')
    for i,h in cfg['original_v3_pilot_record_hashes'].items():need(shards[i]==h and core.sha((root/cfg['original_v3_report']).parent/'actions'/(i+'.json'))==h,'original pilot cache mismatch')
    aud=v4.audit_records(plans,records,ix);need(all(rep['summary'][k]==v for k,v in aud['raw'].items()),'v4 summary replay mismatch');need(rep['effective_protocol_audit']=={k:v for k,v in aud.items() if k!='raw'},'v4 audit replay mismatch');need(aud['raw']['missing_usage_calls']==0 and aud['raw']['invalid_required_field_rate']<.01 and aud['final_effective_error_actions']/len(plans)<=.01,'pooled quality gate failed')
    ep=root/a2.EVENT_REPORT;er=core.read(ep);epath=ep.parent/'offline_events.jsonl';need(core.sha(epath)==er['output_sha256'],'event hash mismatch');events=ef.index(core.rows(epath),groupkey);need(len(events)==1872,'event coverage')
    all_data={};hashes={**cfg['source_sha256'],REPORT:core.sha(rp),str((rp.parent/'config.json').relative_to(root)):core.sha(rp.parent/'config.json'),a2.EVENT_REPORT:core.sha(ep),str(epath.relative_to(root)):core.sha(epath)}
    for seed in SEEDS:
        path=rp.parent/f'seed_{seed}'/'online_action_features.jsonl';hashes[str(path.relative_to(root))]=core.sha(path);rows=a1.index(core.rows(path),'action_id');need(set(rows)==set(ix),'feature action coverage');dd=[]
        for p in plans:
            i=v2.key(p);r=rows[i];sid=p['before_snapshot_id'];rec=records[i];need(r['seed']==seed and r['public_match_status']==rec['call']['status'],'seed/cache identity');re=v2.vectors(p,features[sid],post[seed][sid],bg[i],rec['checks']);need(all(r[k]==v for k,v in re.items()),'action feature export replay mismatch '+i);dd.append(convert(p,r,post[seed][sid],events[groupkey(p)]))
        need(len([d for d in dd if d['split']=='train'])==1465 and len([d for d in dd if d['split']=='val'])==405,'split coverage');need(not {d['qid'] for d in dd if d['split']=='train'}&{d['qid'] for d in dd if d['split']=='val'},'qid leakage');all_data[seed]=dd
    q=quality(plans,records);cov=coverage(all_data[42]);
    for s in SEEDS[1:]:need(coverage(all_data[s])==cov,'seed supervision mismatch')
    # Original coverage denominator includes structurally excluded actions.
    for sp in ('train','val'):
        path=root/f'advanced_v1/A0-D/inputs_v1/{sp}/actions.jsonl';need(core.sha(path)==hashes[str(path.relative_to(root))],'original action hash');orig=core.rows(path)
        for ds in GROUPS:
            base=subset(orig,ds);c=cov[sp+'/'+ds];c['original_actions']=len(base);c['excluded_actions']=len(base)-c['actions'];c['action_coverage']=c['actions']/len(base)
    provenance=dict(source_sha256=hashes,action_shards_sha256=core.digest(shards),script_sha256=core.sha(Path(__file__)),helper_sha256={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (a1,a2,core,ef,v2,v3,v4)},torch=str(torch.__version__),numpy=np.__version__,sklearn=a1.sklearn_version)
    return all_data,q,cov,provenance

class Baseline(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name;dim=17 if name=='matrix17' else 79;self.net=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,3 if name=='direct_aug' else 9))
    def forward(self,d):
        logits=self.net(d['x'] if self.name=='matrix17' else d['aug']);p0=d['o']['p'];n=len(p0)
        if self.name=='direct_aug':
            p=logits.softmax(-1);joint=p0[:,:,None]*p[:,None,:] # explicitly independent coupling, not learned transition
            cond=p[:,None,:].expand(-1,3,-1)
        else:
            cond=logits.reshape(n,3,3).softmax(-1);joint=p0[:,:,None]*cond;p=joint.sum(1)
        c=p[:,2].prod();return dict(p=p,C=c,C_ind=c,F=p[:,2].mean(),joint=joint,conditional=cond,prior=p0)

def make(name):return None if name=='persistence' else a2.A2T() if name.startswith('joint') else Baseline(name)

def fast_joint(net,d,ws,wf):
    # Algebraically identical to a2.infer for training losses. Skip expensive
    # 9-cell joint output; final evaluation uses the full original kernel.
    o=d['o'];b,q,r=o['b'],o['q'],o['r'];a,m,h=d['a'],d['m'],d['h'];k=len(d['bs']);L=len(b)
    tau=net.binding(ws).sigmoid().reshape(k,2,2);s=net.fact(wf).sigmoid();g,keep=s[:,0],s[:,1];T=q.new_ones((L,L))
    for j in range(k):
        t=tau[j,b[:,j].long()[:,None],h[:,j].long()[None,:]];T=T*torch.where(b[None,:,j]==1,t,1-t)
    W=q[:,None]*T;post_r=m[None,:,:]*((1-r[:,None,:])*g+r[:,None,:]*keep);post_q=W.sum(0);pB=(post_q[:,None]*(~a)).sum(0);pS=(W[:,:,None]*post_r).sum((0,1));pM=(W[:,:,None]*a[None,:,:]*(1-post_r)).sum((0,1));p=torch.stack((pB,pM,pS),-1);C=(W*post_r.prod(-1)).sum()
    return dict(p=p,C=C,C_ind=pS.prod(),F=pS.mean(),tau=tau,g=g,keep=keep)

def predict(net,d,name,full=False):
    if name=='persistence':
        p=d['o']['p'];c=p.new_tensor(d['prior_C']);return dict(p=p,C=c,C_ind=p[:,2].prod(),F=p[:,2].mean(),joint=torch.diag_embed(p),conditional=torch.eye(3).expand(len(p),3,3),prior=p)
    if not name.startswith('joint'):return net(d)
    ws,wf=d['ws'],d['wf']
    if name=='joint_no_match':ws=torch.cat((ws[:,:36],torch.zeros_like(ws[:,36:])),1);wf=torch.cat((wf[:,:36],torch.zeros_like(wf[:,36:])),1)
    return net(d['o'],ws,wf,d['I'],d['J'],d['Pa']) if full else fast_joint(net,d,ws,wf)

def terms(o,d,name):
    if name.startswith('joint'):
        t=a2.loss_terms(o,d['policy'],d['ids'],d['bs'])
        return {k:v for k,v in t.items() if not (name=='joint_no_event' and k in a2.KEYS[:2])}
    y=d['y'];pre=d['pre'];v=y>=0;p=o['p'];loss={'after_state_ce':(-p[v,y[v]].clamp_min(core.EPS).log().sum(),int(v.sum()))}
    cy=d['chain'];loss['after_chain_bce']=(F.binary_cross_entropy(o['C'].clamp(core.EPS,1-core.EPS),p.new_tensor(float(cy))) if cy is not None else p.sum()*0,int(cy is not None))
    # Strong matrix baseline retains historical conditional-row supervision
    # where both labels are valid, AND learns the predicted marginal.
    if name.startswith('matrix'):
        vv=v&(pre>=0);loss['conditional_row_ce']=(-o['conditional'][vv,pre[vv],y[vv]].clamp_min(core.EPS).log().sum(),int(vv.sum()))
    return loss

def train_epoch(net,tr,opt,rng,name):
    groups=collections.defaultdict(list)
    for d in tr:groups[d['qid']].append(d)
    qids=sorted(groups);rng.shuffle(qids);net.train();steps=0;tot=collections.Counter();counts=collections.Counter()
    for start in range(0,len(qids),BATCH):
        batch=[d for q in qids[start:start+BATCH] for d in groups[q]];tt=[terms(predict(net,d,name),d,name) for d in batch];loss,_=core.average_losses(tt)
        if loss is None:continue
        need(bool(torch.isfinite(loss)),'nonfinite loss');opt.zero_grad();loss.backward();need(all(bool(torch.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None),'nonfinite gradient');opt.step();need(all(bool(torch.isfinite(p).all()) for p in net.parameters()),'nonfinite parameters');steps+=1
        for t in tt:
            for k,(s,n) in t.items():tot[k]+=float(s.detach());counts[k]+=n
    return dict(steps=steps,loss_parts={k:tot[k]/n for k,n in counts.items() if n},loss_counts=dict(counts))

@torch.no_grad()
def val_score(net,va,name):
    if net is not None:net.eval()
    sums=collections.Counter();nums=collections.Counter()
    for d in va:
        p=predict(net,d,name)['p'];v=d['y']>=0;y=d['y'][v];b=((p[v]-F.one_hot(y,3))**2).sum(1);need(bool(torch.isfinite(b).all()),'nonfinite validation Brier')
        for ds in (d['dataset'],'all'):sums[ds]+=float(b.sum());nums[ds]+=len(y)
    need(nums['all']>0,'no val labels');return {k:sums[k]/nums[k] if nums[k] else None for k in GROUPS}

def fit(name,tr,va,seed,epochs=EPOCHS):
    torch.manual_seed(seed);rng=random.Random(seed);net=make(name)
    if net is None:return net,dict(model=name,seed=seed,parameters=0,selected_epoch=0,epochs_run=0,history=[])
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=WD);best=None;best_score=math.inf;best_ep=0;hist=[]
    for ep in range(1,epochs+1):
        t=train_epoch(net,tr,opt,rng,name);v=val_score(net,va,name);hist.append(dict(epoch=ep,train=t,validation_post_brier=v));score=v['all']
        if score<best_score:best_score=score;best_ep=ep;best=copy.deepcopy(net.state_dict())
        if ep==1 or ep%10==0:print('TRAIN',name,seed,'epoch',ep,'val Brier',v,flush=True)
        if ep-best_ep>=PATIENCE:break
    need(best is not None and sum(h['train']['steps'] for h in hist)>0,'no training');net.load_state_dict(best);return net,dict(model=name,seed=seed,parameters=sum(p.numel() for p in net.parameters()),selected_epoch=best_ep,epochs_run=len(hist),history=hist)

@torch.no_grad()
def predict_rows(net,va,name):
    if net is not None:net.eval()
    out=[]
    for d in va:
        o=predict(net,d,name,True);p=o['p'];j=o['joint'];p0=d['o']['p'];need(bool(torch.isfinite(p).all() and torch.isfinite(j).all() and (p>=0).all() and (j>=0).all()) and float((p.sum(1)-1).abs().max())<3e-6 and float((j.sum(2)-p0).abs().max())<3e-6 and float((j.sum(1)-p).abs().max())<3e-6,'probability/marginal violation')
        if name.startswith('joint'):a2.check(o)
        r={k:d[k] for k in (*IDENTITY,'action_id','after_snapshot_id','same_evidence')};r.update(fact_order=d['ids'],bridge_order=d['bs'],p_BMS=p.tolist(),prior_BMS=p0.tolist(),joint=j.tolist(),C=float(o['C']),C_ind=float(o['C_ind']),F=float(o['F']),joint_kind='independent_coupling' if name=='direct_aug' else 'identity' if name=='persistence' else 'learned_independent_node_matrix' if name.startswith('matrix') else 'shared_event_joint',chain_kind='shared_joint' if name.startswith('joint') or name=='persistence' else 'independent_product')
        if name.startswith('joint'):r.update(tau=o['tau'].tolist(),g=o['g'].tolist(),keep=o['keep'].tolist(),post_q=o['post_q'].tolist())
        out.append(r)
    return out

def cls_metrics(y,p,names):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float).reshape(-1,len(names));pred=p.argmax(1) if len(y) else np.array([],dtype=int);cl={}
    for i,k in enumerate(names):
        tp=int(((pred==i)&(y==i)).sum());a=int((pred==i).sum());b=int((y==i).sum());cl[k]=dict(support=b,predicted=a,precision=tp/a if a else None,recall=tp/b if b else None,f1=2*tp/(a+b) if a+b else 0.)
    return dict(n=len(y),brier=float(np.mean(((p-np.eye(len(names))[y])**2).sum(1))) if len(y) else None,accuracy=float(np.mean(pred==y)) if len(y) else None,macro_f1=float(np.mean([x['f1'] for x in cl.values()])) if len(y) else None,classes=cl)

def metrics(data,rows):
    idx=a1.index(data,'action_id');y=[];p=[];jy=[];jp=[];cy=[];cp=[];ci=[];ch=[];nc=[];group=collections.defaultdict(lambda:[0.,0]);ev={z:dict(y=[],p=[],hard=[],cond_y=[],cond_p=[],zero_prior=0,unique=set(),qids=set()) for z in ('B->M','M->S')};by=[];bp=[];fy=[];fp=[]
    for r in rows:
        d=idx[r['action_id']];pr=np.asarray(r['p_BMS']);p0=np.asarray(r['prior_BMS']);j=np.asarray(r['joint']);a=d['pre'].numpy();b=d['y'].numpy();m=b>=0;y.extend(b[m]);p.extend(pr[m]);g=group[d['qid']];g[0]+=float(((pr[m]-np.eye(3)[b[m]])**2).sum());g[1]+=int(m.sum());paired=m&(a>=0);changed=paired&(a!=b);ch.extend((pr[changed].argmax(1)==b[changed]).tolist());nc.extend((pr[paired&~changed].argmax(1)==b[paired&~changed]).tolist());jy.extend((a[paired]*3+b[paired]).tolist());jp.extend(j[paired].reshape(-1,9));hard=j.reshape(-1,9).argmax(1)
        for name,(src,dst) in [('B->M',(0,1)),('M->S',(1,2))]:
            t=ev[name];hit=(a==src)&(b==dst);t['y'].extend(hit[paired]);t['p'].extend(j[paired,src,dst]);t['hard'].extend(hard[paired]==src*3+dst);eligible=paired&(a==src);valid=eligible&(p0[:,src]>core.EPS);t['zero_prior']+=int((eligible&~valid).sum());t['cond_y'].extend(b[valid]==dst);t['cond_p'].extend(np.clip(j[valid,src,dst]/p0[valid,src],0,1));
            for i in np.where(hit)[0]:t['unique'].add((d['before_snapshot_id'],d['after_snapshot_id'],d['ids'][i]));t['qids'].add(d['qid'])
        if d['chain'] is not None:cy.append(d['chain']);cp.append(r['C']);ci.append(r['C_ind'])
        if 'tau' in r:
            bmap={x['id']:x for x in d['policy']['bindings']};fmap={x['id']:x for x in d['policy']['facts']}
            for k,i in enumerate(d['bs']):
                x=bmap[i]
                if x['binding_event_bce_mask']:by.append(x['after']);bp.append(r['tau'][k][x['before']][x['parent_after_ready']])
            for k,i in enumerate(d['ids']):
                x=fmap[i]
                if x['support_event_bce_mask']:fy.append(x['after_support']);fp.append(r['g' if x['before_support']==0 else 'keep'][k])
    s=cls_metrics(y,p,'BMS');pa=np.asarray(p).reshape(-1,3);ya=np.asarray(y,dtype=int);transition=cls_metrics(jy,jp,[a+'->'+b for a in 'BMS' for b in 'BMS']);events={}
    for z,t in ev.items():
        yy=np.asarray(t['y'],dtype=bool);pred=np.asarray(t['hard'],dtype=bool);tp=int((yy&pred).sum());a=int(pred.sum());b=int(yy.sum());events[z]=dict(**a1.binary(yy,t['p']),positives=b,predicted=a,precision=tp/a if a else None,recall=tp/b if b else None,f1=2*tp/(a+b) if a+b else 0.,distinct_positive_fact_pairs=len(t['unique']),positive_qids=len(t['qids']),conditional_given_reference_pre=a1.binary(t['cond_y'],t['cond_p']),conditional_excluded_low_prior=t['zero_prior'])
    out=dict(n_actions=len(rows),n_questions=len({r['qid'] for r in rows}),n_states=s['n'],post_brier=s['brier'],macro_f1=s['macro_f1'],accuracy=s['accuracy'],classes=s['classes'],ece10=a1.ece(ya,pa),node_missing=a1.binary(ya!=2,1-pa[:,2]),n_changed=len(ch),changed_accuracy=float(np.mean(ch)) if ch else None,n_unchanged=len(nc),unchanged_accuracy=float(np.mean(nc)) if nc else None,transition=transition,events=events,chain=a1.binary(cy,cp),chain_ind=a1.binary(cy,ci),joint_kind=rows[0]['joint_kind'] if rows else None)
    if rows and 'tau' in rows[0]:out.update(binding_event=a1.binary(by,bp),support_event=a1.binary(fy,fp))
    return out,dict(group)

def path_value(x,path):
    for k in path.split('.'):
        if k not in x:return None
        x=x[k]
    return x

def aggregate(runs):
    keys=['post_brier','macro_f1','accuracy','ece10','changed_accuracy','unchanged_accuracy','transition.brier','transition.accuracy','chain.brier','chain_ind.brier','node_missing.auroc','node_missing.auprc','binding_event.brier','support_event.brier']+[f'classes.{z}.{k}' for z in 'BMS' for k in ('precision','recall','f1')]+[f'events.{z}.{k}' for z in ('B->M','M->S') for k in ('precision','recall','f1','brier','auroc','auprc','conditional_given_reference_pre.brier','conditional_given_reference_pre.auprc')]
    out={}
    for ds in GROUPS:
        out[ds]={}
        for name in MODELS:
            rs=[r for r in runs if r['model']==name];d={}
            for k in keys:
                a=[path_value(r['metrics'][ds],k) for r in rs];good=[v for v in a if v is not None]
                d[k]=dict(mean=float(np.mean(good)) if good else None,sample_std=float(np.std(good,ddof=1)) if len(good)>1 else None,seeds=a,valid_seeds=len(good))
            out[ds][name]=d
    return out

def bootstrap(groups,models=MODELS,seeds=SEEDS):
    out={}
    for ds in GROUPS:
        out[ds]={}
        for b in models:
            if b=='joint_full':continue
            arr=[groups[(ds,m,s)] for m in ('joint_full',b) for s in seeds];q=sorted(set(arr[0]));need(all(set(x)==set(q) for x in arr),'bootstrap qid mask mismatch');q=[i for i in q if arr[0][i][1]>0];delta=[];cnt=[]
            for i in q:
                need(len({x[i][1] for x in arr})==1,'bootstrap unequal label masks');delta.append(np.mean([groups[(ds,'joint_full',s)][i][0]-groups[(ds,b,s)][i][0] for s in seeds]));cnt.append(arr[0][i][1])
            if not q:continue
            d=np.asarray(delta);n=np.asarray(cnt);rng=np.random.default_rng(42);ix=rng.integers(0,len(q),size=(2000,len(q)));v=d[ix].sum(1)/n[ix].sum(1);out[ds]['joint_full_minus_'+b]=dict(delta=float(d.sum()/n.sum()),ci95=np.quantile(v,[.025,.975]).tolist(),n_questions=len(q),replicates=2000)
    return out

def self_test():
    torch.manual_seed(42);data=[]
    for ds in DS:
        for k in (0,1,2,6):
            n=k+1;I=torch.zeros(n,k,dtype=torch.bool);J=I.clone();Pa=torch.zeros(k,k,dtype=torch.bool)
            for j in range(k):I[j+1,j]=True;J[j,j]=J[j+1,j]=True
            for j in range(1,k):Pa[j,j-1]=True
            o=core.infer(torch.rand(k,2),torch.rand(n),I,J,Pa);ids=[f'f{i}' for i in range(n)];bs=[f'e{i}' for i in range(k)];x=torch.rand(n,17);x[:,12:15]=o['p'];ws,wf=a2.action_vectors(torch.rand(n,19),torch.rand(k,19),x,torch.zeros(n,4),torch.zeros(k,2),J);pool=(J.float()@ws)/J.sum(1,keepdim=True).clamp_min(1);pol=dict(bindings=[dict(id=e,binding_event_bce_mask=1,before=0,after=1,parent_after_ready=1) for e in bs],facts=[dict(id=i,support_event_bce_mask=1,before_support=0,after_support=1,after_J_bound=1,after_state_ce_mask=1,after_state='S',before_state='M',state_event='M->S') for i in ids],after_chain_label=1)
            d=dict(qid=ds+str(k),split='train',dataset=ds,stage='a',round=1,agent='B',before_snapshot_id=ds+str(k)+'0',after_snapshot_id=ds+str(k)+'1',action_id=ds+str(k),same_evidence=False,ids=ids,bs=bs,I=I,J=J,Pa=Pa,o=o,a=core.gate(o['b'],I),m=core.gate(o['b'],J),h=core.gate(o['b'],Pa),ws=ws,wf=wf,x=x,aug=torch.cat((wf,pool,J.sum(1,keepdim=True).float()),1),policy=pol,y=torch.full((n,),2),pre=torch.ones(n,dtype=torch.long),chain=1,prior_C=float(o['C']));data.append(d)
            net=a2.A2T();f=predict(net,d,'joint_full');full=predict(net,d,'joint_full',True)
            for key in ('p','C','C_ind','F','tau','g','keep'):need(torch.equal(f[key],full[key]),'fast/full forward mismatch '+key)
            a2.check(full);loss,_=core.average_losses([terms(f,d,'joint_full')]);loss2,_=core.average_losses([terms(full,d,'joint_full')]);g=torch.autograd.grad(loss,tuple(net.parameters()),allow_unused=True);g2=torch.autograd.grad(loss2,tuple(net.parameters()),allow_unused=True);need(all((a is None and b is None) or torch.allclose(a,b,rtol=1e-6,atol=1e-7) for a,b in zip(g,g2)),'fast/full gradient mismatch')
    tr=[d for d in data if d['dataset']=='hotpotqa'];va=[d for d in data if d['dataset']=='musique'];groups={};runs=[]
    for name in MODELS:
        net,h=fit(name,tr,va,42,epochs=2);rr=predict_rows(net,data,name);mm={}
        for ds in GROUPS:mm[ds],g=metrics(data,subset(rr,ds));groups[(ds,name,42)]=g
        runs.append(dict(model=name,seed=42,metrics=mm))
        need(mm['hotpotqa']['n_actions']==4 and mm['musique']['n_actions']==4 and mm['all']['n_actions']==8,'dataset split metrics');need(mm['all']['n_changed']==len([1 for d in data for _ in d['ids']]),'changed mask')
    aggregate(runs);bootstrap(groups,seeds=(42,));print('SELF-TEST PASS: exact fast/full outputs and gradients, K=0/1/2/6, all 7 model modes, 2-epoch optimizer smoke, separate dataset metrics, qid bootstrap; synthetic only, zero API')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--write',action='store_true');a=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:self_test();return
    root=a.root.resolve();data,q,cov,prov=load(root);print(json.dumps(dict(status='A2T_TRAIN_PREFLIGHT_PASS',api_calls=0,quality=q,coverage=cov,models=MODELS,seeds=SEEDS),indent=2),flush=True)
    if not a.write:return
    cfg=dict(version=VERSION,**prov,policy='primary_dev',training='joint pooled training across datasets; report each dataset separately',selection='pooled validation post-state Brier fixed in advance; all datasets evaluated separately',seeds=list(SEEDS),models=list(MODELS),lr=LR,wd=WD,batch_qids=BATCH,epochs=EPOCHS,patience=PATIENCE,device='cpu',baselines='adapted; matrix17 and matrix_aug: marginal CE + known-row CE + independent chain BCE; direct_aug: marginal CE + independent chain BCE; pooled related slot features and slot count, not full graph; direct joint is product coupling only',bootstrap='paired node-weighted post-state Brier by qid, 2000 replicates, average same seeds',data_quality='frozen v4 masks; no deletion or additional calls')
    out=root/'advanced_v1/A2-T/batch_fit_1205_v1'/core.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);cp=out/'config.json';core.atomic(cp,cfg) if not cp.exists() else need(core.read(cp)==cfg,'run config mismatch');need(not (out/'report.json').exists(),'completed immutable run already exists');core.atomic(out/'coverage.json',cov);core.atomic(out/'quality.json',q);runs=[];groups={};t0=time.monotonic();print('OUTPUT:',out,flush=True)
    for name in MODELS:
        for seed in SEEDS:
            dd=data[seed];tr=[d for d in dd if d['split']=='train'];va=[d for d in dd if d['split']=='val'];sub=out/name/f'seed_{seed}';sub.mkdir(parents=True,exist_ok=True);rp=sub/'run.json'
            if rp.exists():
                rr=core.read(rp);need(rr['model']==name and rr['seed']==seed,'resume model mismatch');v2.validate_hashes(sub,rr['output_sha256']);rows=core.rows(sub/'validation_predictions.jsonl');h=rr['fit'];print('RESUME',name,seed,flush=True)
            else:
                net,h=fit(name,tr,va,seed);rows=predict_rows(net,va,name)
                if net is not None:torch.save(net.state_dict(),sub/'model.pt')
                ef.atomic_lines(sub/'validation_predictions.jsonl',rows);core.atomic(sub/'history.json',h)
            mm={}
            for ds in GROUPS:mm[ds],g=metrics(va,subset(rows,ds));groups[(ds,name,seed)]=g
            if not rp.exists():
                core.atomic(sub/'validation_metrics.json',mm);files={p.name:core.sha(p) for p in sub.iterdir() if p.is_file() and p.name!='run.json'};core.atomic(rp,dict(model=name,seed=seed,fit={k:v for k,v in h.items() if k!='history'},output_sha256=files))
            else:need(core.read(sub/'validation_metrics.json')==mm,'resumed metrics mismatch')
            runs.append(dict(model=name,seed=seed,parameters=h['parameters'],selected_epoch=h['selected_epoch'],metrics=mm));print('RESULT',name,seed,{ds:{k:mm[ds][k] for k in ('post_brier','macro_f1','changed_accuracy')} for ds in DS},flush=True)
    v2.validate_hashes(root,prov['source_sha256']);outputs={str(p.relative_to(out)):core.sha(p) for p in sorted(out.rglob('*')) if p.is_file()};agg=aggregate(runs);ci=bootstrap(groups);summary=dict(status='A2T_DEVELOPMENT_TRAIN_PASS',api_calls=0,elapsed_seconds_this_run=time.monotonic()-t0,aggregate_by_dataset=agg,paired_qid_bootstrap_by_dataset=ci,runs=runs);core.atomic(out/'report.json',dict(config=cfg,summary=summary,output_sha256=outputs,notes=['Development automatic silver labels, validation used for model selection. No final test claims.','Models trained jointly across datasets, independent reporting. All comparisons share action set and reference masks.','Adapted matrix baselines not byte-identical old 24-dim models; direct transition metrics are an explicit independence coupling, not learned joint.','Changed accuracy is post argmax on true changed subset; conditional event evaluation given true pre is diagnostic only; no true pre passed into forward.','Repeated action trajectories counted for primary metrics; distinct event pairs and qid bootstrap separately.','Missing action coverage and metadata errors retained; actual online fallback, common-query closed loop, pure no-sharing ablation, calibration, independent whole-question reference and formal test not implemented.']));print(json.dumps(dict(status=summary['status'],api_calls=0,elapsed_seconds_this_run=summary['elapsed_seconds_this_run'],headline_by_dataset={ds:{m:{k:agg[ds][m][k] for k in ('post_brier','macro_f1','changed_accuracy','events.B->M.f1','events.M->S.f1','chain.brier')} for m in MODELS} for ds in DS},paired_qid_bootstrap_by_dataset={ds:ci[ds] for ds in DS}),indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)
if __name__=='__main__':main()
