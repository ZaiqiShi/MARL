#!/usr/bin/env python3
"""Offline A0-D.3 replay and A0-D.4 seed event export. No API, no training.
Two separate silver policies: conservative and primary_dev (debug only).
Never changes original report or A0-D.1 data. Python 3.10+.
"""
import argparse, collections, copy, json, pathlib, tempfile, shutil
import a0d_label_seed as lab
import a0d_build_schema_v2 as v2
P=pathlib.Path
VERSION='advanced-a0d-seed-events-v1'
PRIMARY='qwen3.8-flash'; SECONDARY='qwen3.5-flash'
POLICIES=('conservative','primary_dev')
req=lab.req

def normalize(raw):
    x=json.loads(raw); fixes=[]
    req(isinstance(x,dict) and set(x)=={'bindings','facts'},'response shape')
    for group,alias in [('bindings','slot_id'),('facts','fact_id')]:
        req(isinstance(x[group],list),'response group')
        for z in x[group]:
            if not isinstance(z,dict):continue
            if alias in z and 'id' not in z:
                z['id']=z.pop(alias);fixes.append(dict(group=group,id=z['id'],alias=alias))
            # Both fields present is not silently resolved; original validator masks it.
    return x,fixes

def parse_call(c,p,model):
    req(c['input']==p and c['served_model']==model,'call input/model mismatch')
    if c['status']!='ok':return dict(parsed={},fixes=[],status=c['status'])
    try:
        x,fixes=normalize(c['raw_reply']);parsed=lab.validate(x,p)
        return dict(parsed=parsed,fixes=fixes,status='ok')
    except (ValueError,TypeError,KeyError) as e:
        return dict(parsed={},fixes=[],status='invalid_output',error=str(e))

def choose(a,b,policy):
    la=a['label'] if a else None;lb=b['label'] if b else None
    conflict=la is not None and lb is not None and (la!=lb or (la==1 and lab.norm(a['value'])!=lab.norm(b['value'])))
    agree=la is not None and lb is not None and not conflict
    if agree: z=a;source='dual_agreement'
    elif policy=='primary_dev' and la is not None:z=a;source='primary_only_conflict' if conflict else 'primary_only_abstention'
    elif policy=='conservative' and not conflict and ((la==0 and b is not None and lb is None) or (lb==0 and a is not None and la is None)):
        z=a if la==0 else b;source='single_negative_other_abstained'
    else:z=None;source='masked_conflict' if conflict else 'masked_uncertain'
    return dict(label=z['label'] if z else None,value=z['value'] if z else None,mask=int(z is not None),evidence=z['evidence'] if z else [],source=source,annotator_labels=[la,lb],conflict=conflict)

def indexes(parsed,group):
    # Invalid items must not masquerade as abstentions eligible for fallback.
    p=parsed.get('parsed',{});bad={e.get('id') for e in p.get('errors',[]) if e.get('group')==group and e.get('id') is not None}
    return {z['id']:z for z in p.get(group,[]) if z['id'] not in bad}

def labels(p,parsed,policy):
    out={}
    for g,ids in [('bindings',p['bridge_slot_ids']),('facts',[f['fact_id'] for f in p['facts']])]:
        a,b=[indexes(parsed[m],g) for m in (PRIMARY,SECONDARY)]
        out[g]=[dict(id=k,**choose(a.get(k),b.get(k),policy)) for k in ids]
    bs={z['id']:z['label'] for z in out['bindings']};bs.update({s['slot_id']:1 for s in p['slots'] if s['given_value'] is not None})
    fs={z['id']:z for z in out['facts']};out['states']=[]
    for f in p['facts']:
        v=[bs[k] for k in f['required_slots']];q=0 if 0 in v else None if None in v else 1
        z=fs[f['fact_id']];z['raw_label']=z['label'];z['raw_source']=z['source']
        if q!=1:z.update(label=None,value=None,mask=0,evidence=[],source='conditional_support_masked')
        state='B' if q==0 else ('S' if z['label']==1 else 'M' if z['label']==0 else None) if q==1 else None
        out['states'].append(dict(fact_id=f['fact_id'],queryable=q,state=state,mask=int(state is not None)))
    return out

def replay(report):
    c=report['config'];req(c['version']==lab.VERSION and report['complete'] is True and c['models']==[PRIMARY,SECONDARY],'expected complete seed v1 report')
    req(c['selection']==[r['snapshot_id'] for r in report['records']] and len(set(c['selection']))==len(c['selection'])==5,'selection mismatch')
    rr=[]
    for r in report['records']:
        p=r['payload']; parsed={m:parse_call(r['calls'][m],p,m) for m in c['models']}
        rr.append(dict(qid=r['qid'],dataset=r['dataset'],split='train',snapshot_id=r['snapshot_id'],payload=p,reparsed=parsed,original_labels=r['labels'],policies={k:labels(p,parsed,k) for k in POLICIES}))
    return rr

def events(rr,actions,feedback):
    idx={r['snapshot_id']:r for r in rr};qids={r['qid'] for r in rr}
    aa={(a['qid'],a['stage']):a for a in actions if a['qid'] in qids};ff={(f['qid'],f['stage']):f for f in feedback if f['qid'] in qids}
    req(len(aa)==len(ff)==9*len(qids) and aa.keys()==ff.keys(),'seed action coverage mismatch')
    out=[]
    for key,a in aa.items():
        f=ff[key];before=idx[a['before_snapshot_id']];after=idx[f['after_snapshot_id']]
        req(a['split']==f['split']=='train' and a['qid']==f['qid']==before['qid']==after['qid'] and a['before_snapshot_id']==f['before_snapshot_id'],'action/snapshot identity mismatch')
        req(a['agent'] in a['legal_agents'] and a['remaining_budget']>0 and f['same_evidence']==(before['snapshot_id']==after['snapshot_id']),'action validity mismatch')
        p=before['payload'];req(all(p[k]==after['payload'][k] for k in ('question','slots','facts','bridge_slot_ids')),'schema changed across transition')
        be={e['unit_id']:e for e in p['visible_evidence']};ae={e['unit_id']:e for e in after['payload']['visible_evidence']}
        req(all(ae.get(k)==v for k,v in be.items()),'evidence not cumulative')
        row=dict(qid=a['qid'],dataset=a['dataset'],split='train',stage=a['stage'],before_snapshot_id=before['snapshot_id'],after_snapshot_id=after['snapshot_id'],round=a['round'],agent=a['agent'],same_evidence=f['same_evidence'],feedback_status=f['feedback_status'],new_unit_ids=sorted(ae.keys()-be.keys()),policies={})
        for pol in POLICIES:
            x,y=before['policies'][pol],after['policies'][pol];b1={z['id']:z for z in x['bindings']};b2={z['id']:z for z in y['bindings']}
            bb=[];by={}
            for k,z in b1.items():
                w=b2[k];u,v=z['label'],w['label'];ev=None
                if u is not None and v is not None:
                    ev={(0,0):'still_unbound',(0,1):'acquired',(1,0):'lost',(1,1):'retained'}[u,v]
                    if u==v==1 and lab.norm(z['value'])!=lab.norm(w['value']):ev='binding_value_changed'
                t=dict(id=k,before=u,after=v,before_value=z['value'],after_value=w['value'],event=ev,mask=int(ev is not None));bb.append(t);by[k]=t
            fs=[];s1={z['fact_id']:z for z in x['states']};s2={z['fact_id']:z for z in y['states']};f1={z['id']:z for z in x['facts']};f2={z['id']:z for z in y['facts']}
            for fact in p['facts']:
                k=fact['fact_id'];u,v=s1[k],s2[k];a0,a1=f1[k]['label'],f2[k]['label']
                changed=any(by[e]['event']=='binding_value_changed' for e in fact['required_slots'] if e in by)
                stable=all(by[e]['event']=='retained' for e in fact['required_slots'] if e in by)
                support_event=None
                if u['queryable']==v['queryable']==1 and stable and a0 is not None and a1 is not None:
                    support_event={(0,0):'still_missing',(0,1):'acquired',(1,0):'invalidated',(1,1):'retained'}[a0,a1]
                    if a0==a1==1 and lab.norm(f1[k]['value'])!=lab.norm(f2[k]['value']):support_event='supported_value_changed'
                fs.append(dict(id=k,before_state=u['state'],after_state=v['state'],state_event=u['state']+'->'+v['state'] if u['state'] is not None and v['state'] is not None else None,state_mask=int(u['state'] is not None and v['state'] is not None),before_queryable=u['queryable'],after_queryable=v['queryable'],post_support=a1,post_support_mask=int(a1 is not None),support_event=support_event,support_event_mask=int(support_event is not None),binding_changed=changed,recheck_required=changed))
            row['policies'][pol]=dict(bindings=bb,facts=fs)
        out.append(row)
    return out

def summary(rr,ee):
    s=dict(snapshots=len(rr),questions=len({r['qid'] for r in rr}),api_calls=0,normalized_aliases=sum(len(z['fixes']) for r in rr for z in r['reparsed'].values()),actions=len(ee),same_evidence_actions=sum(r['same_evidence'] for r in ee),changed_evidence_actions=sum(not r['same_evidence'] for r in ee),policies={})
    for pol in POLICIES:
        c=collections.Counter();src=collections.Counter();ev=collections.Counter();distinct=collections.Counter();seen=set()
        for r in rr:
            for g,field in [('bindings','label'),('facts','label'),('states','state')]:
                for z in r['policies'][pol][g]:
                    c[f'{g}_{z[field] if z[field] is not None else "masked"}']+=1
                    if g!='states':src[f'{g}_{z["source"]}']+=1
        for e in ee:
            pair=(e['qid'],e['before_snapshot_id'],e['after_snapshot_id']);newpair=pair not in seen;seen.add(pair)
            for g,field in [('bindings','event'),('facts','state_event'),('facts','support_event')]:
                for z in e['policies'][pol][g]:
                    k=f'{field}_{z[field] or "masked"}';ev[k]+=1
                    if newpair:distinct[k]+=1
        s['policies'][pol]=dict(label_counts=dict(c),sources=dict(src),action_event_counts=dict(ev),distinct_snapshot_pair_event_counts=dict(distinct),distinct_snapshot_pairs=len(seen))
    return s

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=P,default=P.cwd());ap.add_argument('--report',type=P);ap.add_argument('--replay-only',action='store_true');ap.add_argument('--write',action='store_true');a=ap.parse_args();root=a.root.resolve();base=root/'advanced_v1/A0-D'
    if a.report:rp=a.report.resolve()
    else:
        cand=[p for p in (base/'seed_labels_v1').glob('*/report.json') if v2.read(p).get('complete') is True];req(len(cand)==1,'provide --report for zero/multiple complete reports');rp=cand[0]
    report=v2.read(rp);rr=replay(report);ee=[];hashes={'label_report':v2.sha(rp)}
    if not a.replay_only:
        rel,packets,hh=lab.load_inputs(root);c=report['config'];req(all(c[k]==v for k,v in hh.items()) and rel==report['released_schemas'],'seed report provenance mismatch')
        req(c['script_sha256']==v2.sha(P(lab.__file__)) and c['helper_sha256']==v2.sha(P(v2.__file__)),'source script differs from report')
        req([(r['qid'],r['snapshot_id'],r['payload']) for r in rr]==[(p['qid'],p['snapshot_id'],lab.payload(p)) for p in packets],'packet payload mismatch')
        inp=base/'inputs_v1';ir=v2.read(inp/'report.json');paths=[inp/'train'/f'{k}.jsonl' for k in ('actions','offline_feedback')]
        for p in paths:req(v2.sha(p)==ir['output_sha256']['train/'+p.name],'action input hash mismatch');hashes[p.name]=v2.sha(p)
        ee=events(rr,*[lab.rows(p) for p in paths]);hashes.update(hh)
    req(not (a.replay_only and a.write),'replay-only cannot write production event files')
    s=summary(rr,ee);out=base/'seed_events_v1';print(json.dumps(s,ensure_ascii=False,indent=2))
    if a.write:
        req(not out.exists(),'output exists; never overwrite');tmp=P(tempfile.mkdtemp(prefix='.seed_events_',dir=base))
        try:
            for name,rows in [('snapshot_labels.jsonl',rr),('offline_events.jsonl',ee)]:
                (tmp/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
            data=dict(version=VERSION,status='DEVELOPMENT_ONLY',human_approved=0,source_sha256=hashes,script_sha256=v2.sha(P(__file__)),summary=s,output_sha256={n:v2.sha(tmp/n) for n in ('snapshot_labels.jsonl','offline_events.jsonl')},notes=['primary_dev uses primary on conflicts; not dual consensus. conservative preserves real conflicts and permits single negative with valid abstention.','Values compared by Unicode/case/whitespace normalization, not entity equivalence; changes are candidates, not confirmed corrections.','No label is human truth. Album performer role is ambiguous. No training or evaluation claim.','Offline labels/events must never be fed to online action features. Same snapshot pairs are not independent evidence observations.'])
            (tmp/'report.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.rename(out)
        finally:
            if tmp.exists():shutil.rmtree(tmp)
        print('OUTPUT:',out)
if __name__=='__main__':main()
