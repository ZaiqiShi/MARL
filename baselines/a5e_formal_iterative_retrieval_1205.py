#!/usr/bin/env python3
'''Permission-matched iterative title retrieval; no API, training or test.
BM25 over currently legal public document titles, rank by common query, route
through original agent reply protocol. No remote body access at decision time.
'''
import argparse, collections, math, re
from pathlib import Path
import a3c_formal_budget_replay_1205 as b
import a5e_formal_m0_1205 as m

roll=b.roll;gr=b.gr;need=gr.need;read=gr.read;sha=gr.sha
DS=b.DS;SEEDS=b.SEEDS;POL='Iterative-BM25-PublicTitles'

def tokens(s):return re.findall(r'\w+',s.casefold())

def rank(query,candidates,legal):
    need(len(legal)==len(set(legal)) and legal,'legal set')
    cd={c['agent_id']:c for c in candidates};need(set(legal)<=set(cd),'missing catalog')
    docs=[(a,d['doc_id'],tokens(d['title'])) for a in legal for d in cd[a]['documents']]
    need(len({i for a,i,t in docs})==len(docs),'duplicate document')
    if not docs:return None
    avg=max(1e-12,sum(len(t) for a,i,t in docs)/len(docs));df=collections.Counter(w for a,i,t in docs for w in set(t));qq=set(tokens(query));scores={a:0. for a in legal}
    for a,i,t in docs:
        tf=collections.Counter(t);z=0.
        for w in sorted(qq):
            f=tf[w]
            if f:z+=math.log1p((len(docs)-df[w]+.5)/(df[w]+.5))*f*2.2/(f+1.2*(.25+.75*len(t)/avg))
        scores[a]=max(scores[a],z)
    return scores

def main(root):
    d=b.load(root);h=d['hashes'];need(len(d['raw'])==400,'validation cohort')
    def load_report(p,status):
        r=read(p);need(r['status']==status,'source not complete');h[str(p.relative_to(root))]=sha(p);return r
    def export(p,r,n):
        f=gr.checked(p.parent/n,r['output_sha256'][n]);h[str(f.relative_to(root))]=sha(f);return read(f)
    fp=root/b.v1.PREVIOUS;fr=load_report(fp,'FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE');fixed_old=export(fp,fr,'per_qid.json')
    bp=root/m.BR;br=load_report(bp,'FORMAL_A3_CACHED_BUDGET_REPLAY_COMPLETE');budget_old={str(B):export(bp,br,f'per_qid_{B}.json') for B in b.BUDGETS}
    mp=root/'advanced_v1/A5-E/formal_m0_1205_v1/ee33d6092e24cabf/report.json';mr=load_report(mp,'FORMAL_A5_M0_COMPLETE');mo=export(mp,mr,'per_qid.json')
    sp=[p for p in sorted((root/'advanced_v1/A5-E/formal_semantic_router_1205_v1').glob('*/report.json')) if read(p).get('status')=='FORMAL_A5_SEMANTIC_ROUTER_COMPLETE'];need(len(sp)==1,'select unique completed semantic router');sr=load_report(sp[0],'FORMAL_A5_SEMANTIC_ROUTER_COMPLETE');so=export(sp[0],sr,'per_qid.json')
    cfg=dict(version='formal-iterative-retrieval-1205-v1',sources=h,script_sha256=sha(Path(__file__)),k1=1.2,b=.75,aggregation='max document BM25 per legal agent; deterministic B/C/D tie',permission='public titles only; same shared query, original feedback, answer',seeds=list(SEEDS))
    out=root/'advanced_v1/A5-E/formal_iterative_retrieval_1205_v1'/gr.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    print('FORMAL_A5_ITERATIVE_RETRIEVAL_PREFLIGHT_PASS api_calls=0',flush=True)
    score_rows=[];cov=collections.Counter()
    for (q,stage),g in d['groups'].items():
        raw=d['raw'][q];owner,_=roll.get_group(raw,stage);need(owner is not None and owner['query_common']['query']==g['query'],'public query drift');obs=raw['initial_observation'] if stage=='t0' else owner['feedback']['observation_after'];legal=g['legal_agents'];need(list(legal)==list(obs['legal_agents'])==list(roll.expected(stage)),'legal drift')
        sc=rank(g['query'],obs['candidates'],legal);cov[(raw['dataset'],'no_docs' if sc is None else 'all_zero' if not any(sc.values()) else 'ranked')]+=1
        score_rows.append(dict(qid=q,stage=stage,scores=sc))
        for s in SEEDS:
            z=d['scores'][str(s)][q][stage];z['scores'][POL]=sc;z['routes'][POL]='public_baseline';z['reasons'][POL]='empty_candidate_catalog'
    roll.atomic(out/'public_scores.json',score_rows)
    # All decisions fixed before opening offline evaluation references.
    b.PLAIN=set(b.PLAIN)|{POL}
    paths={'fixed':{str(rd):{q:b.full.replay(r,d['scores'][str(SEEDS[0])][q],POL,rd) for q,r in d['raw'].items()} for rd in (1,2)},'budget':{str(B):{q:b.replay(d,q,SEEDS[0],POL,B,br['results'][str(B)]['eta'],br['results'][str(B)]['tau']) for q in d['raw']} for B in b.BUDGETS}}
    ids={ds:sorted(q for q,r in d['raw'].items() if r['dataset']==ds) for ds in DS};gold={}
    for ds in DS:
        gg=[gr.index(gr.rows(gr.checked(d['freeze']/rel,d['fz']['output_sha256'][rel])),lambda r:r['qid']) for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl')];need(all(set(x)==set(ids[ds]) for x in gg),'gold cohort');gold.update({q:tuple(g[q] for g in gg) for q in ids[ds]})
    res={};per={}
    for kind,ks in paths.items():
        res[kind]={};per[kind]={}
        for k,pp in ks.items():
            res[kind][k]={};per[kind][k]={}
            for ds in DS:
                zz=[];keys=('Recall','EM','F1','completed','successful_rounds')+(('tokens','ledger_complete') if kind=='budget' else ())
                for q in ids[ds]:
                    x=pp[q];z=roll.score(x,d['raw'][q],*gold[q]);z['successful_rounds']=x['successful_rounds']
                    if kind=='budget':z.update(tokens=x['tokens'],ledger_complete=float(x['ledger_complete']),stop_reason=x['stop_reason'])
                    zz.append(z)
                prior=fixed_old[ds][k] if kind=='fixed' else budget_old[k][ds];rr={}
                for s in SEEDS:
                    rr[s]={POL:zz,'Keyword':prior[str(s)]['Keyword'],'V3-Joint':prior[str(s)]['V3-Joint'],'M0-G-matched':mo[kind][k][ds][str(s)]['M0-G-matched'],'LLM-Semantic-Router':so[kind][k][ds]}
                    need(all([z['qid'] for z in v]==ids[ds] for v in rr[s].values()),'paired qid order')
                res[kind][k][ds]=dict(metrics=gr.stat([{i:gr.mean([x[i] for x in zz]) for i in keys} for s in SEEDS]),paired_bootstrap={POL+' minus '+p:{i:gr.bootstrap(rr,POL,p,i) for i in ('Recall','EM','F1')} for p in ('Keyword','V3-Joint','M0-G-matched','LLM-Semantic-Router')},status_counts=dict(collections.Counter(x['status'] for x in zz)))
                per[kind][k][ds]=zz
                print(kind,k,ds,POL,' '.join(f'{i}={v["mean"]:.5f}' for i,v in res[kind][k][ds]['metrics'].items()),flush=True)
    roll.atomic(out/'per_qid.json',per);rep=dict(status='FORMAL_A5_ITERATIVE_RETRIEVAL_COMPLETE',api_calls=0,config=cfg,coverage={'/'.join(k):v for k,v in cov.items()},results=res,output_sha256={n:sha(out/n) for n in ('public_scores.json','per_qid.json')},notes=['BM25 indexes only legal remote titles at current state; selected agent returns evidence via same common query and reply. No centralized private full-text search. This operationalization is a title retrieval mediated baseline, not a full-text retrieval control.','No additional API or model training. Identical deterministic policy across seeds, not independent repetitions.','Cached prompt plus output cap budget replay; not certified live hard budget. No independent test.']);roll.atomic(out/'report.json',rep);print(rep['status'],'api_calls=0\nREPORT:',out/'report.json',flush=True)

def selftest():
    c=[dict(agent_id='B',documents=[dict(doc_id='1',title='Paris France')]),dict(agent_id='C',documents=[dict(doc_id='2',title='France France France')]),dict(agent_id='D',documents=[dict(doc_id='3',title='Paris France Paris')])]
    z=rank('Paris',c,['B','C']);assert z['B']>z['C']==0 and 'D' not in z
    z=rank('France',c,['C','D']);assert set(z)=={'C','D'} and all(v>0 for v in z.values())
    assert rank('unknown',c,['B','C'])=={'B':0.,'C':0.}
    assert rank('q',[dict(agent_id='B',documents=[])],['B']) is None
    print('FORMAL_A5_ITERATIVE_RETRIEVAL_SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest() if a.self_test else main(a.root.resolve())
