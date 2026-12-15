#!/usr/bin/env python3
"""Bounded concurrent execution of the frozen baseline resume protocol.
Keep the original script and its cache identity unchanged. Never run both at once.
"""
import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ORIGINAL='a5e_formal_baseline_resume_1205.py'
SHA='ecf371acc977e7302dfcec7d2e1ff7811b1bb03f7673a77fe32c48bb8dfd6876'


def run_batches(tasks, selected, records, failures, jobs, step, out, a,
                task_id, realized, payload_for, request, verify, atomic, need,
                workers):
    """Only the scheduler reads evolving records; worker input is immutable.
    Each worker opens a distinct sample cache and atomically persists its result.
    A failed batch is drained, then no further requests are submitted.
    """
    new=0; stop=None
    def worker(t,p,attempt):
        k=task_id(t)
        r=request(step,out,t,p)
        if r['status']=='transport_error' and 'content_filter' in str(r.get('reason','')).lower():
            r['status']='provider_filtered'
        if r['status'] in ('transport_error','model_mismatch'):
            atomic(out/'failures'/(k+'_'+str(attempt)+'.json'),dict(task=t,response=r))
            return k,r,False
        verify(step,t,p,r)
        atomic(out/'records'/(k+'.json'),dict(task=t,response=r))
        return k,r,True
    # All independent draws first; cluster requests depend on those draws.
    # Maintain the original within-snapshot answer order in payload_for.
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for cluster_phase in (False,True):
            if stop:break
            batch=[]
            def drain():
                nonlocal new,stop
                fs=[ex.submit(worker,t,p,len(failures[task_id(t)])) for t,p in batch]
                new+=len(fs)
                for f in as_completed(fs):
                    k,r,ok=f.result()
                    if ok:records[k]=r
                    else:
                        failures[k].append(r)
                        if stop is None:stop=r['status']
                batch.clear()
                print('PROGRESS',a.kind,new,'/',a.max_new_calls,'workers',workers,flush=True) if new%100<workers or stop else None
            for t in tasks:
                if stop:break
                if (t['kind']=='cluster')!=cluster_phase or not selected(t):continue
                k=task_id(t)
                if k in records:continue
                j=jobs[t['snapshot_id']];v,term,_,_=realized(j,records,step);p,state=payload_for(t,j,v,term)
                if state=='blocked_invalid_global':continue
                need(state=='ready','task order: cluster before globals')
                if new+len(batch)>=a.max_new_calls:
                    if batch:drain()
                    if stop is None:stop='max_new_calls'
                    break
                if failures[k] and not a.retry_transport:
                    if batch:drain()
                    if stop is None:stop='previous_transport_failure_use_retry_transport_after_repair'
                    break
                batch.append((t,p))
                if len(batch)==workers:drain()
            if batch:drain()
    return new,stop


def selftest():
    import tempfile, collections, threading, time
    from types import SimpleNamespace
    from unittest.mock import Mock
    with tempfile.TemporaryDirectory() as d:
        out=Path(d);(out/'records').mkdir();(out/'failures').mkdir()
        tasks=[dict(key=str(i),snapshot_id='s',kind='local') for i in range(9)]
        jobs={'s':{}};records={};failures=collections.defaultdict(list);calls=[];active=0;peak=0;lock=threading.Lock()
        def req(step,out,t,p):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active);calls.append(t['key'])
            time.sleep(.02)
            with lock:active-=1
            return {'status':'ok'}
        def atomic(p,x):p.write_text(str(x))
        def need(ok,msg):
            if not ok:raise AssertionError(msg)
        def execute(cap,req,selected=lambda t:True):
            return run_batches(tasks,selected,records,failures,jobs,None,out,SimpleNamespace(kind='b5',max_new_calls=cap,retry_transport=False),lambda t:t['key'],lambda *a:({},set(),{},None),lambda *a:({},'ready'),req,lambda *a:None,atomic,need,3)
        n,s=execute(5,req);assert n==5 and s=='max_new_calls' and len(records)==5 and peak==3
        n,s=execute(10,req);assert n==4 and s is None and len(records)==9 and len(set(calls))==9
        records.clear();calls.clear()
        def fail(step,out,t,p):return {'status':'transport_error'} if t['key']=='1' else req(step,out,t,p)
        n,s=execute(9,fail);assert n==3 and s=='transport_error' and set(records)=={'0','2'} and len(failures['1'])==1
        n,s=execute(9,req);assert n==0 and s.startswith('previous_transport')
        assert (out/'failures'/'1_0.json').exists()
    print('FORMAL_A5_PARALLEL_SELFTEST_PASS')


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--workers',type=int,default=8);p.add_argument('--parallel-self-test',action='store_true');a,rest=p.parse_known_args()
    if a.parallel_self_test:selftest();return
    if not 1<=a.workers<=32:p.error('--workers must be in [1,32]')
    orig=Path(__file__).resolve().with_name(ORIGINAL);raw=orig.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:raise SystemExit('Original script hash mismatch; no requests made. Do not modify original script.')
    src=raw.decode('utf-8')
    start='            for t in tasks:\n                k=task_id(t)\n                if not selected(t) or k in records:continue\n'
    end='        pending,blocked=remaining();outrows=[];coverage={d:collections.Counter() for d in DS}'
    if src.count(start)!=1 or src.count(end)!=1:raise SystemExit('Original execution block mismatch; no requests made.')
    i=src.index(start);j=src.index(end,i)
    src=src[:i]+'''            new,stop=_parallel_run(tasks,selected,records,failures,jobs,step,out,a,task_id,realized,payload_for,request,verify,c.atomic,need,_parallel_workers)\n'''+src[j:]
    marker="        c.atomic(out/'report.json',result)"
    assert src.count(marker)==1
    src=src.replace(marker,"        result['execution_scheduler']={'mode':'bounded_threads','workers':_parallel_workers,'wrapper_sha256':_parallel_sha}\n"+marker)
    code=compile(src,str(orig),'exec')
    # Original __file__ is required for the frozen config digest, not a new identity.
    # Original source on disk is never modified; the wrapper hash is in the report.
    sys.argv=[str(orig)]+rest
    print('FORMAL_A5_PARALLEL_WRAPPER_READY workers='+str(a.workers)+' original_sha256='+SHA,flush=True)
    exec(code,{'__name__':'__main__','__file__':str(orig),'_parallel_run':run_batches,'_parallel_workers':a.workers,'_parallel_sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

if __name__=='__main__':main()
