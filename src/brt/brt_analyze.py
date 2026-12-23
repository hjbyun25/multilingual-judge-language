"""Round-trip control for condition B (Sec. 4.4, Appendix J). Accuracy on S, B and B_RT on the same
pairs, on the both-orders and the order-consistent footing, with item-clustered bootstrap intervals.
Usage: python src/brt/brt_analyze.py   (reads runs/pair_flags_final.json, runs/debias_m1v2_uniq.jsonl,
runs/judges/audit_<judge>.jsonl, runs/debias/audit_<judge>-m0s.jsonl and runs/brt/audit_<judge>.jsonl)"""
import json,numpy as np,os,sys
RUNS, BRT = 'runs', 'runs/brt'
FL=json.load(open(f'{RUNS}/pair_flags_final.json')); EX={k for k,v in FL.items() if v.get('excluded')}
ids={json.loads(l)['id'] for l in open(f'{RUNS}/debias_m1v2_uniq.jsonl')}; bases=sorted({i.rsplit('_',1)[0] for i in ids})
def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def ok(r): return r is not None and r.get('vote_te') in ('english','target') and r.get('vote_et') in ('english','target')
def sc(r): return [r['vote_te'],r['vote_et']].count('english')/2
for j in ['gpt-oss-120b','gemini-2.5-flash','claude-haiku-4.5']:
    R={}
    for p in (f'{RUNS}/judges/audit_{j}.jsonl',f'{RUNS}/debias/audit_{j}-m0s.jsonl'):
        for r in load(p):
            if r['id'] not in R and r['id'] not in EX and r['id'] in ids and r.get('condition') in('B','S') and r.get('valid'): R[r['id']]=r
    T={r['id']:r for r in load(f'{BRT}/audit_{j}.jsonl')}
    both=[];cons=[];drop=0
    for b in bases:
        if FL.get(f'{b}_P',{}).get('content_changed'): drop+=1; continue   # round trip altered code
        x,s,t=R.get(f'{b}_B'),R.get(f'{b}_S'),T.get(f'{b}_BRT')
        if not(ok(x) and ok(s) and ok(t)): continue
        it=b.rsplit('_',1)[1]; both.append((it,sc(s),sc(x),sc(t)))
        if x['consistent'] and s['consistent'] and t['consistent']:
            cons.append((it,float(s['prefers']=='english'),float(x['prefers']=='english'),float(t['prefers']=='english')))
    def summarize(rows):
        items=sorted({r[0] for r in rows}); ix={t:k for k,t in enumerate(items)}
        M=np.zeros((len(items),4))
        for it,s,x,t in rows: M[ix[it]]+=[s,x,t,1]
        W=np.random.default_rng(3).multinomial(len(items),[1/len(items)]*len(items),size=10000)
        def e(a,b):
            d=(W@M[:,a]-W@M[:,b])/(W@M[:,3]); lo,hi=np.percentile(d,[2.5,97.5]); return f'{(M[:,a].sum()-M[:,b].sum())/M[:,3].sum():+.3f} [{lo:+.3f}, {hi:+.3f}]'
        acc=[M[:,k].sum()/M[:,3].sum() for k in range(3)]
        return f'n={int(M[:,3].sum())} items={len(items)} S {acc[0]:.3f} B {acc[1]:.3f} BRT {acc[2]:.3f} | S-B {e(0,1)} | S-BRT {e(0,2)} | BRT-B {e(2,1)}'
    print(j,'dropped (code changed by round trip)',drop); print('  both ',summarize(both)); print('  cons ',summarize(cons))
