"""Analysis of the 24 Nov P15 E3 (PyTorch second runtime) and E4a (spin-wait counters, all networks) runs.
Estimators follow the paper: S_n = t_1/t_n on per-cell medians; pinned-floor dynamic accounting with the
in-session idle floor P_r; total ratio = (P_n t_n)/(P_1 t_1); dynamic ratio = ((P_n-P_r) t_n)/((P_1-P_r) t_1).
Bootstrap: resample reps within each (model, threads) cell, 10,000 draws, seed 1."""
import json, statistics as st, random, collections
random.seed(1)
E=[json.loads(l) for l in open('E3_torch.jsonl')]
I=[json.loads(l) for l in open('E3_idle.jsonl')]
Pr=st.median(i['P_mean_W'] for i in I)
print(f"E3: torch {E[0]['torch']}, {len(E)} cells, freq {set(e['freq_actual_khz'] for e in E)}; idle floor P_r median {Pr:.3f} W (range {min(i['P_mean_W'] for i in I):.3f} to {max(i['P_mean_W'] for i in I):.3f}, n={len(I)})")
print(f"temp_before range {min(e['temp_before_c'] for e in E)} to {max(e['temp_before_c'] for e in E)} C")
cells=collections.defaultdict(list)
for e in E: cells[(e['model'],e['threads'])].append(e)
def med(rs,k): return st.median(r[k] for r in rs)
def ratios(c1,cn):
    t1,tn=med(c1,'lat_median_ms'),med(cn,'lat_median_ms'); P1,Pn=med(c1,'P_mean_W'),med(cn,'P_mean_W')
    return t1/tn, Pn*tn/(P1*t1), (Pn-Pr)*tn/((P1-Pr)*t1), (Pn-Pr)/(P1-Pr), P1, Pn
def boot(c1,cn,i,B=10000):
    v=[]
    for _ in range(B):
        a=[random.choice(c1) for _ in c1]; b=[random.choice(cn) for _ in cn]; v.append(ratios(a,b)[i])
    v.sort(); return v[int(.025*B)], v[int(.975*B)-1]
print("\nmodel | t1 ms | S2 S3 S4 | P1 P4 W | total E4/E1 | dynamic E4/E1 [95% CI] | dyn threshold4 | lat CV max")
rows=[]
for m in sorted(set(k[0] for k in cells)):
    c={n:cells[(m,n)] for n in (1,2,3,4)}
    S=[ratios(c[1],c[n])[0] for n in (2,3,4)]
    s4,tot,dyn,thr,P1,P4=ratios(c[1],c[4]); lo,hi=boot(c[1],c[4],2)
    tl,th=boot(c[1],c[4],1)
    cv=max(st.pstdev([r['lat_median_ms'] for r in c[n]])/st.mean([r['lat_median_ms'] for r in c[n]]) for n in c)
    rows.append((m,tot,dyn,lo,hi))
    print(f"{m} | {med(c[1],'lat_median_ms'):.1f} | {S[0]:.2f} {S[1]:.2f} {S[2]:.2f} | {P1:.2f} {P4:.2f} | {tot:.3f} [{tl:.3f}, {th:.3f}] | {dyn:.3f} [{lo:.3f}, {hi:.3f}] | {thr:.2f} | {cv*100:.1f}%")
print(f"\nfour threads save total energy in {sum(r[1]<1 for r in rows)}/{len(rows)}; dynamic ratio >1 (4 threads cost more) in {sum(r[2]>1 for r in rows)}/{len(rows)}; whole 95% CI above 1 in {sum(r[3]>1 for r in rows)}/{len(rows)}")

# E4a
A=[json.loads(l) for l in open('E4_perfspin_all.jsonl')]
print(f"\nE4a: {len(A)} records; models {sorted(set(a['model'] for a in A))}; threads {sorted(set(a['threads'] for a in A))}; spin {sorted(set(a['spin'] for a in A))}")
g=collections.defaultdict(list)
for a in A: g[(a['model'],a['threads'],a['spin'])].append(a)
def ipi(rs,k='instructions'): return st.median(r['counters'][k]/r['run']['n_iter'] for r in rs)
print("model | instr/inf growth 1->4 spin on | spin off | share of growth removed by spin off | L2 refill growth on/off | ms/inf 4thr on/off | min pct_running")
shares=[]
for m in sorted(set(a['model'] for a in A)):
    try:
        on=ipi(g[(m,4,'1')])/ipi(g[(m,1,'1')])-1; off=ipi(g[(m,4,'0')])/ipi(g[(m,1,'0')])-1
        l2on=ipi(g[(m,4,'1')],'l2d_cache_refill')/ipi(g[(m,1,'1')],'l2d_cache_refill')-1
        l2off=ipi(g[(m,4,'0')],'l2d_cache_refill')/ipi(g[(m,1,'0')],'l2d_cache_refill')-1
        share=(on-off)/on if on>0 else float('nan'); shares.append(share)
        mson=st.median(r['run']['ms_per_inf'] for r in g[(m,4,'1')]); msoff=st.median(r['run']['ms_per_inf'] for r in g[(m,4,'0')])
        pr=min(min(r['pct_running'].values()) for k in g if k[0]==m for r in g[k])
        print(f"{m} | {on*100:+.1f}% | {off*100:+.1f}% | {share*100:.0f}% | {l2on*100:+.0f}% / {l2off*100:+.0f}% | {mson:.1f} / {msoff:.1f} | {pr:.0f}")
    except Exception as ex: print(m,'ERR',ex, [k for k in g if k[0]==m])
print(f"share removed: median {st.median(shares)*100:.0f}%, range {min(shares)*100:.0f} to {max(shares)*100:.0f}% over {len(shares)} networks")
print("reps per cell:", collections.Counter(len(v) for v in g.values()))
