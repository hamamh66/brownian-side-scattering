"""Reproduce numerical tables from the reduced profiles and independent batches."""
import numpy as np, json
P=np.load('published_profiles.npz',allow_pickle=False)
N=json.load(open('numbers.json'))
H=np.load('transport_check.npz',allow_pickle=False)['H']
y=(np.arange(50)+.5)/50*5-2.5
wing=abs(y)>1
def metrics(A):
    # average both peak bins to avoid maximum selection bias
    ref=A[1,:,:,(24,25),0].mean(0).sum()/5
    T=A.sum(1)/ref
    I,V=T[...,0],T[...,1]
    def odd(t):return (t[...,wing]*np.sign(y[wing])).mean(-1)
    J=I.mean(1);v=odd(V.mean(1));proxy=odd(J*(V/I).mean(1))
    g=A[0,...,0].sum(1)
    share=lambda u:g[0,u].sum()/g[:,u].sum()
    return np.r_[v,proxy,v-proxy,share(abs(y)<.3),share(wing),odd(A[0,1,:,:,1].mean(0))/ref/v[0],J[:,wing].mean(1)]
def jack(A):
    b=len(A);m=A.mean(0)
    v=np.array([metrics((m*b-i)/(b-1)) for i in A])
    return metrics(m),v.std(0)*np.sqrt(b-1)
names='V0 V90 proxy0 proxy90 cov0 cov90 core1 wing1 wingV2 I0 I90'.split()
out={}
for tag,a in [('full',H),('first_half',H[:12]),('second_half',H[12:])]:
    est,se=jack(a)
    out[tag]={k:[float(v),float(e)] for k,v,e in zip(names,est,se)}
    print(tag);print(np.c_[est,se])
upper,lower=P['e1'][:,1],P['e2'][:,1]
out['rms']=float(np.mean((upper+lower[::-1])**2)**.5)
assert np.isclose(out['rms'],N['mirror19'][0])
d=(np.arange(985)-489)*5/985
def at(a):return np.array([a[abs(d-v)<.05].mean() for v in y])
for j,ang in enumerate([0,45,90,135],1):
    I=P['int'+str(j)];s=P['spin'+str(j)][::-1]
    def proxy(shift):
        t=np.interp(d,(np.arange(985)-495+shift)*5/985,s)
        return (at(I*t)[wing]*np.sign(y[wing])).mean()
    val=proxy(0);sim,Nv=N['wing_V_'+str(ang)];mI,bI=N['wing_I_'+str(ang)]
    assert abs(val-Nv)<1e-10
    delta=bI-mI;gap=val-sim
    row=dict(proxy=val,sim=sim,Ires=delta,missing=delta/bI,conditional_s=gap/delta,threshold=abs(gap)/bI,
        rel_error=abs(gap/val),registration=[proxy(i) for i in range(-5,6)],
        corr_bound_002=[(gap+t*.02*bI)/delta for t in (-1,1)])
    out[str(ang)]=row;print(ang,row)
json.dump(out,open('audit.json','w'),indent=2)
# Orthogonal pair closure at fixed incident power and common calibration
def closure(q):return q[0]+q[2]-q[1]-q[3]
angles=[0,45,90,135]
I=np.array([N['wing_I_'+str(i)][1] for i in angles])
proxy=np.array([out[str(i)]['proxy'] for i in angles])
model=np.array([out[str(i)]['sim'] for i in angles])
ri=np.array([out[str(i)]['Ires'] for i in angles])
diag=dict(closure_I=closure(I),closure_proxy=closure(proxy),closure_sim=closure(model),
          min_uniform_bound=abs(closure(proxy))/I.sum(),
          least_squares_offset=ri.mean(),offset_rms=np.mean((ri-ri.mean())**2)**.5,
          offset_fraction=1-np.sum((ri-ri.mean())**2)/np.sum(ri**2))
print(diag);out['diagnostics']=diag
json.dump(out,open('audit.json','w'),indent=2)
