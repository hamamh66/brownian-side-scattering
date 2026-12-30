"""Order-resolved simulation of the 200 nm gold sample. No parameter is fitted."""
from vector_mc import *
import time, sys
AU=0.172+3.50j                       # Johnson & Christy, interpolated at 639 nm
base=dict(w=0.60,box=(5.,15.,10.),ny=50,ylim=2.5,z0=0.,z1=5.,nz=5,nord=6,nb=40)
runs={'base':(200,AU,5.66e8,{}),
      'D190':(190,AU,5.66e8,{}),'D210':(210,AU,5.66e8,{}),
      'half':(200,AU,2.83e8,{}),'dilute':(200,AU,0.57e8,{}),
      'NA02':(200,AU,5.66e8,dict(NA=.02)),
      'focus':(200,AU,5.66e8,dict(foc=(-24.,-12.,-6.,0.,6.,12.,24.),nz=1))}
out={}
for nm,(D,m,c,kw) in runs.items():
    t=time.time(); a=dict(base); a.update(kw)
    R=simulate(D,m,c,nph=4_000_000 if nm=='base' else 1_500_000,**a)
    out[nm]=R['H']; out['y']=R['y']; out[nm+'_mu']=np.array([R['mue'],R['mus']])
    print(nm,'optical depth per cm %.3f'%(10*R['mue']),'albedo %.3f'%(R['mus']/R['mue']),'%.0f s'%(time.time()-t),flush=True)
np.savez_compressed('gold_runs.npz',**out)
