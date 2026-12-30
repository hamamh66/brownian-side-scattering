"""Sensitivity of the wing signal V (1<|y|<2.5 mm) to the inputs that are not fixed by the published record."""
from vector_mc import *
import json
AU=0.172+3.50j; y=(np.arange(50)+.5)/50*5-2.5; u=y>1; res={}
def run(nm,D=200,m=AU,c=5.66e8,**k):
    a=dict(w=.60,ny=50,nord=4,nb=20,nph=2_500_000); a.update(k); H=simulate(D,m,c,**a)['H'].mean(3)[:,0]
    r=stokes(H,np.pi/2).sum(1).mean(0)[:,0].max(); v=[]
    for p in(0,np.pi/2):
        T=stokes(H,p).sum(1); q=(T[:,u,3]-T[:,::-1][:,u,3]).mean(1)/2/r; v+=[q.mean(),q.std()/20**.5]
    res[nm]=v; print('%-28s V(0)=%+.5f+-%.5f  V(90)=%+.5f+-%.5f'%(nm,*v),flush=True)
run('baseline'); run('diameter 190 nm',D=190); run('diameter 210 nm',D=210)
run('index 0.14+3.70i',m=.14+3.697j); run('index 0.21+3.27i',m=.21+3.272j)
run('concentration -20%',c=.8*5.66e8); run('concentration +20%',c=1.2*5.66e8)
run('beam radius 0.55 mm',w=.55); run('beam radius 0.65 mm',w=.65)
run('window z=2.5-7.5 mm',z0=2.5,z1=7.5); run('window z=5-10 mm',z0=5.,z1=10.); run('aperture 0.02',NA=.02)
json.dump(res,open('sensitivity.json','w'),indent=1)
