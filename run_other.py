"""Magnetite wings, particle-size sign test and displaced observation plane."""
from vector_mc import *
AU=0.172+3.50j
out={}
# size sign test (concentration not published for these samples; two values bracket it)
for D in (150,250,300,400):
    for c in (1e8,3e8):
        R=simulate(D,AU,c,ny=50,nord=4,nb=20,nph=1_500_000); out[f'au{D}_{c:.0e}']=R['H']
# magnetite 470 nm, 0.59e8 /cm3, cell 10 mm (x) by 2 mm (z), three trial indices
for i,m in enumerate((2.4+.1j,2.34+.2j,2.7+.3j)):
    for w in (.6,1.,2.):
        R=simulate(470,m,.59e8,w=w,box=(5.,15.,2.),z0=0.,z1=2.,ylim=max(2.5,2.5*w),ny=50,nord=4,nb=20,nph=1_500_000)
        out[f'mt{i}_w{w}']=R['H']
# geometry of the single-scattering simulation: w0=1 mm, 0.29e8 /cm3, plane displaced by 12 mm
for i,m in enumerate((2.4+.1j,2.34+.2j,2.7+.3j)):
    for NA in (.05,.10,.15):
        R=simulate(470,m,.29e8,w=1.,NA=NA,foc=(0.,12.),ylim=3.,ny=60,nord=3,nb=20,nph=3_000_000)
        out[f'ch{i}_{NA}']=R['H']
np.savez_compressed('other_runs.npz',**out)
