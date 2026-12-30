"""Reduce the published source data (Nature Materials 25, 207-215) to profiles.
Usage: python export_data.py FOLDER, where FOLDER holds the source-data workbooks
41563_2025_2413_MOESM5_ESM.xlsx (Fig. 4) and ..._MOESM8_ESM.xlsx (Extended Data Fig. 2)."""
import sys, glob, numpy as np, openpyxl
folder=sys.argv[1] if len(sys.argv)>1 else '.'
def sheets(n,names):
    wb=openpyxl.load_workbook(glob.glob(f'{folder}/*MOESM{n}_ESM.xlsx')[0],read_only=True,data_only=True); out={}
    for s in names:
        print('reading',s,flush=True)
        rows=[[v if isinstance(v,(int,float)) else np.nan for v in r] for r in wb[s].iter_rows(values_only=True)]
        w=max(map(len,rows)); out[s]=np.array([r+[np.nan]*(w-len(r)) for r in rows],float)
    return out
trim=lambda m:m[~np.isnan(m).all(1)][:,~np.isnan(m).all(0)]
A=sheets(5,[f'Fig.4b_{k}' for k in range(1,6)]+[f'Fig.4c_{k}' for k in range(1,6)]+['Fig.4e_1','Fig.4e_2'])
B=sheets(8,['EDFig.2c','EDFig.2d']+[f'EDFig.2a_{k}' for k in range(1,10)]); P={}
for k in range(1,6):
    a=A[f'Fig.4b_{k}'][1:]; o=np.argsort(a[:,1]); P[f'dop{k}']=a[o,0]; P[f'int{k}']=a[o,2]
    P[f'spin{k}']=np.nanmean(trim(A[f'Fig.4c_{k}']),1)
for n in (1,2):
    a=A[f'Fig.4e_{n}'][1:]; P[f'e{n}']=a[~np.isnan(a[:,:2]).any(1)][:,:2]; P[f'eth{n}']=a[~np.isnan(a[:,2:4]).any(1)][:,2:4]
P['c']=B['EDFig.2c'][1:]; P['d']=B['EDFig.2d'][1:]
P['ed2a']=np.array([np.nanmean(trim(B[f'EDFig.2a_{k}']),1) for k in range(1,10)])
np.savez('published_profiles.npz',**P)
