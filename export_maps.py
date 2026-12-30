"""Reduce the nine paired intensity and contrast maps of Extended Data Fig. 2 to row statistics.
Usage: python export_maps.py FOLDER, where FOLDER holds the source-data workbook 41563_2025_2413_MOESM8_ESM.xlsx."""
import sys,glob,numpy as np,openpyxl
wb=openpyxl.load_workbook(glob.glob((sys.argv[1] if len(sys.argv)>1 else '.')+'/*MOESM8_ESM.xlsx')[0],read_only=True,data_only=True)
def sheet(s):
    m=np.array([[v if isinstance(v,(int,float)) else np.nan for v in q] for q in wb[s].iter_rows(values_only=True)],float)
    return m[~np.isnan(m).all(1)][:,~np.isnan(m).all(0)]
out=[]
for k in range(1,10):
    I,s=sheet(f'EDFig.2a_{k}'),sheet(f'EDFig.2b_{k}'); assert I.shape==s.shape==(540,540) and not np.isnan(I+s).any()
    out.append([I.mean(1),s.mean(1),(I*s).mean(1),I.std(1),s.std(1)]); print('map',k,flush=True)
np.savez_compressed('paired_rows.npz',rows=np.array(out),conc=np.array([.570,1.140,1.710,2.280,2.850,3.420,3.991,4.561,5.701]))
