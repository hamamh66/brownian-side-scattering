from pathlib import Path
import subprocess,io,sys,numpy as np
from vector_mc import mie
m=mie(200,.172+3.50j,npts=16001)
s,p=m['S1'],m['S2']
f=(abs(s)**2+abs(p)**2)/2
A=np.r_[0,np.cumsum(.5*(f[1:]+f[:-1]))]
sigma=4*np.pi*A[-1]/16000/m['k']**2
assert abs(sigma/m['ssca']-1)<1e-6
buf=io.StringIO()
print(m['sext']*566000,m['ssca']/m['sext'],file=buf)
np.savetxt(buf,np.c_[s.real,s.imag,p.real,p.imag,A/A[-1]])
subprocess.run(['c++','-O3','-std=c++17','check.cpp','-o','check_mc'],check=True)
nb,nph=24,1000000
r=subprocess.run(['./check_mc',str(nb),str(nph)],input=buf.getvalue(),capture_output=True,text=True,check=True)
np.savez_compressed('transport_check.npz',H=np.loadtxt(io.StringIO(r.stdout)).reshape(nb,2,6,5,50,2),nph=nph)
