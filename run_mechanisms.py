import io,subprocess,numpy as np
from vector_mc import mie
subprocess.run(['c++','-std=c++17','-O3','mechanisms.cpp','-o','mech'],check=True)
out={}
nb,nph=16,500000
for mode,name in enumerate(['reference','wall','wide','size','axis','wall_wide','wall_size','wall_size_wide']):
    mm=[mie(D,.172+3.5j,npts=16001) for D in ((180,220) if mode in (3,6,7) else (200,200))]
    buf=io.StringIO()
    ext,sca=[np.mean([m[key] for m in mm]) for key in ('sext','ssca')]
    print(ext*566000,sca/ext,mm[1]['ssca']/(2*sca),file=buf)
    for m in mm:
        s,p=m['S1'],m['S2']
        f=(abs(s)**2+abs(p)**2)/2
        A=np.r_[0,np.cumsum(.5*(f[1:]+f[:-1]))]
        assert abs(4*np.pi*A[-1]/16000/m['k']**2/m['ssca']-1)<1e-6
        print(np.sqrt(4*np.pi/m['ssca'])/m['k'],file=buf)
        np.savetxt(buf,np.c_[s.real,s.imag,p.real,p.imag,A/A[-1]])
    r=subprocess.run(['./mech',str(nb),str(nph),str(mode)],input=buf.getvalue(),capture_output=True,text=True,check=True)
    out[name]=np.loadtxt(io.StringIO(r.stdout)).reshape(nb,2,3,50,4)
    print(name,flush=True)
np.savez_compressed('mechanisms.npz',**out)
