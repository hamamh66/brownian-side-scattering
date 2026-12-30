"""Order-resolved vector Monte Carlo for side imaging of a colloid of spheres.
Units: mm. Laser along +z, camera along +x, vertical axis y.
The two linear input states (x and y) are carried together as a pair of complex
field vectors, so the output Stokes parameters for every input polarization
angle follow from one run."""
import numpy as np, math
try:
    from numba import njit, prange
except ImportError:
    prange=range
    def njit(**kw): return lambda f:f

def mie(D_nm, m_abs, n_med=1.33, lam_nm=639.0, npts=4001):
    k = 2*np.pi*n_med/(lam_nm*1e-6)                 # 1/mm
    x = k*D_nm*1e-6/2; m = m_abs/n_med
    nmax = int(x+4*x**(1/3)+4); mx = m*x
    nd = int(max(nmax, abs(mx))+20); Dn = np.zeros(nd+1, complex)
    for n in range(nd, 0, -1): Dn[n-1] = n/mx-1/(Dn[n]+n/mx)
    mu = np.linspace(-1, 1, npts)
    p0, p1, c0, c1 = np.cos(x), np.sin(x), -np.sin(x), np.cos(x)
    xi1 = p1-1j*c1; pi0 = np.zeros(npts); pi1 = np.ones(npts)
    S1 = np.zeros(npts, complex); S2 = np.zeros(npts, complex); ext = sca = 0.
    for n in range(1, nmax+1):
        p = (2*n-1)/x*p1-p0; c = (2*n-1)/x*c1-c0; xi = p-1j*c
        a = ((Dn[n]/m+n/x)*p-p1)/((Dn[n]/m+n/x)*xi-xi1)
        b = ((Dn[n]*m+n/x)*p-p1)/((Dn[n]*m+n/x)*xi-xi1)
        tau = n*mu*pi1-(n+1)*pi0; f = (2*n+1)/(n*(n+1))
        S1 += f*(a*pi1+b*tau); S2 += f*(a*tau+b*pi1)
        ext += (2*n+1)*(a+b).real; sca += (2*n+1)*(abs(a)**2+abs(b)**2)
        pi0, pi1 = pi1, ((2*n+1)*mu*pi1-(n+1)*pi0)/n
        p0, p1, c0, c1 = p1, p, c1, c; xi1 = p1-1j*c1
    # physical convention exp(-i w t); optical theorem is asserted below
    sext = 2*np.pi/k**2*ext; ssca = 2*np.pi/k**2*sca
    assert abs(4*np.pi/k**2*S1[-1].real/sext-1) < 1e-8
    return dict(k=k, S1=S1, S2=S2, sext=sext, ssca=ssca, x=x)

@njit(cache=True)
def interp(S, mu):
    t = (mu+1)*0.5*(len(S)-1); i = min(int(t), len(S)-2)
    return S[i]+(S[i+1]-S[i])*(t-i)

@njit(cache=True)
def scat(s, u, E, S1, S2, out):
    """Scatter the two transverse fields E[j] travelling along s into direction u."""
    mu = s[0]*u[0]+s[1]*u[1]+s[2]*u[2]; mu = max(-1., min(1., mu))
    n0 = u[1]*s[2]-u[2]*s[1]; n1 = u[2]*s[0]-u[0]*s[2]; n2 = u[0]*s[1]-u[1]*s[0]
    q = math.sqrt(n0*n0+n1*n1+n2*n2)
    if q < 1e-9:
        n0, n1, n2 = (0., s[2], -s[1]) if abs(s[0]) < .9 else (s[2], 0., -s[0])
        q = math.sqrt(n0*n0+n1*n1+n2*n2)
    n0 /= q; n1 /= q; n2 /= q
    a0 = s[1]*n2-s[2]*n1; a1 = s[2]*n0-s[0]*n2; a2 = s[0]*n1-s[1]*n0
    b0 = u[1]*n2-u[2]*n1; b1 = u[2]*n0-u[0]*n2; b2 = u[0]*n1-u[1]*n0
    s1 = interp(S1, mu); s2 = interp(S2, mu)
    for j in range(2):
        P = s2*(E[j,0]*a0+E[j,1]*a1+E[j,2]*a2); R = s1*(E[j,0]*n0+E[j,1]*n1+E[j,2]*n2)
        out[j,0] = P*b0+R*n0; out[j,1] = P*b1+R*n1; out[j,2] = P*b2+R*n2

@njit(cache=True)
def walk(nph, seed, S1, S2, cdf, k, mue, mus, ssca, w, sinA, box, foc, ny, ylim, z0, z1, nz, nord):
    np.random.seed(seed)
    out = np.zeros((len(foc), nord, nz, ny, 3, 4))   # focus, order, z, y, input(xx,yy,cross), Stokes
    E = np.zeros((2,3), np.complex128); G = np.zeros((2,3), np.complex128)
    s = np.zeros(3); u = np.zeros(3); v = np.zeros(3); r = np.zeros(3); N = len(cdf)
    hx, hy, Lz = box
    for ip in range(nph):
        r[0] = np.random.normal()*w/2; r[1] = np.random.normal()*w/2; r[2] = 0.
        s[:] = 0; s[2] = 1.; E[:] = 0; E[0,0] = 1; E[1,1] = 1; wt = 1.
        for order in range(1, 60):
            t = -math.log(1-np.random.random())/mue
            for c in range(3): r[c] += t*s[c]
            if abs(r[0]) > hx or abs(r[1]) > hy or r[2] < 0 or r[2] > Lz: break
            wt *= mus/mue
            # next-event estimate towards a random point of the aperture
            q = sinA*math.sqrt(np.random.random()); a = 2*math.pi*np.random.random()
            u[1] = q*math.cos(a); u[2] = q*math.sin(a); u[0] = math.sqrt(1-q*q)
            scat(s, u, E, S1, S2, G); L = (hx-r[0])/u[0]
            ww = wt*math.exp(-mue*L)/(k*k*ssca); o = min(order, nord)-1
            for f in range(len(foc)):
                y = r[1]+(foc[f]-r[0])*u[1]/u[0]; z = r[2]+(foc[f]-r[0])*u[2]/u[0]
                iy = int(math.floor((y+ylim)/(2*ylim)*ny)); iz = int(math.floor((z-z0)/(z1-z0)*nz))
                if iy < 0 or iy >= ny or iz < 0 or iz >= nz: continue
                y1, z_1, y2, z_2 = G[0,1], G[0,2], G[1,1], G[1,2]
                for inp in range(3):
                    if inp == 0:   A, B, C = abs(y1)**2, abs(z_1)**2, y1.conjugate()*z_1
                    elif inp == 1: A, B, C = abs(y2)**2, abs(z_2)**2, y2.conjugate()*z_2
                    else:
                        A = 2*(y1.conjugate()*y2).real; B = 2*(z_1.conjugate()*z_2).real
                        C = y1.conjugate()*z_2+y2.conjugate()*z_1
                    h = out[f,o,iz,iy,inp]
                    h[0] += ww*(A+B); h[1] += ww*(B-A); h[2] += ww*2*C.real; h[3] += ww*2*C.imag
            # new direction from the unpolarized phase function; fields carry the polarization weight
            x = np.random.random(); lo = np.searchsorted(cdf, x); lo = min(max(lo,1), N-1)
            fr = (x-cdf[lo-1])/(cdf[lo]-cdf[lo-1]+1e-300); mu = -1+2*(lo-1+fr)/(N-1)
            ph = 2*math.pi*np.random.random(); sn = math.sqrt(max(0.,1-mu*mu))
            if abs(s[2]) < .99:
                d = math.sqrt(1-s[2]**2)
                v[0] = sn*(s[0]*s[2]*math.cos(ph)-s[1]*math.sin(ph))/d+s[0]*mu
                v[1] = sn*(s[1]*s[2]*math.cos(ph)+s[0]*math.sin(ph))/d+s[1]*mu
                v[2] = -sn*math.cos(ph)*d+s[2]*mu
            else:
                v[0] = sn*math.cos(ph); v[1] = sn*math.sin(ph); v[2] = mu*(1. if s[2] > 0 else -1.)
            q = math.sqrt(v[0]**2+v[1]**2+v[2]**2)
            for c in range(3): v[c] /= q
            scat(s, v, E, S1, S2, G)
            F = .5*(abs(interp(S1, mu))**2+abs(interp(S2, mu))**2); g = 1/math.sqrt(F)
            for j in range(2):
                for c in range(3): E[j,c] = G[j,c]*g
            for c in range(3): s[c] = v[c]
            if wt < .02:
                if np.random.random() < .5: break
                wt *= 2
    return out/nph

@njit(parallel=True, cache=True)
def batches(nb, nph, seed, S1, S2, cdf, k, mue, mus, ssca, w, sinA, box, foc, ny, ylim, z0, z1, nz, nord):
    out = np.zeros((nb, len(foc), nord, nz, ny, 3, 4))
    for b in prange(nb):
        out[b] = walk(nph, seed+7919*b, S1, S2, cdf, k, mue, mus, ssca, w, sinA, box, foc, ny, ylim, z0, z1, nz, nord)
    return out

def simulate(D_nm, m_abs, conc_cm3, w=0.60, NA=0.05, n_med=1.33, box=(5.,15.,10.), foc=(0.,), ny=50,
             ylim=2.5, z0=0., z1=5., nz=1, nord=4, nb=20, nph=1_000_000, seed=11):
    M = mie(D_nm, m_abs, n_med); F = .5*(abs(M['S1'])**2+abs(M['S2'])**2)
    cdf = np.concatenate([[0], np.cumsum((F[1:]+F[:-1])/2)]); cdf /= cdf[-1]
    rho = conc_cm3*1e-3; mue, mus = rho*M['sext'], rho*M['ssca']
    H = batches(nb, nph, seed, M['S1'], M['S2'], cdf, M['k'], mue, mus, M['ssca'], w, NA/n_med,
                np.array(box, float), np.array(foc, float), ny, ylim, z0, z1, nz, nord)
    y = (np.arange(ny)+.5)/ny*2*ylim-ylim
    return dict(H=H, y=y, mue=mue, mus=mus, M=M)

def stokes(H, psi):
    """Stokes parameters for input polarization angle psi (from x towards y)."""
    c, s = np.cos(psi), np.sin(psi)
    return c*c*H[...,0,:]+s*s*H[...,1,:]+c*s*H[...,2,:]
