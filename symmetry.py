"""Counterexample in Methods. Gaussian pupil P=exp(-u^2/2), k=b=1."""
import numpy as np
u=np.linspace(-9,9,9001)
P=np.exp(-u*u/2)
Y=np.linspace(-3,3,101)
Ez=np.array([np.sum(P*np.exp(1j*y*u)) for y in Y])*(u[1]-u[0])
Ey=np.array([np.sum(u*P*np.exp(1j*y*u)) for y in Y])*(u[1]-u[0])
V=2*(Ey.conj()*Ez).imag
analytic=-4*np.pi*Y*np.exp(-Y**2)
assert np.max(abs(V-analytic))<1e-10
assert np.max(abs(V+V[::-1]))<1e-10 and abs(V).max()>1
print("Maximum error",np.max(abs(V-analytic)),"Peak |V|",abs(V).max())
