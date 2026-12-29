import sys; sys.path.insert(0,'..')
import numpy as np, json, pilot_field_v4b as b, pilot_field_v4c as c, spiceypy as sp
rng = np.random.default_rng(7)
def sphere(n, r, latmax=90):
    u = rng.uniform(-np.sin(np.radians(latmax)), np.sin(np.radians(latmax)), n); lon = rng.uniform(-np.pi,np.pi,n)
    s = np.sqrt(1-u*u)
    return np.stack([r*s*np.cos(lon), r*s*np.sin(lon), r*u],1)
r = 1838.0
X = np.vstack([sphere(90, r), sphere(10, r, 90) * 1.0])
# near poles
lon = rng.uniform(-np.pi, np.pi, 8)
for la in (89.0, -89.0, 89.99, -89.99):
    X = np.vstack([X, np.stack([r*np.cos(np.radians(la))*np.cos(lon[:2]), r*np.cos(np.radians(la))*np.sin(lon[:2]), np.full(2, r*np.sin(np.radians(la)))],1)])
X = X[:100] if len(X) > 100 else X
print('npts', len(X), 'max |lat|', np.degrees(np.arcsin(X[:,2]/np.linalg.norm(X,axis=1))).max())

def fd(f, X, h):
    J = np.zeros((len(X),3,3))
    for k in range(3):
        d = np.zeros(3); d[k]=h
        J[:,:,k] = (f(X+d)-f(X-d))/(2*h)
    return J

G = c.SH(50)
for dims, f32, fn in [((32,91,180), True, 'shell32_f32'), ((32,91,180), False, 'shell32_f64'), ((48,121,240), True, 'shell48_f32')]:
    N = c.Nested(dims, 3, f32); N.load_table(fn+'.bin')
    A, J = N.eval(X, jacobian=True)
    best=None
    for hh in (1e-2, 1e-3, 1e-4, 1e-5):
        Jf = fd(lambda P: N.shell_only(P), X, hh)
        rel = np.linalg.norm(J-Jf,axis=(1,2))/np.linalg.norm(Jf,axis=(1,2))
        print(dims, f32, 'h', hh, 'vs FD of shell: max rel', rel.max(), 'median', np.median(rel))
    # vs direct GRAIL FD
    for hh in (1e-2, 1e-3):
        Jg = fd(lambda P: G.accel_pa(P), X, hh)
        rel = np.linalg.norm(J-Jg,axis=(1,2))/np.linalg.norm(Jg,axis=(1,2))
        dif = np.linalg.norm(J-Jg,axis=(1,2))
        print('   vs FD GRAIL50: max rel', rel.max(), 'median', np.median(rel), 'abs diff median 1/s^2', np.median(dif), 'J norm median', np.median(np.linalg.norm(Jg,axis=(1,2))))
# poles exact
N = c.Nested((32,91,180), 3, True); N.load_table('shell32_f32.bin')
Xp = np.array([[0,0,1838.0],[0,0,-1838.0],[1e-7,0,1838.0]])
A,J = N.eval(Xp, jacobian=True)
print(J)
