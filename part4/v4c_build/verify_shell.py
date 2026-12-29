import sys; sys.path.insert(0,'..')
import numpy as np, pilot_field_v4b as b, pilot_field_v4c as c
rng = np.random.default_rng(3)
def sphere(n, rmin, rmax):
    u = rng.uniform(-1,1,n); lon = rng.uniform(-np.pi,np.pi,n); r = rng.uniform(rmin,rmax,n)
    s = np.sqrt(1-u*u)
    return np.stack([r*s*np.cos(lon), r*s*np.sin(lon), r*u],1)
X = np.vstack([sphere(300,1738.5,9000), sphere(100,9000,10000), sphere(50,10000,30000),
               np.array([[0,0,1838.0],[0,0,-1838.0],[1e-6,0,1900],[0,0,1738.0],[1838,0,0],[-5000,0,0]])])
for dims, order, f32, fn in [((32,91,180),1,True,'shell32_f32'),((32,91,180),3,True,'shell32_f32'),
                             ((32,91,180),3,False,'shell32_f64'),((32,91,180),1,False,'shell32_f64'),
                             ((48,121,240),3,True,'shell48_f32'),((48,121,240),1,True,'shell48_f32')]:
    py = b.BodyFixedShell(dims, order, 'float32' if f32 else 'float64')
    ref = np.stack(py.residual_pa(X[:,0],X[:,1],X[:,2]),1)
    cn = c.Nested(dims, order, f32); cn.load_table(fn+'.bin')
    out = cn.eval(X)
    rel = np.linalg.norm(out-ref,axis=1)/np.linalg.norm(ref,axis=1)
    print(dims, order, f32, 'max rel', rel.max(), 'at', X[rel.argmax()], 'mem MB', cn.memory_MB)
# C-built shell vs python table
import time
G = c.SH(50)
for dims, fn in [((32,91,180),'shell32_f64'), ((48,121,240),'shell48_f32')]:
    cn = c.Nested(dims, 3, False)
    t0=time.perf_counter(); cn.build(G, 1); tb=time.perf_counter()-t0
    # compare evaluation
    ref_t = np.fromfile(fn+'.bin')
    print(dims, 'C build s', tb)
