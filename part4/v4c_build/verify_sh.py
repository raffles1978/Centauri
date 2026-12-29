import sys; sys.path.insert(0,'..')
import numpy as np, pilot_field_v4a as a, pilot_field_v4b as b, pilot_field_v4c as c
rng = np.random.default_rng(1)
def pts():
    P=[]
    lat = rng.uniform(-60,60,40); lon=rng.uniform(-180,180,40); r=rng.uniform(1838,10000,40)
    P.append((lat,lon,r))
    for la in (85,89,-89,90,-90,89.9999):
        P.append((np.full(10,la), rng.uniform(-180,180,10), np.full(10,1838.0)))
    lat=np.concatenate([p[0] for p in P]); lon=np.concatenate([p[1] for p in P]); r=np.concatenate([p[2] for p in P])
    la,lo=np.radians(lat),np.radians(lon)
    return np.stack([r*np.cos(la)*np.cos(lo), r*np.cos(la)*np.sin(lo), r*np.sin(la)],1)
X = pts(); print(len(X))
for L in (8,20,30,50,100):
    cs = c.SH(L)
    ac = cs.accel_pa(X)
    if L <= 60:
        py = b.LunarSH(L,2).accel_pa(X[:,0],X[:,1],X[:,2])
    else:
        m = a.GrailModel.load(L, path='../data/gggrx_1200a_sha.tab')
        ls_=b.LunarSH(L,2); ls_.g=a.LunarGravity(L,2,model=m); py = ls_.accel_pa(X[:,0],X[:,1],X[:,2])
    py = np.stack(py,1)
    rel = np.linalg.norm(ac-py,axis=1)/np.linalg.norm(py,axis=1)
    print(L, 'max rel', rel.max(), 'median', np.median(rel))
# check deg60 vs full file at L50
m1=a.GrailModel.load(50); m2=a.GrailModel.load(50, path='data/gggrx_1200a_sha.tab')
print('coeff diff', np.abs(m1.C-m2.C).max(), np.abs(m1.S-m2.S).max())
