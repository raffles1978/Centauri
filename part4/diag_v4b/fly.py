import numpy as np, spiceypy as sp, json, benchmark_v4b as bb, pilot_field_v4b as b
ETP=float(np.load('plot_data_v4b.npz')['perigee_et'])
RP=json.load(open('benchmark_v4b_results.json'))['trajectory_B']['design_perilune_radius_km']
s0,T=bb.flyby_ic(ETP,RP)
X=np.array(sp.sxform('J2000','MOON_PA',ETP))
st=X@s0
print('4b flyby PA pos',st[:3],' body-relative vel',st[3:], ' inertial vel in PA axes',X[:3,:3]@s0[3:])
# inertial elements in PA axes
r=st[:3]; v=X[:3,:3]@s0[3:]
h=np.cross(r,v); print('inertial incl in PA',np.degrees(np.arccos(h[2]/np.linalg.norm(h))))
h2=np.cross(r,st[3:]); print('body-relative incl',np.degrees(np.arccos(h2[2]/np.linalg.norm(h2))))
