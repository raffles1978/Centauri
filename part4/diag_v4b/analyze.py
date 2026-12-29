import numpy as np
D=np.load('diag_v4b/sweep.npy',allow_pickle=True).item()
def ll(P):
    r=np.linalg.norm(P,axis=1); return np.degrees(np.arctan2(P[:,1],P[:,0])),np.degrees(np.arcsin(P[:,2]/r)),r
def rms(a,b):
    d=np.linalg.norm(a-b,axis=1)*1000; return np.sqrt(np.mean(d**2))
cases=[('4a',O) for O in [0,45,90,135,180,225,270,315]]+[('4b',l) for l in [0,45,90,135,180,225,270,315]]+[('4aF',),('4bF',)]
for c in cases:
    ref=D[repr((c,'direct'))]
    lon,lat,r=ll(ref)
    i=r.argmin()
    extra=''
    if c[0].endswith('F'):
        extra=' perilune alt %.1f lon %.1f lat %.1f'%(r[i]-1738,lon[i],lat[i])
    else:
        # ascending node lon: equator crossings going north
        k=np.where((lat[:-1]<0)&(lat[1:]>=0))[0]
        extra=' start lon %.1f; asc-node lons %s'%(lon[0],np.round(lon[k][:4],0))
    print(c, ' '.join('%s %.2f m'%(m,rms(D[repr((c,m))],ref)) for m in ['m_tri','m_cub','f_cub']), extra, 'alt range %.1f-%.1f'%(r.min()-1738,r.max()-1738))
