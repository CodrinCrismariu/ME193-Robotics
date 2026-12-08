"""Sculpt the brow hoods, infraorbital folds and nasolabial planes on the fitted surface."""
import numpy as np
from character.stylized.geometry import tube

def face_details(parts,v,tri,lm):
    surf=v[tri]
    def depth(x,y):
        A=surf[:,0,:2];u=surf[:,1,:2]-A;w=surf[:,2,:2]-A;p=np.array([x,y])-A
        det=u[:,0]*w[:,1]-u[:,1]*w[:,0]
        safe=np.where(abs(det)>1e-11,det,1.)
        b=(p[:,0]*w[:,1]-p[:,1]*w[:,0])/safe;c=(u[:,0]*p[:,1]-u[:,1]*p[:,0])/safe
        ok=(abs(det)>1e-11)&(b>=-.001)&(c>=-.001)&(b+c<=1.001)
        if not ok.any():
            return v[np.argmin(((v[:,:2]-[x,y])**2).sum(1)),2]
        z=surf[:,0,2]+b*(surf[:,1,2]-surf[:,0,2])+c*(surf[:,2,2]-surf[:,0,2])
        return z[ok].max()
    def sculpt(name,xy,color,radii,offset=.00022,flat=.55):
        path=np.array([[x,y,depth(x,y)+offset] for x,y in xy])
        sv,sf=tube(path,radii,flat=flat,steps=42,sides=9)
        parts.add(name,color,sv,sf,shine=.06,gloss=.13)
    dark=[.655,.475,.389,1];pale=[.841,.658,.531,1];soft=[.738,.544,.443,1]
    for sign,lowid,outerid,innerid in ((1,374,263,362),(-1,145,33,133)):
        low=lm[lowid][1];inner=lm[innerid][1];outer=lm[outerid][1]
        # Soft orbital bag and fine upper hood have asymmetric heights from the identity fit.
        xy=np.array([[.016,inner-.002],[.021,low-.003],[.031,low-.0056],
                     [.040,low-.0051],[.049,outer-.0032],[.054,outer-.0022]])
        xy[:,0]*=sign
        sculpt("soft_orbital_folds",xy,soft,[.0001,.00053,.00076,.00055,.0001],flat=.48)
        q=xy.copy();q[:,1]+=.0011
        sculpt("raised_orbital_planes",q,pale,[.00015,.00115,.00135,.00065,.00013],offset=.00013,flat=.52)
        hood=np.array([[.016,inner+.002],[.021,.0277],[.030,.0316],[.040,.0319],[.048,outer+.0017]])
        hood[:,0]*=sign
        sculpt("eyelid_hood",hood,soft,[.00018,.00065,.00092,.00058,.00010],flat=.58)
        # Nasal-alar to mouth-corner fold, with the padded light-facing plane beside it.
        tip=lm[291 if sign>0 else 61]; h=tip[1]
        xy=np.array([[.012,-.022],[.017,-.028],[.021,-.036],[abs(tip[0])+.001,h-.0005],
                     [.029,h-.008],[.026,h-.013]])
        xy[:,0]*=sign
        sculpt("smile_crease",xy,soft,[.00012,.00053,.00083,.00069,.00013],flat=.40)
        q=xy.copy();q[:,0]+=sign*.0015;q[:,1]+=.00055
        sculpt("smile_plane",q,pale,[.00012,.00118,.00118,.00080,.00011],offset=.00014,flat=.49)
        xy=np.array([[.0037,.040],[.0040,.046],[.0054,.052],[.0067,.055]])
        xy[:,0]*=sign
        sculpt("brow_furrows",xy,soft,[.0001,.00051,.00047,.0001],flat=.42)
        for rise in (-.0003,.0030):
            x=np.array([[.045,outer],[.050,outer-.0002+rise],[.055,outer+.0005+rise]])
            x[:,0]*=sign
            sculpt("temple_lines",x,soft,[.00005,.00033,.00007],flat=.48)
    for h,w in ((.058,.030),(.067,.034)):
        x=np.linspace(-w,w,12)
        y=h+.0025*(x/w)**2+.00085*np.sin(x*113)
        sculpt("forehead_crease",list(zip(x,y)),[.748,.563,.455,1],[.00005,.00045,.00048,.00028,.00005],flat=.45)

