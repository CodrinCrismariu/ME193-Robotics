"""Sculpt short, layered silver hair as a shaped scalp and independently tapered clay locks."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from character.stylized.geometry import grid, unit

# Muted silver with a warm, darker root and a lighter dry-brushed surface.
COLORS=[[.43,.405,.365,1],[.508,.482,.440,1],[.585,.561,.517,1],
        [.653,.633,.592,1],[.711,.692,.653,1]]
CTR=np.array([0.,.024,-.031])

class Scalp:
    def __init__(self, v, faces):
        sample=np.vstack([v,v[faces].mean(1)])
        vals=sample-CTR
        good=(sample[:,1]>-.065)&(np.linalg.norm(vals,axis=1)>.04)
        self.directions=unit(vals[good]);self.radius=np.linalg.norm(vals[good],axis=1)
        self.tree=cKDTree(self.directions)

    def point(self,d,lift=0):
        d=unit(np.asarray(d)).reshape(-1,3)
        dist,ind=self.tree.query(d,k=12)
        wt=1/(.004+dist)**2
        radius=(self.radius[ind]*wt).sum(1)/wt.sum(1)
        theta=np.arctan2(d[:,0],d[:,2])
        phi=np.arccos(np.clip(d[:,1],-1,1))
        # Crown and the lifted wave broaden the contour. The temple and nape stay close.
        crown=.0038*np.exp(-((phi-.32)/.55)**2)
        sweep=.0089*np.exp(-((theta+.40)/.82)**2-((phi-.60)/.48)**2)
        temporal=.0023*np.exp(-((abs(theta)-1.44)/.45)**2-((phi-1.29)/.45)**2)
        part=np.exp(-((d[:,0]-.26)/.069)**2)*np.clip((d[:,1]-.56)/.24,0,1)
        volume=.0021+crown+sweep+temporal-.0023*part
        return CTR+d*(radius+volume+np.broadcast_to(lift,(len(d),)))[:,None]

    def boundary(self,a):
        s=(a+np.pi)%(2*np.pi)-np.pi
        angle=abs(s)
        # M-shaped recession outside the forelock. A small irregularity breaks the scalp edge.
        phi=np.interp(angle,[0,.22,.46,.68,.88,1.04,1.17,1.26,1.46,1.69,1.92,2.32,np.pi],
                            [.975,.99,.93,.99,1.10,1.29,1.52,1.68,1.41,1.39,1.59,1.93,2.09])
        uneven=(.023*np.sin(8*s+.6)+.020*np.sin(15*s)+.009*np.cos(29*s))*np.exp(-(angle/1.35)**2)
        return phi+uneven

    @staticmethod
    def direction(a,p):
        return np.stack(np.broadcast_arrays(np.sin(p)*np.sin(a),np.cos(p),
                                            np.sin(p)*np.cos(a)),axis=-1)

    def lock(self,parts,color,controls,width,height,loft=0.,ridge=True):
        """Flatten a twisted oval around a 3-D spline. Ends narrow and curve away from the contour."""
        t=np.linspace(0,1,39)
        keys=np.linspace(0,1,len(controls))
        line=unit(CubicSpline(keys,np.stack(controls),axis=0,bc_type="natural")(t))
        phase=3.7*controls[-1][0]+2.5*controls[0][2]
        # Form a slight S-shaped sweep within each lock. It reaches the two observed end directions exactly.
        sway=np.sin(2*np.pi*t+.7*phase)*np.sin(np.pi*t)**1.25
        across=unit(np.cross(np.gradient(line,axis=0),line))
        line=unit(line+(.034+.018*np.cos(phase))*sway[:,None]*across)
        normal=line
        crown=np.sin(np.pi*t)**.87
        loft=loft*crown*(.46+1.15*t)
        base=self.point(line,loft)
        tangent=unit(np.gradient(base,axis=0)); lateral=unit(np.cross(tangent,normal))
        # The broad portion of a clump is displaced forward of its root, like a pressed leaf of clay.
        envelope=(np.sin(np.pi*np.clip(t,.008,.992))**.68)*(.83+.33*t)
        angle=np.linspace(0,2*np.pi,18,endpoint=False)
        across=np.cos(angle)
        above=np.sin(angle)
        # A barely raised central ridge and a side crease; all are part of the model surface.
        relief=above.copy()
        if ridge:
            relief+=.10*np.exp(-((across-.15)/.17)**2)*np.maximum(0,above)
            relief-=.08*np.exp(-((across+.41)/.14)**2)*np.maximum(0,above)
        twist=(.17+.07*np.cos(phase))*np.sin(1.4*np.pi*t-.28*phase)
        side=unit(lateral*np.cos(twist)[:,None]+normal*np.sin(twist)[:,None])
        up=unit(np.cross(side,tangent))
        sign=np.sign(np.sum(up*normal,axis=1));up*=sign[:,None]
        verts=(base[:,None]+(width*envelope)[:,None,None]*side[:,None]*across[None,:,None]
               +(height*envelope)[:,None,None]*up[:,None]*relief[None,:,None])
        n=len(t);m=len(angle)
        faces=grid(n,m,True).tolist()
        faces.extend((0,j+1,j) for j in range(1,m-1))
        faces.extend(((n-1)*m,(n-1)*m+j,(n-1)*m+j+1) for j in range(1,m-1))
        parts.add("silver_lock_"+str(color),COLORS[color],verts,np.array(faces),shine=.050,gloss=.105)
        # Narrow dry-brush marks follow the curved surface of each independent lock.
        for j,u in enumerate((-.45,.22)):
            u=u+.09*np.sin(t*4+phase+j)
            crown_y=np.sqrt(1.-u*u)
            path=(base+(width*envelope*u)[:,None]*side+
                  (height*envelope*(crown_y+.046))[:,None]*up)
            radius=(.00019+.00013*(color>=2))*np.sin(np.pi*np.clip(t,.001,.999))**.7
            circ=np.linspace(0,2*np.pi,6,endpoint=False)
            brushed=(path[:,None]+radius[:,None,None]*(side[:,None]*np.cos(circ)[None,:,None]+
                      up[:,None]*.65*np.sin(circ)[None,:,None]))
            shade=np.array(COLORS[color]);shade[:3]=np.minimum(1,shade[:3]+(.052 if j else .018))
            parts.add("silver_brush_"+str(color)+"_"+str(j),shade.tolist(),brushed,
                      grid(len(path),len(circ),True),shine=.07,gloss=.13)

def make_hair(parts,v,faces):
    scalp=Scalp(v,faces)
    n,m=58,132
    a=np.linspace(-np.pi,np.pi,m,endpoint=False)
    p=np.linspace(.0008,1,n)[:,None]*scalp.boundary(a)[None,:]
    d=scalp.direction(a[None,:],p)
    top=scalp.point(d.reshape(-1,3)).reshape(n,m,3)
    edge=top[-1]-.0032*d[-1]
    parts.add("silver_hair_cap",COLORS[1],np.concatenate((top,edge[None])).reshape(-1,3),
              grid(n+1,m,True),shine=.045,gloss=.09,outward=CTR)
    rng=np.random.default_rng(5417)
    def pt(a,p):
        return scalp.direction(float(a),float(p))
    def strand(seq,color,w,h,loft):
        scalp.lock(parts,color,[pt(*x) for x in seq],w,h,loft)
    # The nape is layered upward. Adjacent locks have different roots and curl in small groups.
    for i,a in enumerate(np.linspace(1.32,5.07,19)):
        ae=(a+np.pi)%(2*np.pi)-np.pi
        pe=float(scalp.boundary(ae))+rng.uniform(-.02,.115)
        swing=.24+.29*np.sin(1.72*a+1.08)
        start_p=.78+.20*np.cos(2.35*a)
        seq=[(a-.37,start_p),(a-.25,(start_p+pe)*.45),
             (a+swing*.35,pe*.77),(a+swing*.88,pe*.91),(a+swing*.63,pe)]
        strand(seq,[1,2,2,1,2,3][i%6],rng.uniform(.0065,.011),rng.uniform(.002,.0032),.0016)
    # Curved layers around the back and down each temple. One side is shorter at the part.
    for i in range(29):
        a=1.05+3.96*i/28
        ae=(a+np.pi)%(2*np.pi)-np.pi
        amp=.22+.26*np.sin(1.37*a+.47)
        pend=float(scalp.boundary(ae))-.22+rng.uniform(-.13,.19)
        root=.19+.16*np.cos(1.34*a+.28)
        seq=[(a-.59,root),(a-.42,.55),(a-.15,.71*pend),
             (a+.14+amp,pend-.18),(a+amp,pend)]
        strand(seq,[2,3,1,2,2,3,2][i%7],rng.uniform(.0067,.0108),rng.uniform(.0023,.0042),rng.uniform(.0009,.0031))
    # The larger front sweep crosses the part, breaks at the hairline and curls back at its tips.
    # Several locks extend below the irregular scalp: its perimeter never reads as a straight band.
    frontal=[
        ([(.50,.48),(.30,.47),(-.14,.60),(-.60,.87),(-.92,1.12),(-.84,1.26)],.0090,.0039,.0045,3),
        ([(.43,.53),(.26,.56),(-.09,.68),(-.52,.82),(-.78,1.10),(-.89,1.18)],.0098,.0040,.0041,2),
        ([(.47,.56),(.31,.63),(.02,.70),(-.35,.80),(-.51,1.02),(-.75,1.13)],.0092,.0043,.0054,3),
        ([(.49,.60),(.34,.68),(.05,.76),(-.20,.89),(-.24,1.08),(-.41,1.15)],.0086,.0039,.0046,2),
        ([(.49,.63),(.39,.72),(.16,.80),(-.07,.89),(-.10,1.03),(-.27,1.10)],.0067,.0036,.0047,3),
        ([(.46,.64),(.39,.75),(.20,.82),(.10,.90),(.12,1.035),(.035,1.12)],.0057,.0032,.0045,3),
        ([(.44,.59),(.42,.70),(.34,.79),(.27,.86),(.30,.95),(.40,1.04)],.0061,.0033,.0051,2),
        ([(.48,.60),(.56,.66),(.54,.80),(.51,.89),(.56,.98),(.55,1.12)],.0056,.0027,.0056,3),
        ([(.49,.69),(.53,.78),(.52,.89),(.57,.995),(.58,1.09),(.50,1.16)],.0033,.0017,.0045,2),
        ([(.23,.44),(-.13,.48),(-.62,.62),(-.96,.84),(-1.16,1.03),(-1.24,1.31)],.0107,.0044,.0044,2),
        ([(.15,.32),(-.36,.41),(-1.00,.65),(-1.25,.86),(-1.27,1.04),(-1.44,1.26)],.0094,.0046,.0047,3),
        ([(-.36,.25),(-.72,.50),(-1.25,.72),(-1.43,.91),(-1.54,1.18),(-1.66,1.32)],.0107,.0044,.0055,2),
        ([(.61,.43),(.65,.57),(.85,.70),(1.02,.82),(1.03,.98),(1.26,1.16)],.0098,.0036,.0048,3),
        ([(.62,.54),(.69,.65),(.85,.82),(.91,.97),(1.03,1.09),(1.12,1.30)],.0094,.0033,.0042,2),
        ([(.58,.63),(.66,.77),(.75,.89),(.82,1.035),(.97,1.14),(1.05,1.33)],.0087,.0033,.0038,3),
        ([(.85,.39),(.99,.55),(1.15,.69),(1.32,.84),(1.42,1.02),(1.54,1.24)],.0114,.0044,.0063,2),
        ([(.91,.31),(1.12,.47),(1.32,.61),(1.48,.73),(1.61,.93),(1.75,1.11)],.0107,.0039,.0067,3),
    ]
    for seq,w,h,loft,color in frontal:
        strand(seq,color,w,h,loft)
    # Sideburns sweep down and outward in front of the helix.
    for s in (-1,1):
        for i in range(5):
            a=1.01+.102*i
            seq=[(s*(a-.30),.72+.05*i),(s*(a-.24),.95+.04*i),
                 (s*(a-.12),1.18+.025*i),(s*(a+.05),1.32+.023*i),
                 (s*(a+.17),min(1.63,float(scalp.boundary(s*(a+.17)))+.06))]
            strand(seq,[2,3,2,1,2][i],.0069-.00025*i,.0033-.0001*i,.0032)
    return scalp
