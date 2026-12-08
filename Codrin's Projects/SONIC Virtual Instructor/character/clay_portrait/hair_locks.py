"""Lift outlined portions of the source sculpture onto the measured curved scalp as closed clay forms."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.spatial import Delaunay

from character.clay_portrait.hair_masks import contours
from character.clay_portrait.hair_surface import unit,guided_relief,view_normal
from character.stylized.clay_fit import sample


# Center and local half-width at knots traced on original frontal/profile drawings.
# These include the narrow forehead curls that the object segmenter merges with
# their parent lock. Other locks use their full observed contours.
TRACES={
"clay-reverse-0":{
 "forehead_hook":[(293,96,2),(304,107,8),(316,122,8),(328,145,6.8),(329,163,5.2),(319,173,4.1),(307,168,.8)],
 "sickle_fringe":[(275,102,1),(262,113,8),(250,129,6.6),(244,149,4.5),(246,166,3.5),(254,179,2.1),(267,186,.5)],
 "inner_wisp":[(251,107,1),(239,118,7.7),(227,132,5.4),(222,150,3.5),(225,165,2.3),(235,177,.5)],
 "broken_fringe":[(229,111,1),(212,119,10),(199,132,8),(191,147,5.1),(188,161,2.6),(186,168,.45)],
 "outer_fringe":[(202,111,1),(182,118,9),(160,128,10),(146,141,7),(138,155,5.5),(138,167,3.0),(145,174,.5)],
 "part_wave":[(318,84,1),(306,90,6),(286,101,9),(264,102,11),(239,97,10),(210,88,8),(183,87,5),(165,92,.6)],
 },
"clay-reverse-2":{
 "profile_front_tip":[(243,131,1),(226,157,8),(220,180,9),(226,205,8),(241,224,5.5),(261,234,.6)],
 "near_sideburn":[(235,247,1),(235,266,7),(239,287,7.5),(244,307,6.4),(249,322,.6)],
 "under_ear":[(391,291,1),(388,317,12),(371,345,16),(352,372,12),(331,392,7),(316,400,1)],
 "nape_tip":[(417,340,1),(404,363,12),(385,385,13),(363,408,10),(341,425,6),(321,434,1)],
 },
"clay-right-2":{
 "opposite_sideburn":[(231,244,1),(232,267,6.5),(232,290,8.2),(234,308,5.5),(239,324,.7)],
 "loose_temple_sweep":[(242,159,1),(227,179,11),(208,196,13),(185,206,12),(159,210,8),(132,204,.6)],
 "ear_layer":[(149,277,1),(132,298,10),(122,328,11),(124,355,9),(133,378,5.5),(148,392,.6)],
 "nape_layer":[(68,301,1),(68,327,12),(78,354,13),(95,382,11),(115,403,8),(139,419,.6)],
 "swept_upper_temple":[(232,73,1),(216,84,9),(197,102,14),(179,127,17),(151,153,16),(119,171,12),(91,192,7),(72,208,.7)],
 "sculpted_side_wave":[(199,128,1),(186,144,11),(165,167,14),(142,189,16),(120,208,13),(101,220,8),(77,237,.8)],
 "lower_side_wave":[(178,182,1),(166,200,9),(145,221,13),(123,240,13),(99,257,10),(78,276,6),(65,285,.7)],
 },
"clay-reverse-3":{
 "rear_downward_turn":[(213,201,1),(199,232,14),(201,262,19),(213,294,15),(228,319,9),(237,348,.7)],
 "central_nape":[(291,288,1),(277,321,14),(259,350,17),(251,380,13),(258,411,7.4),(258,439,1)],
 "nape_left":[(164,306,1),(164,334,12),(177,356,13),(188,382,11),(196,405,7),(194,429,1)],
 "nape_right":[(352,303,1),(342,335,13),(327,363,12),(312,386,11),(301,413,6.5),(289,438,1)],
 },
"clay-crown-0":{
 "raised_parting":[(578,183,2),(564,166,12),(535,145,18),(504,128,22),(467,110,21),(425,96,17),(387,83,10),(356,81,1)],
 "middle_sweep":[(557,166,2),(531,161,13),(505,157,20),(470,162,23),(431,171,23),(395,173,20),(361,166,13),(325,153,1)],
 "folded_quiff":[(576,218,2),(558,236,13),(537,262,21),(506,283,24),(472,290,25),(432,279,20),(399,265,16),(367,251,9),(341,248,.9)],
 "short_part_side":[(588,208,1),(608,214,12),(628,231,15),(651,249,17),(676,267,12),(699,271,1)],
 "lifted_outer_wave":[(357,210,1),(333,214,10),(297,229,15),(265,251,16),(241,274,11),(216,284,8),(196,281,5),(184,264,1)],
 },
}


def trace_polygon(src):
    marks=np.asarray(src,dtype="f4")
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(marks[:,:2],axis=0),axis=1))]
    u=np.linspace(0,t[-1],max(28,round(t[-1]/1.9)))
    line=CubicSpline(t,marks[:,:2],axis=0,bc_type="natural")(u)
    widths=PchipInterpolator(t,marks[:,2])(u)
    across=unit(np.gradient(line,axis=0))[:,[1,0]]*[1,-1]
    return np.rint(np.concatenate((line+widths[:,None]*across,(line-widths[:,None]*across)[::-1]))).astype("i4")


@dataclass
class Lock:
    view: object
    label: str
    polygon: np.ndarray
    score: float
    occupancy: set
    authored: bool


def candidate(view,label,outline,scalp,authored):
    l,t,w,h=cv2.boundingRect(outline)
    contour=outline-[l-2,t-2]
    mask=cv2.fillPoly(np.zeros((h+4,w+4),"u1"),[contour.astype("i4")],1)
    y,x=np.nonzero(mask[::3,::3])
    if not len(y):
        return
    px=np.column_stack((x*3+l-2,y*3+t-2))
    confidence=sample(view.signed,px)>-3
    if confidence.mean()<(.50 if authored else .86):
        return
    d=scalp.cast(view,px)
    cosine=np.maximum(0,d@view.R[2])
    _,valid=scalp.projection(view)
    inside=sample(valid.astype("f4"),px)>.75
    if np.mean(cosine)<(.55 if authored else .52) or np.quantile(cosine,.15)<.27 or inside.mean()<.98:
        return
    a,p=scalp.angles(d)
    beyond=p-scalp.hairline(a)
    free_curl=authored and view.name=="clay-reverse-0"
    if not free_curl and (np.mean(beyond<.07)<.87 or np.quantile(beyond,.98)>.18):
        return
    az=np.floor((a+np.pi)/(2*np.pi)*150).astype(int)%150
    lat=np.clip((p/np.pi*95).astype(int),0,94)
    cells=set((lat*150+az).tolist())
    score=cosine.mean()+(.18 if view.name.startswith("clay-crown") else 0)
    if authored:
        score+=1.35
    return Lock(view,label,outline,score,cells,authored)


def observed_locks(scalp):
    options=[]
    for c in scalp.views:
        for name,path in TRACES.get(c.name,{}).items():
            obj=candidate(c,name,trace_polygon(path),scalp,True)
            if obj: options.append(obj)
        for i,poly in enumerate(contours(c.name)):
            area=cv2.contourArea(poly)
            _,_,w,h=cv2.boundingRect(poly)
            if not (.000082 < area/c.scale**2 < .0025) or min(w,h)<7:
                continue
            # The global hairstyle and semantic unions have very large breadth.
            if max(w,h)/c.scale>.105 or min(w,h)/c.scale>.053:
                continue
            obj=candidate(c,"lock_%02d"%i,poly,scalp,False)
            if obj: options.append(obj)
    options.sort(key=lambda o:o.score,reverse=True)
    accepted=[];occupied=set()
    for lock in options:
        cells=lock.occupancy
        if len(cells)<5:
            continue
        overlap=len(occupied&cells)/len(cells)
        if any(len(other.occupancy&cells)/min(len(other.occupancy),len(cells))>.64
               for other in accepted) or (overlap>.53 and not lock.authored):
            continue
        occupied|=cells
        accepted.append(lock)
    return list(reversed(accepted))


def trim_pinched_tips(triangles):
    """Keep one connected surface fan at each edge vertex of an extracted outline."""
    while len(triangles):
        sides=np.sort(np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]]),axis=1)
        edges,counts=np.unique(sides,axis=0,return_counts=True)
        rim=edges[counts==1].ravel()
        vertices,degree=np.unique(rim,return_counts=True)
        pinches=vertices[degree>2]
        if not len(pinches):
            return triangles
        keep=np.ones(len(triangles),bool)
        for vertex in pinches:
            ids=np.flatnonzero(np.any(triangles==vertex,axis=1))
            incident=triangles[ids]
            remaining=set(range(len(incident)))
            fans=[]
            while remaining:
                stack=[remaining.pop()]
                fan=set(stack)
                while stack:
                    current=stack.pop()
                    neighbors=set(incident[current])-{vertex}
                    adjacent={j for j in remaining if neighbors.intersection(incident[j])}
                    remaining-=adjacent
                    fan|=adjacent
                    stack.extend(adjacent)
                fans.append(fan)
            largest=max(fans,key=len)
            for fan in fans:
                if fan is not largest:
                    keep[ids[list(fan)]]=False
        if keep.all():
            raise ValueError("Unresolvable branch at the boundary of a lock")
        triangles=triangles[keep]
    return triangles


def solid(scalp,lock):
    view=lock.view
    l,t,w,h=cv2.boundingRect(lock.polygon)
    origin=np.array([l-3,t-3])
    original=cv2.fillPoly(np.zeros((h+6,w+6),"u1"),[(lock.polygon-origin).astype("i4")],1)
    soft=cv2.GaussianBlur(original.astype("f4"),(0,0),.75 if lock.authored else 1.5)
    mask=(soft>.49).astype("u1")
    clean,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not clean:return
    raw=cv2.approxPolyDP(max(clean,key=cv2.contourArea),.62,True)[:,0]+origin
    # Add edge samples on long sections to preserve curvature in world space.
    nxt=np.roll(raw,-1,axis=0)
    contour=[]
    ds=max(2.0,.0011*view.scale)
    for a,b in zip(raw,nxt):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/(2*ds))))
        contour.extend(a+(b-a)*k/n for k in range(n))
    contour=np.asarray(contour)
    distance=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    xs,ys=np.meshgrid(np.arange(ds,w+5,ds),np.arange(ds,h+5,ds))
    xs+=.5*ds*(np.arange(len(xs))%2)[:,None]
    interior=np.column_stack((xs.ravel(),ys.ravel()))
    interior=interior[sample(distance,interior)>ds*.68]+origin
    xy=np.concatenate((contour,interior))
    if len(xy)<9:
        return
    tri=Delaunay(xy).simplices
    test=tri[:,[0,1,2]]
    inside=sample(mask.astype("f4"),xy[test].mean(1)-origin)>.4
    for a,b in ((0,1),(1,2),(2,0)):
        inside &= sample(mask.astype("f4"),(xy[test[:,a]]+xy[test[:,b]])*.5-origin)>.38
    tri=trim_pinched_tips(tri[inside])
    if not len(tri):
        return
    used,indices=np.unique(tri,return_inverse=True)
    xy,tri=xy[used],indices.reshape(tri.shape)
    dirs=scalp.cast(view,xy)
    p=scalp.at(dirs)
    edge_ids=np.unique(np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1),axis=0)
    diff3=np.linalg.norm(np.diff(p[edge_ids],axis=1)[:,0],axis=1)
    diff2=np.linalg.norm(np.diff(xy[edge_ids],axis=1)[:,0],axis=1)/view.scale
    stretch=diff3/np.maximum(diff2,.0002)
    if np.quantile(stretch,.99)>6.5 or np.max(diff3)>.018:
        return
    width_map=sample(distance,xy-origin)
    maxwidth=max(2.,np.quantile(width_map,.98))
    body=np.sin(np.minimum(width_map/maxwidth,1)*np.pi*.50)**.69
    hmax=np.clip(.16*(2*maxwidth/view.scale),.0015,.0053)
    drawn=sample(view.gray-view.low,xy)
    gray=sample(view.gray,xy)
    bright=np.clip((gray-np.percentile(gray,41))/72,-.35,.7)
    profile=hmax*body*(1+.19*bright)
    profile+=body*np.clip(drawn*.000032,-.00075,.00067)
    # Free ends are separate, undercut solid leaves. The broader shoulder blends
    # into its cap while its neighbor's rim remains distinctly raised.
    baseoff=scalp.cap_radius(dirs)
    scalar=baseoff+.00060+profile
    outer=p+scalar[:,None]*dirs
    inner=p+(baseoff-.00090)[:,None] * dirs
    pts=np.vstack((outer,inner))
    # The oriented planar triangulation stays consistent through local grazing folds.
    normal=np.cross(outer[tri[:,1]]-outer[tri[:,0]],outer[tri[:,2]]-outer[tri[:,0]])
    if np.einsum("ij,ij->",normal,dirs[tri[:,0]])<0:
        tri=tri[:,[0,2,1]].copy()
    normals=view_normal(view,xy)
    if normals is not None:
        outer=guided_relief(outer,tri,dirs,normals,width_map<1.3,maxdisplace=.0011)
        pts[:len(outer)]=outer
    mesh_edges=np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
    _,idx,multiplicity=np.unique(np.sort(mesh_edges,axis=1),axis=0,return_index=True,return_counts=True)
    edge=mesh_edges[idx[multiplicity==1]]
    n=len(outer)
    border=np.vstack((np.column_stack((edge[:,1],edge[:,0],edge[:,0]+n)),
                      np.column_stack((edge[:,1],edge[:,0]+n,edge[:,1]+n))))
    faces=np.vstack((tri,tri[:,[0,2,1]]+n,border)).astype("i4")
    region={"clay-reverse-0":"forelock","clay-crown-0":"upper_sweep","clay-crown-1":"whorl",
            "clay-reverse-3":"nape","clay-right-3":"back_sweep","clay-reverse-2":"left_temple",
            "clay-right-2":"right_temple","clay-reverse-1":"left_wave","clay-right-1":"right_wave"}[view.name]
    h,w=view.rgb.shape[:2]
    uv=(xy+.5)/[w,h]
    uv=np.vstack((uv,uv))
    modulation=np.vstack((np.full((n,4),255,"u1"),np.tile([165,165,165,255],(n,1)).astype("u1")))
    return f"silver_{region}_{lock.label}",pts,faces,(view.name,uv,modulation)
