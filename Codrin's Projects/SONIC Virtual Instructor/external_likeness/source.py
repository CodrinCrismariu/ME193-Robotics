"""Read the generator's actual materials and scene transforms without re-meshing its surface."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image


@dataclass
class Part:
    name: str
    xyz: np.ndarray
    faces: np.ndarray
    uv: np.ndarray|None
    image: Image.Image|None
    rgba: np.ndarray
    vertex_color: np.ndarray|None


def read(source):
    import trimesh
    from pathlib import Path
    source=Path(source)
    scene=trimesh.load_scene(source,process=False,maintain_order=True)
    parts=[]
    for node in sorted(scene.graph.nodes_geometry):
        matrix,key=scene.graph.get(node)
        geometry=scene.geometry[key]
        if not isinstance(geometry,trimesh.Trimesh) or not len(geometry.faces):continue
        xyz=trimesh.transform_points(geometry.vertices,matrix).astype("f4")
        tri=np.asarray(geometry.faces,"i4").copy()
        if np.linalg.det(matrix[:3,:3])<0:tri=tri[:,[0,2,1]]
        vis=geometry.visual
        groups=np.zeros(len(tri),int)
        if vis.kind=="texture":
            material=vis.material
            if hasattr(material,"materials"):
                materials=list(material.materials);groups=np.asarray(vis.face_materials)
            else:materials=[material]
        else:materials=[None]
        for n,mat in enumerate(materials):
            faces=tri[groups==n];uv=tex=vc=None;rgba=np.ones(4)
            if not len(faces):continue
            if mat is not None:
                pbr=mat.to_pbr() if hasattr(mat,"to_pbr") else mat
                col=getattr(pbr,"baseColorFactor",None)
                if col is not None:rgba=np.asarray(col,dtype=float)/255.
                tex=getattr(pbr,"baseColorTexture",None)
                if tex is not None:
                    tex=tex.convert("RGBA")
                    uv=np.asarray(vis.uv,"f4") if vis.uv is not None else None
                    if uv is None:raise ValueError(f"Texture without UV coordinates on {node}.")
                elif source.suffix.lower() in (".glb",".gltf") and "color" in vis.vertex_attributes:
                    # Trimesh exposes glTF COLOR_0 on TextureVisuals when an
                    # untextured PBR material is present. Convert its linear
                    # colors to sRGB for the packed texture used by MuJoCo.
                    linear=np.asarray(vis.vertex_attributes["color"],dtype=float)/255
                    display=linear.copy()
                    display[:,:3]=np.where(linear[:,:3]<=.0031308,12.92*linear[:,:3],
                                          1.055*linear[:,:3]**(1/2.4)-.055)
                    vc=np.rint(np.clip(display,0,1)*255).astype("u1")
            elif vis.kind=="vertex":
                vc=np.asarray(vis.vertex_colors,"u1")
            elif vis.kind=="face":
                idx,remap=np.unique(faces,return_inverse=True)
                flat=faces.ravel()
                pts=xyz[flat]
                colors=np.repeat(np.asarray(vis.face_colors,"u1")[groups==n],3,axis=0)
                parts.append(Part(str(node),pts,np.arange(len(flat),dtype='i4').reshape(-1,3),None,None,rgba,colors))
                continue
            parts.append(Part(str(node)+(f" {n+1}" if len(materials)>1 else ""),xyz,faces,uv,tex,rgba,vc))
    if not parts:raise ValueError("Expected an external triangle mesh with faces. A Gaussian PLY needs a surface reconstruction first.")
    return parts


def vertex_colors(part):
    if part.vertex_color is not None:return part.vertex_color
    if part.image is None:return np.tile(np.rint(part.rgba*255).astype("u1"),(len(part.xyz),1))
    img=np.asarray(part.image);h,w=img.shape[:2]
    uv=(part.uv%1)*[w-1,h-1]
    color=img[(h-1-np.rint(uv[:,1])).astype(int),np.rint(uv[:,0]).astype(int)]
    return (color*part.rgba).clip(0,255).astype("u1")


def original_color_texture(part,faces):
    """Pack supplied vertex colors when the generator has no UV texture, preserving every corner."""
    if part.vertex_color is None:return part.uv,part.image,None
    count=len(faces)
    columns=int(np.ceil(np.sqrt(count)));tile=5 if columns*5<=4096 else 3
    rows=(count+columns-1)//columns
    raw=np.zeros((rows*tile,columns*tile,4),dtype="u1")
    col=part.vertex_color[faces].astype("f4")
    x=np.arange(count)%columns*tile;y=np.arange(count)//columns*tile
    for iy in range(tile):
        for ix in range(tile):
            a=np.clip((ix-.75)/(tile-2.5),0,1);b=np.clip((iy-.75)/(tile-2.5),0,1)
            if a+b>1:a,b=a/(a+b),b/(a+b)
            raw[y+iy,x+ix]=(col[:,0]*(1-a-b)+col[:,1]*a+col[:,2]*b).clip(0,255).astype("u1")
    # TextureVisuals uses lower-left UVs. Convert to MuJoCo rows at its SKN boundary.
    u=np.stack((x+1.25,x+tile-1.25,x+1.25),axis=1)/raw.shape[1]
    v=1.-np.stack((y+1.25,y+1.25,y+tile-1.25),axis=1)/raw.shape[0]
    return np.stack((u,v),axis=-1).reshape(-1,2),Image.fromarray(raw),faces.ravel()


def colorspace_factor(factor):
    linear=np.asarray(factor,dtype=float).copy()
    linear[:3]=np.where(linear[:3]<.0031308,12.92*linear[:3],1.055*linear[:3]**(1/2.4)-.055)
    return linear.clip(0,1)
