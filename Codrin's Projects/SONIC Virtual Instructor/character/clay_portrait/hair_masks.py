"""Extract the scalp boundary of the supplied multiview clay illustration without altering its colors."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from character.clay_portrait.hair_guides import OUT,VIEWS
from character.stylized.clay_views import CANDIDATE

# The lower edges of the drawn hairstyle, in the original panels' pixels. The outer
# contour comes from the supplied matte. GrabCut and SAM refine these coarse routes.
EDGES={
 "clay-reverse-0":[(480,280),(413,288),(396,307),(378,327),(365,318),(356,222),(342,158),(321,117),(301,116),(329,155),(325,174),(306,170),(314,164),(300,119),(273,119),(248,145),(250,167),(266,185),(247,174),(239,153),(244,127),(229,139),(226,161),(239,179),(224,172),(214,144),(218,129),(194,144),(185,171),(184,153),(186,132),(151,148),(141,174),(134,165),(134,148),(121,180),(120,263),(117,323),(102,322),(88,295),(63,296),(0,271)],
 "clay-reverse-1":[(480,290),(427,317),(401,363),(367,410),(321,443),(317,412),(351,365),(365,320),(352,293),(328,294),(325,324),(307,330),(301,304),(292,249),(294,198),(291,153),(280,127),(252,121),(239,128),(240,156),(235,173),(214,177),(201,169),(223,171),(230,153),(225,124),(181,132),(141,141),(110,166),(83,173),(78,197),(67,220),(60,207),(0,208)],
 "clay-reverse-2":[(480,325),(446,358),(410,423),(361,446),(318,445),(310,408),(339,375),(341,347),(333,304),(315,278),(292,280),(268,310),(253,332),(237,321),(230,304),(230,276),(218,240),(206,216),(213,178),(233,147),(250,132),(218,124),(187,128),(171,142),(168,162),(157,178),(141,184),(130,178),(153,174),(161,149),(161,130),(122,145),(107,175),(96,188),(84,180),(85,156),(74,183),(64,170),(0,156)],
 "clay-right-2":[(480,181),(373,188),(365,167),(354,135),(337,127),(312,128),(302,137),(296,156),(302,174),(320,187),(300,185),(284,171),(276,148),(282,128),(262,140),(248,162),(239,217),(242,289),(242,325),(227,330),(218,306),(213,299),(202,312),(197,285),(178,278),(161,286),(152,315),(150,356),(168,383),(181,400),(162,414),(159,442),(141,448),(99,418),(61,395),(35,342),(0,312)],
 "clay-right-1":[(480,190),(383,209),(373,189),(366,163),(355,139),(351,125),(337,117),(326,126),(327,153),(340,180),(328,175),(320,158),(314,130),(318,119),(294,127),(260,123),(238,143),(231,161),(238,179),(263,189),(239,188),(221,175),(215,156),(221,135),(199,148),(188,170),(179,213),(177,271),(174,322),(161,323),(151,296),(136,280),(112,278),(90,288),(82,321),(91,352),(112,387),(142,403),(152,404),(150,441),(125,428),(94,397),(64,355),(40,300),(0,250)],
 "clay-reverse-3":[(480,280),(419,306),(391,333),(373,358),(358,395),(343,423),(322,438),(292,447),(264,451),(235,448),(211,439),(194,450),(166,426),(148,386),(134,351),(114,326),(91,297),(0,275)],
 "clay-right-3":[(480,152),(402,170),(395,185),(391,221),(379,248),(382,273),(372,301),(363,324),(353,327),(350,295),(338,282),(320,297),(308,320),(305,364),(291,389),(277,414),(253,431),(216,446),(201,458),(177,448),(153,444),(115,422),(81,396),(52,352),(0,320)],
 "clay-crown-0":[(887,313),(688,401),(655,425),(637,453),(621,429),(618,402),(606,340),(595,290),(584,268),(573,263),(580,298),(596,339),(595,360),(581,375),(554,376),(544,363),(566,366),(577,353),(572,331),(552,292),(538,272),(512,302),(485,328),(464,359),(460,386),(464,402),(496,412),(468,407),(446,396),(429,374),(431,351),(449,320),(423,347),(403,380),(395,375),(396,352),(409,327),(382,350),(371,375),(368,368),(372,343),(337,346),(317,361),(298,366),(294,353),(281,370),(277,420),(274,465),(259,482),(252,466),(252,438),(230,433),(219,411),(191,392),(0,325)],
 "clay-crown-1":[(887,435),(703,454),(675,483),(652,508),(626,545),(605,566),(583,592),(560,610),(537,635),(500,648),(461,661),(427,648),(397,648),(361,632),(336,617),(319,604),(294,570),(272,550),(248,518),(232,495),(212,480),(185,445),(0,429)]
}


def contours(view):
    file=OUT/"observations"/(view+".npz")
    if not file.is_file():
        return []
    with np.load(file) as data:
        return np.split(data["coords"],np.cumsum(data["lengths"])[:-1])


def main():
    folder=OUT/"masks"
    folder.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    for name in VIEWS:
        data=np.load(CANDIDATE/"views"/(name+".npz"))
        rgb=data["rgb"]
        fg=data["labels"]>0
        guide=np.zeros(fg.shape,"u1")
        route=np.array([(0,0),(rgb.shape[1],0),*EDGES[name]],dtype="i4")
        cv2.fillPoly(guide,[route],1)
        prior=guide.astype(bool)&fg
        spread=ndi.binary_dilation(prior,iterations=max(5,round(rgb.shape[1]*.035)))
        core=ndi.binary_erosion(prior,iterations=max(2,round(rgb.shape[1]*.006)))
        seeds=np.full(prior.shape,cv2.GC_BGD,"u1")
        seeds[spread&fg]=cv2.GC_PR_BGD
        seeds[prior]=cv2.GC_PR_FGD
        seeds[core]=cv2.GC_FGD
        cv2.setRNGSeed(9)
        result,_,_=cv2.grabCut(rgb,seeds,None,None,None,4,cv2.GC_INIT_WITH_MASK)
        mask=((result==cv2.GC_PR_FGD)|(result==cv2.GC_FGD))&fg
        best_iou=.70
        for polygon in contours(name):
            tmp=np.zeros(mask.shape,"u1")
            cv2.fillPoly(tmp,[polygon],1)
            active=tmp.astype(bool)
            inter=(active&prior).sum()
            if inter==0:
                continue
            iou=inter/(active|prior).sum()
            if iou > best_iou:
                mask=active&fg
                best_iou=iou
        mask=ndi.binary_fill_holes(ndi.binary_closing(mask,iterations=1))
        labs,n=ndi.label(mask)
        area=np.bincount(labs.ravel()); area[0]=0
        mask=(labs==np.argmax(area))
        Image.fromarray(mask.astype("u1")*255).save(folder/(name+".png"))
        overlay=rgb.copy()
        overlay[~mask]=(overlay[~mask].astype("f4")*.27).astype("u1")
        out=Image.fromarray(overlay);out.thumbnail((480,480));out.save(folder/(name+".jpg"),quality=94)
        print(name,int(mask.sum()),flush=True)


if __name__=="__main__":
    main()
