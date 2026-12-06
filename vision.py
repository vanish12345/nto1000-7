"""Измерения по камерам учебного макета. Все размеры в метрах."""
import math
from collections import Counter

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.qhull import QhullError

COLORS = {'black': 'исправен', 'brown': 'износ', 'red': 'дефект'}
# При взгляде на табличку: правая верхняя, левая верхняя, левая нижняя, правая нижняя.
SLOTS = [(0.60, 1.12), (-0.60, 1.12), (-0.60, 0.82), (0.60, 0.82)]


def rotation(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def project(points, camera, K):
    pos, axes = camera
    local = (np.asarray(points)-pos) @ axes
    pixels = local @ K.T
    return pixels[:, :2]/np.maximum(pixels[:, 2:], 0.001), local[:, 2]


def corners(mask):
    labels, _ = ndimage.label(ndimage.binary_dilation(mask,iterations=2))
    for i, patch in enumerate(ndimage.find_objects(labels), 1):
        if patch is None:
            continue
        yy, xx = patch
        if yy.start == 0 or xx.start == 0 or yy.stop == mask.shape[0] or xx.stop == mask.shape[1]:
            continue
        if min(yy.stop-yy.start, xx.stop-xx.start) < 6:
            continue
        v, u = np.where((labels[patch] == i) & mask[patch])
        if len(v) < 35:
            continue
        points = np.column_stack((u+xx.start, v+yy.start))
        try:
            poly = points[ConvexHull(points).vertices].astype(float)
        except QhullError:
            continue
        # Убираем мелкие ступеньки пиксельной границы, оставляем четыре угла.
        while len(poly)>4:
            a = poly - np.roll(poly,1,axis=0)
            b = np.roll(poly,-1,axis=0) - poly
            poly = np.delete(poly,np.argmin(abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])),axis=0)
        if len(poly)==4:
            yield poly


def read_sign(quad, camera, K):
    top, bottom = np.split(quad[np.argsort(quad[:,1])], 2)
    uv = np.vstack((top[np.argsort(top[:,0])], bottom[np.argsort(bottom[:,0])]))
    pos, axes = camera
    rays = np.column_stack((uv,np.ones(4))) @ np.linalg.inv(K).T @ axes.T
    heights = np.array([.70,.70,.50,.50])
    if np.min(abs(rays[:,2])) < .02:
        return
    distances = (heights-pos[2])/rays[:,2]
    if min(distances)<=0 or max(distances)>9:
        return
    xy = (pos+distances[:,None]*rays)[:,:2]
    side = (xy[1]+xy[3]-xy[0]-xy[2])/2
    if not .07 < np.linalg.norm(side) < .38:
        return
    def square(params):
        x,y,a = params
        r = np.array([math.cos(a),math.sin(a)])
        return np.column_stack(([x,y] + np.array([[-.1],[.1],[-.1],[.1]])*r, heights))
    def error(params):
        return (project(square(params),camera,K)[0]-uv).ravel()
    fit = least_squares(error,[*xy.mean(axis=0), math.atan2(side[1],side[0])], max_nfev=18)
    if np.max(abs(fit.fun))>2.6:
        return
    x,y,a=fit.x
    normal=np.array([math.sin(a),-math.cos(a)])
    if (pos[:2]-[x,y]) @ normal < .20:
        return
    return np.array([x,y])-.2505*normal,normal


def masks(bgr):
    b,g,r=np.moveaxis(bgr.astype(np.int16),2,0)
    blue=(b>65)&(b>1.5*g)&(b>1.65*r)
    red=(r>70)&(r>1.9*g)&(r>2*b)&(g < 0.58*r)&((g-b)<.14*(r-b))
    brown=(r>35)&(g>.21*r)&(g<.8*r)&(g>1.2*b)&(g-b>=.14*(r-b))&~red
    black=(np.maximum.reduce([b,g,r])<76)&(np.maximum.reduce([b,g,r])-np.minimum.reduce([b,g,r])<20)
    return blue,{'red':red,'brown':brown,'black':black}


class Survey:
    def __init__(self):
        self.towers=[]

    def observe(self,bgr,camera,K):
        blue,colors=masks(bgr)
        for quad in corners(blue):
            found=read_sign(quad,camera,K)
            if found is None:
                continue
            xy,n=found
            if np.any(abs(xy)>6.05):
                continue
            # Соседние реальные опоры разделены минимум одним метром.
            tower=min(self.towers, key=lambda t: np.linalg.norm(t['xy']-xy), default=None)
            if tower is not None and np.linalg.norm(tower['xy']-xy)>=.65:
                tower=None
            if tower is None:
                if len(self.towers)>=3:
                    # Неподтверждённая табличка не должна занимать место третьей опоры.
                    tower=next((t for t in self.towers if len(t['samples'])<2),None)
                    if tower is None:
                        continue
                    tower.update(xy=xy,n=n,samples=[],votes=[Counter() for _ in SLOTS])
                else:
                    tower={'id':len(self.towers)+1,'xy':xy,'n':n,'samples':[],
                           'votes':[Counter() for _ in SLOTS]}
                    self.towers.append(tower)
            if np.dot(tower['n'],n)<.4:
                continue
            tower['samples']=(tower['samples']+[(xy,n)])[-30:]
            pts,dirs=zip(*tower['samples'])
            tower['xy']=np.median(pts,axis=0)
            n=np.mean(dirs,axis=0)
            tower['n']=n/np.linalg.norm(n)

        h,w=bgr.shape[:2]
        candidates=[]
        for t in self.towers:
            xy,n=t['xy'],t['n']
            delta=camera[0][:2]-xy
            distance=np.linalg.norm(delta)
            if not 0.6<distance<6 or abs(delta@n)<.38*distance:
                continue
            right=np.array([-n[1],n[0]])
            pixels,depth=project([[*(xy+dx*right),z] for dx,z in SLOTS],camera,K)
            for k,((u,v),d) in enumerate(zip(pixels,depth)):
                if d>.5:
                    candidates.append((t,k,u,v,d))
        for t,k,u,v,d in candidates:
            # Ближний изолятор может заслонять дальний, особенно вдоль линии.
            if any(d0<d-.25 and abs(u-u0)<K[0,0]*.1/d0 and abs(v-v0)<K[1,1]*.13/d0
                   for _,_,u0,v0,d0 in candidates):
                continue
            rx=max(2,int(K[0,0]*.045/d)); ry=max(2,int(K[1,1]*.052/d))
            x,y=int(round(u)),int(round(v))
            if x-rx<0 or y-ry<0 or x+rx>=w or y+ry>=h:
                continue
            scores={c:float(mask[y-ry:y+ry+1,x-rx:x+rx+1].mean()) for c,mask in colors.items()}
            a,b=sorted(scores,key=scores.get,reverse=True)[:2]
            if scores[a]>.32 and scores[a]-scores[b]>.12:
                t['votes'][k][a]+=1

    def records(self):
        rows=[]
        for t in self.towers:
            if len(t['samples'])<2:
                continue
            for k,votes in enumerate(t['votes'],1):
                if not votes:
                    continue
                color,count=votes.most_common(1)[0]
                if count<2 or count<.55*sum(votes.values()):
                    continue
                rows.append(dict(tower=t['id'], x=round(float(t['xy'][0]),3),
                                 y=round(float(t['xy'][1]),3), position=k,
                                 color=color,state=COLORS[color]))
        return rows
