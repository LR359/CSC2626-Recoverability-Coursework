"""Project executed 3D bodies into the actual CARLA dashcam; compare source boxes."""
import json,gzip,math
from pathlib import Path
import numpy as np
from .runtime import BASE,write
# Manual rear-body annotations on exact full-resolution source frames (1280x720).
# Several lower edges meet the source HUD; use WIDTH, not height, as the size proxy.
SOURCE_RIGHT_BOXES={
 '0.0':[681,500,723,538], '1.5':[699,495,759,550],
 '2.5':[651,495,732,571], '3.5':[600,477,723,603],
 '4.0':[592,456,766,636], '4.5':[610,453,833,650],
 '5.5':[579,480,784,650], '6.0':[605,489,791,650]}

def project(state,camera):
    points=np.array([p+[1.] for p in state['vertices_world']]);q=(np.array(camera['world_to_camera'])@points.T).T
    if min(q[:,0])<=.1:return None
    f=camera['width']/(2*math.tan(math.radians(camera['fov'])/2))
    u=camera['width']/2+f*q[:,1]/q[:,0];v=camera['height']/2-f*q[:,2]/q[:,0]
    return [float(min(u)),float(min(v)),float(max(u)),float(max(v))]

def measure(tag):
    p=BASE/'runs'/tag;rows=[json.loads(x) for x in gzip.open(p/'trace.jsonl.gz','rt')];byframe={r['frame']:r for r in rows};cams=json.loads((p/'camera_geometry.json').read_text())['dashcam'];samples=[]
    for t,source in SOURCE_RIGHT_BOXES.items():
        c=min(cams,key=lambda x:abs(x['time_s']-float(t)));r=byframe[c['frame']];box=project(r['actors']['right_lead_suv'],c)
        box=[v*(1280/c['width'] if i%2==0 else 720/c['height']) for i,v in enumerate(box)]
        width=box[2]-box[0];sw=source[2]-source[0]
        samples.append(dict(source_time_s=float(t),simulation_time_s=c['time_s'],source_box=source,carla_box=box,source_width_px=sw,carla_width_px=width,width_ratio=width/sw))
    result=dict(tag=tag,annotation_scope='Manual source body boxes, about +/-4 px; actual CARLA projected 3D body boxes. CARLA coordinates normalized to source 1280x720. Width is a visual matching criterion, not metric depth ground truth.',samples=samples)
    write(p/'visual_metrics.json',result);print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    import sys
    measure(sys.argv[1])
