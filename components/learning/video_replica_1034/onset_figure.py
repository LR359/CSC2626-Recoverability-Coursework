"""Source / v3 / v4 crops taken from the actual videos, no synthetic imagery."""
import json,gzip,subprocess,io
from PIL import Image,ImageDraw,ImageFont
from .runtime import BASE
from .visual_metrics import project

def frame(path,t):
    b=subprocess.check_output(['ffmpeg','-v','error','-ss',str(t),'-i',str(path),'-frames:v','1','-f','image2pipe','-vcodec','png','-'])
    return Image.open(io.BytesIO(b)).convert('RGB')
def main():
    audit=json.loads((BASE/'V4_VALIDATION.json').read_text());tag=audit['selected_run'];out=BASE/'v4';out.mkdir(exist_ok=True)
    canvas=Image.new('RGB',(1500,1700),'#152330');d=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
    source=json.loads((BASE/'runs'/tag/'request.json').read_text())['spec']['source_video']
    cache={}
    for name in ['v3_final',tag]:
        p=BASE/'runs'/name;cache[name]=([json.loads(x) for x in gzip.open(p/'trace.jsonl.gz','rt')],json.loads((p/'camera_geometry.json').read_text())['dashcam'])
    for j,t in enumerate([1.4,1.6,1.8,2.0,4.4,4.8]):
        for i,name in enumerate(['source','v3_final',tag]):
            if name=='source':im=frame(source,t);box=([680,480,790,570] if t<3 else [590,440,850,650]);label='Original source | %.2f s'%t
            else:
                rows,cams=cache[name];c=min(cams,key=lambda c:abs(c['time_s']-t));r=next(r for r in rows if r['frame']==c['frame']);box=project(r['actors']['right_lead_suv'],c);s=c['width']/1280;box=[box[0]-15*s,box[1]-15*s,box[2]+15*s,box[3]+15*s];im=frame(BASE/'runs'/name/'dashcam.mp4',c['time_s']);label='%s | %.2f s | brake %.2f'%('v3' if name=='v3_final' else 'v4',c['time_s'],r['control']['right_lead_suv']['brake'])
            im=im.crop(tuple(map(int,box)));ratio=min(460/im.width,220/im.height);im=im.resize((round(im.width*ratio),round(im.height*ratio)),Image.Resampling.LANCZOS);x=i*500+(500-im.width)//2;y=j*280+42;canvas.paste(im,(x,y));d.text((i*500+12,j*280+8),label,font=font,fill='white')
    d.text((15,1675),'Crops enlarged for lamp visibility; different vehicle assets. v4 intentionally leads source lamp onset.',font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17),fill='#b7d8e8')
    canvas.save(out/'brake_lamp_comparison.jpg')
if __name__=='__main__':main()
