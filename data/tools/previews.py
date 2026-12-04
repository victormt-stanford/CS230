import glob,os,colorsys,sys
from PIL import Image,ImageDraw,ImageFont
R=sys.argv[1] if len(sys.argv)>1 else 'PHMI_full_dataset'
names=[l.strip() for l in open(f'{R}/classes.txt')]
def col(i):
    if names[i].startswith('cable_'): return (230,0,200)
    if names[i]=='circuit_breaker': return (230,0,0)
    if names[i]=='transformer': return (20,20,180)
    r,g,b=colorsys.hsv_to_rgb((i*0.137)%1,0.9,0.75); return (int(r*255),int(g*255),int(b*255))
os.makedirs(f'{R}/preview',exist_ok=True)
font=ImageFont.load_default()
for split in ('train','val'):
    for img in sorted(glob.glob(f'{R}/images/{split}/*.png')):
        n=os.path.splitext(os.path.basename(img))[0]
        im=Image.open(img).convert('RGB'); W,H=im.size; d=ImageDraw.Draw(im)
        for l in open(f'{R}/labels/{split}/{n}.txt'):
            c,cx,cy,w,h=l.split(); c=int(c); cx,cy,w,h=float(cx)*W,float(cy)*H,float(w)*W,float(h)*H
            d.rectangle([cx-w/2,cy-h/2,cx+w/2,cy+h/2],outline=col(c),width=3)
            d.text((cx-w/2,cy-h/2-11),names[c].replace('cable_','') ,fill=col(c),font=font)
        im.save(f'{R}/preview/{n}.jpg',quality=80)
