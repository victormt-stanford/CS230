import pickle,collections,subprocess,os,re,sys,math
from PIL import Image,ImageDraw,ImageFont
from geom import gap
D=pickle.load(open('cands.pkl','rb')); FILES=D['files']; P=D['pages']
DPI=200; k=DPI/72
os.makedirs('pgcache200',exist_ok=True)
def pageimg(fi,pi):
    out=f'pgcache200/{fi}_{pi}'
    if not os.path.exists(out+'.png'):
        subprocess.run(['pdftoppm','-r',str(DPI),'-png','-singlefile','-f',str(pi+1),'-l',str(pi+1),FILES[fi],out],check=True)
    return Image.open(out+'.png').convert('RGB')
suf=re.compile(r'^[A-Z]{1,2}\d{3,4}([A-Z]+?)\d*$')
groups=collections.defaultdict(list); hints=collections.defaultdict(collections.Counter)
for (fi,pi),d in P.items():
    for c in d['cands']:
        groups[c['sig']].append((fi,pi,c))
        near=[t for t,b in d['tags'] if gap(b,c['box'])<12]
        hints[c['sig']][suf.match(near[0]).group(1) if near else '-']+=1
order=sorted(groups,key=lambda s:-len(groups[s]))
pickle.dump({'order':order,'groups':dict(groups),'hints':dict(hints)},open('groups.pkl','wb'))
if __name__=='__main__':
    start,end=int(sys.argv[1]),int(sys.argv[2])
    font=ImageFont.load_default()
    cell=300; cols=5
    sel=order[start:end]; rows=math.ceil(len(sel)/cols)
    sheet=Image.new('RGB',(cols*cell,rows*cell),'white'); dr=ImageDraw.Draw(sheet)
    cache={}
    for j,s in enumerate(sel):
        fi,pi,c=groups[s][0]
        if (fi,pi) not in cache: cache={ (fi,pi):pageimg(fi,pi)}
        im=cache[(fi,pi)]
        b=c['box']; pad=6; ctx=14
        crop=im.crop((int((b[0]-ctx)*k),int((b[1]-ctx)*k),int((b[2]+ctx)*k),int((b[3]+ctx)*k)))
        dd=ImageDraw.Draw(crop); dd.rectangle([ctx*k-3,ctx*k-3,crop.width-ctx*k+3,crop.height-ctx*k+3],outline=(255,0,0),width=2)
        if crop.width<cell-10 and crop.height<cell-40: crop=crop.resize((int(crop.width*min((cell-10)/crop.width,(cell-40)/crop.height,2.5)),int(crop.height*min((cell-10)/crop.width,(cell-40)/crop.height,2.5))))
        crop.thumbnail((cell-10,cell-40))
        x,y=(j%cols)*cell,(j//cols)*cell
        sheet.paste(crop,(x+5,y+30))
        h=' '.join(f'{a}:{n}' for a,n in hints[s].most_common(3))
        dr.text((x+3,y+2),f'#{start+j} n={len(groups[s])}',fill='black',font=font)
        dr.text((x+3,y+14),h[:32],fill='blue',font=font)
        dr.rectangle([x,y,x+cell-1,y+cell-1],outline=(200,200,200))
    sheet.save(f'mont_{start}.png')
