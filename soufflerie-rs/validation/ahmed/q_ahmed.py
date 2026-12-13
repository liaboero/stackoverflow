import csv,math,sys
import numpy as np
rows=[]
for a in csv.DictReader(open('validation/ahmed/resultats_boites.csv')):
    if 'cart' in (a['remarque'] or ''): continue
    L=int(a['L']);m=float(a['marge']);nl=len([s for s in a['boites'].split(';') if s.strip()]);f=2**nl
    s=L/1044.
    ny=round(6*m*L) ; yc=.5*ny+.25
    up=lambda v: math.ceil(v-1e-9)-v   # distance premier noeud au-dessus
    if nl: zr=(338*s)*f; zb=(50*s)*f   # noeuds au plan du sol
    else:  zr=338*s-.5; zb=50*s-.5
    yh=(yc+194.5*s)*f; yl=(yc-194.5*s)*f
    r=dict(phi=a['phi'],Lf=L*f,m=m,nl=nl,toit=up(zr),des=zb-math.floor(zb),fh=up(yh),fl=yl-math.floor(yl),
      cb=float(a['c_b']),cs=float(a['c_s']),cx=float(a['cx_surface']),bx=float(a['cx_boite01'] or 'nan'),prof=0)
    rows.append(r)
for phi in ('25','35'):
    R=[r for r in rows if r['phi']==phi and 90<=r['Lf']<=200 and not(r['m']==.4 and 0)]
    R.sort(key=lambda r:(r['m'],r['toit']))
    print('phi',phi,len(R))
    for r in R: print(' L%3d m%.1f nl%d toit %.2f dessous %.2f flancs %.2f %.2f | Cb %.3f Cs %.3f Cxs %.3f boite %.3f'%(r['Lf'],r['m'],r['nl'],r['toit'],r['des'],r['fh'],r['fl'],r['cb'],r['cs'],r['cx'],r['bx']))
    for nom in ('toit','des','fmin','fmoy'):
        x=np.array([ {'toit':r['toit'],'des':r['des'],'fmin':min(r['fh'],r['fl']),'fmoy':.5*(r['fh']+r['fl'])}[nom] for r in R])
        print('  ',nom,' '.join('%s r=%+.2f'%(k,np.corrcoef(x,[r[k] for r in R])[0,1]) for k in ('cb','cs','cx','bx')))
print('--- groupes, marge >= 1, L 92-200 ; une valeur par (L, boites)')
for phi in ('25','35'):
    d={}
    for r in rows:
        if r['phi']==phi and r['m']>=1 and 90<=r['Lf']<=200: d[(r['Lf'],r['nl'])]=r
    R=list(d.values())
    for lo,hi in ((0,.3),(.3,.6),(.6,1.01)):
        G=[r for r in R if lo<=min(r['fh'],r['fl'])<hi]
        if G: print(phi,'flancs %.1f-%.1f n=%d'%(lo,hi,len(G)),' '.join('%s %.3f±%.3f [%.3f %.3f]'%(k,np.mean([r[k] for r in G]),np.std([r[k] for r in G]),min(r[k] for r in G),max(r[k] for r in G)) for k in ('cx','bx','cs','cb')))
        G=[r for r in R if lo<=r['toit']<hi]
        if G: print(phi,'   toit %.1f-%.1f n=%d'%(lo,hi,len(G)),' '.join('%s %.3f±%.3f'%(k,np.mean([r[k] for r in G]),np.std([r[k] for r in G])) for k in ('cx','bx','cs','cb')))
