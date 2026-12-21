"""Plot S2 from the TSV exports. Usage: python plot_s2.py RESULTS_FOLDER (reportlab)."""
from pathlib import Path
import csv,sys,itertools
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
root=Path(sys.argv[1])
c=Canvas(str(root/'S2_coherence.pdf'),pagesize=(760,588))
ink='#1b2634'
blue='#2156ad'
gray='#646e7a'
red='#c64230'
def label(x,y,t,size=10,color=ink,bold=False,align='left'):
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    c.setFillColor(HexColor(color))
    {'left':c.drawString,'mid':c.drawCentredString,'right':c.drawRightString}[align](x,y,str(t))
def line(x,y,u,v,col=ink,w=.6):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(w); c.line(x,y,u,v)
def read(file):
    with (folder/(file+'.tsv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def chart(x,y,diff):
    w,h=197,103
    lo,hi=limits[diff]
    X=lambda a:x+w*float(a)/end
    Y=lambda b:y+h*(float(b)-lo)/(hi-lo)
    for j in range(5):
        a=lo+j*(hi-lo)/4
        line(x,Y(a),x+w,Y(a), '#b1bac4' if abs(a)<1e-8 else '#e4e8ee')
        label(x-5,Y(a)-3,format(a,'.2f'),9,gray,align='right')
    for a in peaks:
        c.setDash(2,2);line(X(a),y,X(a),y+h,'#8595a7');c.setDash()
    for j in range(6):
        a=end*j/5
        label(X(a),y-13,format(a,'.2f'),9,gray,align='mid')
    label(x+w/2,y-27,'Frequency (Hz)',9,align='mid')
    for j,name in enumerate(names):
        if diff and not j:continue
        col=[gray,blue,red][j]
        a=read(name) if not diff else [r for r in read('frequency') if r['Contrast']==name+'_minus_Rest']
        l,m,u=('CI95Low','DeltaMSC','CI95High') if diff else ('Low','Mean','High')
        def path(points):
            p=c.beginPath()
            for k,(xx,yy) in enumerate(points):
                (p.lineTo if k else p.moveTo)(xx,yy)
            return p
        def curve(k):
            return [(X(t['Hz']),Y(t[k])) for t in a]
        c.saveState();c.setFillColor(HexColor(col));c.setFillAlpha(.15)
        c.drawPath(path(curve(l)+curve(u)[::-1]),fill=1,stroke=0);c.restoreState()
        c.setStrokeColor(HexColor(col));c.setLineWidth(1.05);c.drawPath(path(curve(m)))
        if diff:
            for sig,rows in itertools.groupby(a,key=lambda t:t['SignificantCluster']):
                group=list(rows)
                if sig=='1':
                    line(X(group[0]['Hz']),y+h+3,X(group[-1]['Hz']),y+h+3,col,3)
        else:
            label(x+68*j,y+h+9,name,9,col,True)
    line(x,y,x+w,y,gray);line(x,y,x,y+h,gray)
for i,(ds,title,n,nroi,end,peaks,limits) in enumerate([
    ('UESTC','UESTC',47,360,.25,[1/12,1/8],[(.26,.42),(-.04,.12)]),
    ('HZNU','HZNU  /  Run 1',24,360,.5,[1/58],[(.26,.34),(-.02,.06)]),
    ('ZJU','ZJU',29,246,.25,[.05],[(.24,.40),(-.02,.06)])]):
    folder=root/ds
    names=['Rest','Steady','Unsteady'] if i==0 else ['Rest','Task']
    y=426-i*187
    label(10,y+131,'ABC'[i],15,ink,True)
    label(46,y+131,title+'   (n = '+str(n)+')',12,ink,True)
    label(304,y+131,'Change from rest',11,ink,True)
    label(530,y+131,'Band comparisons with rest',11,ink,True)
    chart(46,y,0);chart(304,y,1)
    c.saveState();c.translate(12,y+52);c.rotate(90);label(0,0,'Coherence',10,align='mid');c.restoreState()
    for x,t in zip([530,615,667,716],['Band (Hz)','Change','q' if ds!='HZNU' else 'P','Parcels']):
        label(x,y+105,t,9,gray,True,'mid' if x!=530 else 'left')
    reg=read('regional')
    for k,a in enumerate(t for t in read('whole_brain') if t['Contrast'].endswith('_Rest')):
        z=y+87-k*13
        q=float(a['Q_BH']);col=ink if q<.05 else gray
        b=a['Band'].replace(' Hz','').replace('1/58','0.0172')
        if i==0:
            col0=red if k>=4 else blue
            line(530,z+3,535,z+3,col0,2)
        label(539,z,b,9,col)
        nr=sum(float(t['Q_BH'])<.05 for t in reg if t['Band']==a['Band'] and t['Contrast']==a['Contrast'])
        delta=float(a['DeltaMSC'])
        label(615,z,"%+.4f"%delta if abs(delta)>=.00005 else "%.1e"%delta,9,col,align='mid')
        label(667,z,'<0.001' if q<.001 else '%.3f'%q,9,col,q<.05,'mid')
        label(716,z,f'{nr}/{nroi}',9,col,align='mid')
    line(530,y+100,744,y+100,'#bec8d0')
    if i<2:line(10,y-37,744,y-37,'#cbd3dc')
label(12,8,'Dotted lines mark task frequencies. Shading shows pointwise 95% CIs. Bars mark FWER-significant clusters. Parcel counts use map-wise FDR.',9,gray)
c.save()
