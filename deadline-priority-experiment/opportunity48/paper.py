"""Render nine-page manuscript. Source text, tables and coordinates are in layout.json."""
import csv,json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

doc=Path(__file__).resolve().parents[2]/"docs/experiments/48-opportunity"
def read(path):
    with (doc/path).open(newline="") as f: return list(csv.DictReader(f))

for short,file in [('Georgia','georgia'),('Georgia-Bold','georgiab'),('Calibri','calibri'),('Calibri-Bold','calibrib'),('Consolas','consola')]:
    pdfmetrics.registerFont(TTFont(short,'C:/Windows/Fonts/'+file+'.ttf'))
ink='#152944'
teal='#006B63'
W,H=A4
D=W-90
c=Canvas(str(doc/'manuscript.pdf'),pagesize=A4)
c.setTitle("Pricing a displaced task in event-driven workflow scheduling")
def head(y,title):
    c.setFillColor(HexColor(teal))
    c.setFont("Calibri-Bold",14)
    c.drawString(45,y,title)

def para(y,text):
    obj=Paragraph(text,ParagraphStyle('text',fontName='Georgia',fontSize=10.4,leading=15,textColor=HexColor(ink)))
    h=obj.wrap(D,900)[1]
    obj.drawOn(c,45,y-h)
    assert y-h>46

def rows(y,data,widths,header=False):
    for i,vals in enumerate(data):
        y-=21
        dark=i==0 and header
        c.setFillColor(HexColor(ink if dark else ('#EFF4F6' if i%2==0 else '#FAFBFC')))
        c.rect(45,y,D,21,stroke=0,fill=1)
        x=45
        c.setFillColor(HexColor('#FFFFFF' if dark else ink))
        for j,(s,width) in enumerate(zip(vals,widths,strict=True)):
            w=width*D/sum(widths)
            face='Calibri-Bold' if dark or j==0 else 'Calibri'
            fs=min(10.5,10*(w-11)/max(1,pdfmetrics.stringWidth(s,face,10)))
            c.setFont(face,fs)
            (c.drawRightString if j else c.drawString)(x+w-6 if j else x+6,y+7,s)
            x+=w
    return y

tests=read('analysis/paired.csv')
def control(k):
    return [r for r in tests if r["control"]==k]

for n,page in enumerate(json.loads((doc/"layout.json").read_text(encoding="utf8")),1):
    for x,y,w,h,rgb in page["rects"]:
        if n==6 and 80<y<380 or n==7 and 80<y<640:continue
        c.setFillColorRGB(*rgb)
        c.rect(x,y,w,h,stroke=0,fill=1)
    for x,y,font,size,rgb,text in page["lines"]:
        if n==6 and 80<y<380 or n==7 and 80<y<640:continue
        c.setFillColorRGB(*rgb)
        c.setFont(font,size)
        c.drawString(x,y,text)
    for url,rect in page["links"]:
        c.linkURL(url,rect)
    if n==2:
        head(253,'Workflow units and interpretation')
        rows(243,[['Input family','Independent graphs','Tasks per graph','VMs','Runs'],
            ['S1','10','500','5','10'],['S2','10','750','7','10'],['S3','10','1,000','5','10'],
            ['Each scientific family','1','1,000','7','5']],[1.45,1.35,1.15,.6,.6],True)
        para(128,'Synthetic seeds are 42 plus 1,000 times the zero-based replicate index. CyberShake, Inspiral and Montage each use seeds 42, 1042, 2042, 3042 and 4042. All arms use the same 33 inputs and fixed deadlines.')
    if n==3:
        head(225,'A decision changed by spill')
        para(215,'At decision 34 (zero-based) of the primary CyberShake run with seed 42, 223 tasks compete for VM_C1. At 23.416 s, preferences are (0.191, 0.228, 0.458, 0.123). Both alternatives below have a release bound of 1.684 s. Only the rival signal distinguishes their forecast contribution.')
        rows(149,[['Action','Predicted spill','Final score','Outcome'],['ID00043','0.000','-0.32456','Wins without forecasts'],['ID00487','-1.041','-0.30718','Selected by full policy']],[1,1,1,1.5],True)
    if n==4:
        head(180,'Budget boundaries')
        para(170,'Two development smoke checks used three episodes per trained variant. The fresh sample on page 8 used 160 additional episodes. Neither stage provided a model to the official training runs. Every diagnostic fork performs exactly one step after the live action has been selected.')
    if n==6:
        tab=[['Full vs control','M (%)','E (%)','C (%)','L (%)']]
        for k,name in [('no_central','No rival'),('no_future','No forecast'),('fixed_weights','Fixed weights'),('untrained','Random'),('archive46','Experiment 46'),('archive47','Experiment 47')]:
            if control(k):
                tab.append([name]+[f'{float(r["mean_pct"]):+.3f}' if r["mean_pct"] else 'undefined' for r in control(k)])
        y=rows(370,tab,[1.6,1,1,1,1],True)
        para(y-12,'Entries are mean paired percentage reductions on the 30 synthetic graphs. Raw differences are retained when a reference is effectively zero. A random control also lacks the development prior, so it cannot isolate the effect of per-instance training.')
        head(y-87,'How to read the controls')
        para(y-97,'No rival keeps the release bound. No forecast removes both predictive terms. Fixed weights retains both forecasts with equal objective preferences. A weaker ablation can support a mechanism only if the corresponding paired evidence is sufficiently consistent.')
    if n==7:
        for key,label,y in [('no_central','Full versus No rival',625),('archive47','Full versus experiment 47',380)]:
            head(y,label)
            tab=[['Metric','Mean %','Median %','95% CI for mean %','Effect','Holm p']]
            for metric,r in zip(['Time','Energy','Cost','Tardiness'],control(key)):
                tab.append([metric,f'{float(r["mean_pct"]):+.3f}',f'{float(r["median_pct"]):+.3f}',f'{float(r["pct_low"]):+.3f} to {float(r["pct_high"]):+.3f}',f'{float(r["rank_biserial"]):+.3f}',f'{float(r["holm"]):.4g}'])
            rows(y-12,tab,[1.1,.95,1,1.8,.85,.85],True)
        if control('no_central'):
            t=control('no_central')[2]
            status='supported' if float(t['holm'])<.05 and float(t['pct_low'])>0 else 'not established'
            para(495,f'The cost comparison favors Full on {t["wins"]} of 30 graphs. The original cost hypothesis is {status} by the adjusted test and interval together. Separate files report the 30 paired differences as well as mean raw changes and their intervals for every metric.')
        para(248,'No outcome establishes an improvement over experiment 47 at the adjusted threshold. The mean tardiness difference is unfavorable. The bootstrap interval and the rank test address different summaries and the latter is adjusted for multiple comparisons.')
        para(176,'The internal experiment 46 comparison is more favorable, with adjusted p below 0.05 on all four outcomes. Neither internal comparison substitutes for matched DAQ-TORL data. Five scientific seeds describe variation on a fixed topology and are never pooled as independent graphs.')
    c.showPage()
c.save()
