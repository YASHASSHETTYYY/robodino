"""Validate generated document structure, source identity and displayed table values."""
from pathlib import Path
import json
import re
import subprocess
import sys
import numpy as np
import pandas as pd
from pypdf import PdfReader
import pymupdf
from PIL import Image,ImageDraw
from research_integrity import verify_integrity_manifest,write_integrity_manifest,sha256_file

ROOT=Path('RoboDINO_Bio/results/joint_dreamer_v1')
OUT=Path('RoboDINO_Bio/research_reports/in_depth_paper')
md=(OUT/'RoboDINO_Bio_In_Depth_Paper.md').read_text(encoding='utf-8')
pdf=OUT/'RoboDINO_Bio_In_Depth_Paper.pdf'
reader=PdfReader(pdf)
text='\n'.join(page.extract_text() for page in reader.pages)
verify_integrity_manifest(ROOT,'package_integrity.json')
sources=json.loads((OUT/'source_evidence.json').read_text())
assert all(sha256_file(p)==h for p,h in sources.items())
for kind,n in [('Figure',6),('Equation',18),('Table',15)]:
    labels=[int(k) for k in re.findall(r'\*\*'+kind+r' (\d+)\.',md)]
    assert labels==list(range(1,n+1)),(kind,labels)
    assert all(f'{kind} {k}.' in text for k in labels)
assert all(f'Table {k}.' in text for k in ['A1','B1','B2','B3','B4'])
refs=json.loads((OUT/'references.json').read_text())
assert len(refs)==17
assert set(map(int,re.findall(r'^\[(\d+)\]',md,re.M)))==set(range(1,18))
assert all((OUT/p).exists() for p in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md))
assert '\ufffd' not in text and len(reader.pages)>=20
assert 'The study therefore does not establish improved DINO robustness' in text.replace('\n',' ')
assert '4.5 An important ablation qualification' in text
assert all(str(v) in text for v in ['35.17','40.90','1,428','960'])
# Independently compare every appendix table number with the saved CSV.
data=pd.read_csv(ROOT/'analysis/clean.csv')
checked=0
for i,b in enumerate([10,25,50,100],1):
    region=md.split(f'**Table B{i}.**')[1]
    if i<4:region=region.split(f'**Table B{i+1}.**')[0]
    rows=[line for line in region.splitlines() if line.startswith('|')][2:]
    expect=data[data.budget==b]
    assert len(rows)==len(expect)==17
    for line,r in zip(rows,expect.itertuples()):
        cells=[c.strip() for c in line.strip('|').split('|')]
        for cell,key,places in zip(cells[1:],['accuracy','macro_f1','balanced_accuracy','ece','brier'],[2,2,2,4,4]):
            assert cell==format(getattr(r,key),f'.{places}f'),(b,r.model,key,cell)
            checked+=1
doc=pymupdf.open(pdf)
overflow=[]
thumbs=[]
for i,p in enumerate(doc):
    for block in p.get_text('dict')['blocks']:
        x0,y0,x1,y1=block['bbox']
        if x0<40 or x1>p.rect.width-40 or y0<15 or y1>p.rect.height-15:
            overflow.append(dict(page=i+1,bbox=block['bbox']))
    pix=p.get_pixmap(matrix=pymupdf.Matrix(.6,.6))
    im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    tile=Image.new('RGB',(380,540),'#d9e0e5');im.thumbnail((358,506));tile.paste(im,(11,10))
    ImageDraw.Draw(tile).text((15,520),f'Page {i+1}',fill='black');thumbs.append(tile)
assert not overflow,overflow
canvas=Image.new('RGB',(1900,540*((len(thumbs)+4)//5)),'#d9e0e5')
for i,im in enumerate(thumbs):canvas.paste(im,(i%5*380,i//5*540))
canvas.save(OUT/'page_contact_sheet.png')
for n in (1,8,14,20):
    doc[n-1].get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(OUT/f'page_{n}_preview.png')
summary=dict(pages=len(doc),words=len(md.split()),tables=20,figures=6,equations=18,references=17,
    appendix_numeric_cells_checked=checked,pdf_images=sum(len(p.get_images()) for p in doc),
    text_and_numbering='passed',page_bounds='passed',input_hashes='passed',
    existing_experiment_manifest='passed',new_model_training=False,
    prior_model_tests=45,document_only_validation=True)
(OUT/'document_validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
import shutil
shutil.copy2(__file__,OUT/'validate_in_depth_paper.py')
(OUT/'rendering_environment.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
write_integrity_manifest(OUT,[p for p in OUT.rglob('*') if p.is_file()],filename='report_integrity.json')
verify_integrity_manifest(OUT,'report_integrity.json')
print(json.dumps(summary,indent=2))
