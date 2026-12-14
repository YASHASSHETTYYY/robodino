"""Document-only quality control for the synchronized final manuscript exports."""
from pathlib import Path
import csv,json,re,subprocess,sys,shutil
from collections import Counter
import pymupdf
from PIL import Image,ImageDraw
from docx import Document
from docx.text.paragraph import Paragraph
from finalize_research_paper import DEST,STEM,blocks,plain
from research_integrity import verify_integrity_manifest,sha256_file,write_integrity_manifest

md=(DEST/(STEM+'.md')).read_text(encoding='utf-8')
content=list(blocks(md))
doc=Document(DEST/(STEM+'.docx'))
expected=[]
for kind,value in content:
    if kind=='heading':expected.append(plain(value[1]))
    if kind=='paragraph':expected.append(plain(value))
    if kind=='table':expected.extend(plain(s) for row in value for s in row)
actual=[]
for item in doc.iter_inner_content():
    if isinstance(item,Paragraph):
        if item.text:actual.append(item.text)
    else:actual.extend(c.text for row in item.rows for c in row.cells)
assert expected==actual,[(i,a,b) for i,(a,b) in enumerate(zip(expected,actual)) if a!=b][:2]
tables=[v for k,v in content if k=='table']
assert len(tables)==len(doc.tables)==21
cells=0
for i,rows in enumerate(tables,1):
    with (DEST/f'tables/table_{i:02d}.csv').open(encoding='utf-8-sig',newline='') as f:
        assert list(csv.reader(f))==rows
    cells+=sum(map(len,rows))
refs=json.loads((DEST/'references.json').read_text())
cited=set()
body=md.split('## References')[0]
for s in re.findall(r'\[(\d+(?:,\d+)*)\]',body):
    values=list(map(int,s.split(',')))
    if all(1<=v<=17 for v in values):cited.update(values)
assert cited==set(range(1,18))
captions={kind:re.findall(r'\*\*'+kind+r' ([A-Z]?\d+)\.',md) for kind in ['Figure','Table','Equation']}
for key,values in captions.items():assert len(values)==len(set(values)),(key,values)
assert captions['Figure']==list(map(str,range(1,7)))
assert captions['Equation']==list(map(str,range(1,19)))
assert len(captions['Table'])==21
duplicates=[v for v,n in Counter(plain(v) for k,v in content if k=='paragraph' and len(v)>120).items() if n>1]
assert not duplicates
tex=(DEST/(STEM+'.tex')).read_text(encoding='utf-8')
assert tex.count(r'\begin{equation}')==tex.count(r'\end{equation}')==18
assert tex.count(r'\begin{longtable}')==tex.count(r'\end{longtable}')==21
assert tex.count(r'\includegraphics')==6
# Check LaTeX brace balance, ignoring escaped literal braces.
balance=0
for ch in re.sub(r'\\[{}]','',tex):
    if ch=='{':balance+=1
    if ch=='}':balance-=1
    assert balance>=0
assert balance==0
pdf=pymupdf.open(DEST/(STEM+'.pdf'))
pdftext='\n'.join(p.get_text() for p in pdf)
bodytext=''.join(b[4] for p in pdf for b in p.get_text('blocks') if b[1]>45 and b[3]<p.rect.height-43)
normalize=lambda s:''.join(ch.lower() for ch in s if ch.isalnum())
paragraphs=[plain(v) for k,v in content if k=='paragraph']
assert all(normalize(v) in normalize(bodytext) for v in paragraphs)
assert '\ufffd' not in pdftext
for key,values in captions.items():
    for val in values:assert f'{key} {val}.' in pdftext
for r in refs:assert f'[{r["number"]}]' in pdftext
overflow=[];dpis=[];thumbs=[]
for i,page in enumerate(pdf):
    for block in page.get_text('dict')['blocks']:
        x0,y0,x1,y1=block['bbox']
        if x0<40 or x1>page.rect.width-40 or y0<15 or y1>page.rect.height-15:
            overflow.append(dict(page=i+1,bbox=block['bbox']))
    for im in page.get_image_info():
        x0,y0,x1,y1=im['bbox']
        dpis.append(min(im['width']*72/(x1-x0),im['height']*72/(y1-y0)))
    pix=page.get_pixmap(matrix=pymupdf.Matrix(.6,.6))
    im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    tile=Image.new('RGB',(380,540),'#d9e0e5');im.thumbnail((358,506));tile.paste(im,(11,10))
    ImageDraw.Draw(tile).text((15,520),f'Page {i+1}',fill='black');thumbs.append(tile)
assert not overflow,overflow
assert min(dpis)>=299,min(dpis)
assert len(doc.inline_shapes)==24
for i in range(1,7):
    im=Image.open(DEST/f'figures/figure_{i}.png')
    assert min(im.info['dpi'])>=349
    assert (DEST/f'figures/figure_{i}.pdf').is_file()
sheet=Image.new('RGB',(1900,540*((len(thumbs)+4)//5)),'#d9e0e5')
for i,im in enumerate(thumbs):sheet.paste(im,(i%5*380,i//5*540))
sheet.save(DEST/'supplementary/page_contact_sheet.png')
for n in (1,8,14,21):
    pdf[n-1].get_pixmap(matrix=pymupdf.Matrix(1.2,1.2)).save(DEST/f'supplementary/page_{n}_preview.png')
evidence=json.loads((DEST/'supplementary/source_evidence.json').read_text())
assert all(sha256_file(p)==h for p,h in evidence.items())
verify_integrity_manifest(Path('RoboDINO_Bio/results/joint_dreamer_v1'),'package_integrity.json')
shutil.copy2(__file__,DEST/'sources/check_final_paper.py')
(DEST/'supplementary/rendering_environment.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
result=dict(pdf_pages=len(pdf),words=len(md.split()),tables=21,figures=6,equations=18,references=17,
    canonical_text_units_compared=len(expected),canonical_text_and_all_docx_table_cells='exact match',
    canonical_paragraphs_verified_in_pdf=len(paragraphs),
    exported_csv_cells_verified=cells,docx_embedded_figures_and_equations=len(doc.inline_shapes),
    minimum_effective_pdf_image_dpi=round(min(dpis),2),pdf_text_and_numbering='passed',page_bounds='passed',
    duplicated_paragraphs=0,existing_results_manifest='passed',input_hashes='passed',new_experiments=False,
    latex_source_structure='passed',latex_compilation='not run; LuaLaTeX or XeLaTeX unavailable',
    docx_pagination='Word layout requires a compatible word processor; content and OOXML verified')
(DEST/'QUALITY_CONTROL.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
write_integrity_manifest(DEST,[p for p in DEST.rglob('*') if p.is_file()],filename='FINAL_MANIFEST.json')
verify_integrity_manifest(DEST,'FINAL_MANIFEST.json')
print(json.dumps(result,indent=2))

if __name__=='__main__':pass
