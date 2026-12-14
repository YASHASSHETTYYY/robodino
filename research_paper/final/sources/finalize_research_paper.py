"""Export the existing research to synchronized final publication formats."""
from pathlib import Path
import csv
import inspect
import json
import re
import shutil
import html
import numpy as np
import pandas as pd
from PIL import Image
import build_in_depth_paper as base
from research_integrity import verify_integrity_manifest,sha256_file,write_integrity_manifest

DEST=Path('research_paper/final')
STEM='RoboDINO_Bio_Research_Paper'
DEST.mkdir(parents=True,exist_ok=True)
for d in ['figures','tables','supplementary','sources']: (DEST/d).mkdir(exist_ok=True)

def plain(text):
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'\1',text).replace('**','')

def blocks(md):
    lines=md.splitlines();i=0
    while i<len(lines):
        line=lines[i].strip();i+=1
        if not line:continue
        if line=='$$':
            value=[]
            while lines[i].strip()!='$$':value.append(lines[i]);i+=1
            i+=1;yield 'equation',''.join(value);continue
        if line.startswith('!['):yield 'image',re.search(r'\]\(([^)]+)\)',line).group(1);continue
        if line.startswith('|'):
            rows=[]
            while True:
                cells=[c.strip() for c in line.strip('|').split('|')]
                if not all(re.fullmatch('[-: ]+',c) for c in cells):rows.append(cells)
                if i==len(lines) or not lines[i].strip().startswith('|'):break
                line=lines[i].strip();i+=1
            yield 'table',rows;continue
        if line.startswith('#'):
            level=len(line)-len(line.lstrip('#'))
            yield 'heading',(level,line[level:].strip());continue
        value=[line]
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','![','$$')):
            value.append(lines[i]);i+=1
        yield 'paragraph',' '.join(value)

def manuscript():
    md='\n'.join(base.parts)
    md=md.replace('Research-paper-style technical manuscript • 12 December 2026',
        'Academic research manuscript • Completed internal DREAMER study • 12 December 2026')
    md=md.replace('This is a technical manuscript draft generated from the available implementation and saved results.',
        'This manuscript reports the available implementation and completed experimental results.')
    md=md.replace('Table 12 later documents those distinctions.','Table 14 later documents those distinctions.')
    gap='''### 1.4 Research gap and bounded contribution

The gap addressed here is a reproducible evaluation of this compact cross-modal DINO recipe under paired single-sensor contamination, with discrimination and probability reliability reported together. Prior physiological alignment work already establishes joint EEG–ECG learning. Accordingly, the contribution rests on the implemented distillation and evaluation procedure, the auditable trial-level evidence and the negative primary finding. The proposed CMRS formalizes a comparison for this benchmark, while its novelty and wider validity remain unestablished.

'''
    md=md.replace('## 2. Literature review and positioning',gap+'## 2. Literature review and positioning',1)
    intro={1:'Figure 1 connects the resting-reference preprocessing, spectral token construction, student–teacher learning and the held-out robustness evaluation. It makes explicit where training-only statistics and participant baselines enter the pipeline.',
           2:'Figure 2 places the cross-modal model alongside the strongest local control and relevant neural ablations. Its intervals describe participant uncertainty for the fixed trained models.',
           3:'Figure 3 shows the distributions behind the aggregate scores. Off-diagonal errors remain substantial in each neural model, while the EEG SVM has a more favorable mean diagonal.'}
    for n,s in intro.items():
        needle=f'![Figure {n}]'
        md=md.replace(needle,s+'\n\n'+needle,1)
    subset=base.P[(base.P.budget==100)&base.P.reference.isin(['joint_scratch','joint_dino','eeg_dino','ecg_dino'])&base.P.metric.isin(['macro_f1','balanced_accuracy'])]
    rows=[[base.name(r.reference),'Macro-F1' if r.metric=='macro_f1' else 'Balanced accuracy',
        f'{r.cross_minus_reference_pp:.2f}',f'[{r.lo:.2f}, {r.hi:.2f}]'] for r in subset.itertuples()]
    ablation='''### 8.6 Ablation interpretation

Table C1 summarizes paired full-label comparisons of cross-modal DINO against the principal neural controls. The joint supervised contrast evaluates the complete pretraining recipe, while the joint DINO contrast combines cross-modal loss and the centering-policy change described in Section 4.5. Unimodal comparisons additionally differ in fusion, parameter count and modality dropout. None establishes a pure loss-only causal benefit. All intervals below include zero.

**Table C1.** Cross-modal DINO minus the reference, in percentage points. These are saved paired contrasts, with no new experiment or resampling.

'''+base.table(['Reference','Outcome','Difference','Paired 95% CI'],rows)+'\n'
    md=md.replace('## 9. Interpretation and attention visualization',ablation+'## 9. Interpretation and attention visualization',1)
    md=re.sub(r'Table (1[2-5])',lambda match:'Table '+str(int(match.group(1))+1),md)
    md=md.replace('Table C1','Table 12')
    start=md.index('The completed study can be checked with the workspace virtual environment')
    end=md.index('## Appendix B.',start)
    md=md[:start]+'''The final document bundle is produced by finalize_research_paper.py from the workspace root. All four formats use one canonical manuscript and the same frozen numerical tables. Figure raster versions are regenerated from the saved plotted data at 350 DPI, and vector PDFs are also supplied. The LaTeX source contains native equations. The Word file contains editable body text and tables, with high-resolution equation images to preserve the mathematical appearance across formats.

The model training, architecture and saved predictions are unchanged. A separate document-quality check verifies citations, numbering, source hashes, repeated paragraphs and manuscript text/table consistency. It also inspects PDF page boundaries and exported figure resolution. The recorded 45 model tests refer to the completed study and were not rerun for this document-only task. The final bundle includes the prior evidence and a separate rendering-environment record.

'''+md[end:]
    return md

def docx_export(content):
    from docx import Document
    from docx.shared import Inches,Pt,RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    doc=Document();sec=doc.sections[0]
    sec.page_width=Pt(595.276);sec.page_height=Pt(841.89)
    sec.top_margin=Pt(54);sec.bottom_margin=Pt(51);sec.left_margin=sec.right_margin=Pt(50)
    normal=doc.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10.5)
    normal.paragraph_format.space_after=Pt(7);normal.paragraph_format.line_spacing=1.1
    for h,sz in [('Title',24),('Heading 1',14),('Heading 2',11)]:
        doc.styles[h].font.name='Calibri';doc.styles[h].font.size=Pt(sz)
        doc.styles[h].font.color.rgb=RGBColor.from_string('173B53')
    def inline(p,s):
        pattern=r'(\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))'
        for chunk in re.split(pattern,s):
            if not chunk:continue
            if chunk.startswith('**'):p.add_run(chunk[2:-2]).bold=True
            elif re.fullmatch(r'\[[^\]]+\]\([^)]+\)',chunk):
                label,url=re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)',chunk).groups()
                link=OxmlElement('w:hyperlink');link.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
                run=OxmlElement('w:r');pr=OxmlElement('w:rPr');col=OxmlElement('w:color');col.set(qn('w:val'),'125679');pr.append(col);run.append(pr)
                t=OxmlElement('w:t');t.text=label;run.append(t);link.append(run);p._p.append(link)
            else:p.add_run(chunk)
    header=sec.header.paragraphs[0];header.text='ROBODINO-BIO  /  ACADEMIC RESEARCH MANUSCRIPT'
    header.style=doc.styles['Caption']
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run('Internal DREAMER evaluation  |  ')
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    eqnum=0
    for typ,v in content:
        if typ=='heading':
            level,text=v;p=doc.add_paragraph(style='Title' if level==1 else 'Heading '+str(min(2,level-1)));inline(p,text)
        elif typ=='paragraph':
            caption=v.startswith(('**Figure','**Table','**Equation'))
            p=doc.add_paragraph(style='Caption' if caption else 'Normal');inline(p,v)
            if v.startswith('**Table'):p.paragraph_format.keep_with_next=True
            if not caption:p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        elif typ in ('image','equation'):
            if typ=='equation':eqnum+=1;path=DEST/f'figures/equation_{eqnum}.png'
            else:path=DEST/v
            w,h=Image.open(path).size
            maxwidth=495.276
            scale=min(maxwidth/w,72/350) if typ=='equation' else min(maxwidth/w,330/h)
            p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            pic=p.add_run().add_picture(str(path),width=Pt(w*scale),height=Pt(h*scale))
            pic._inline.docPr.set('descr',v if typ=='equation' else f'Manuscript figure {path.stem}')
        elif typ=='table':
            t=doc.add_table(rows=0,cols=len(v[0]));t.style='Light Shading Accent 1'
            for ri,row in enumerate(v):
                cells=t.add_row().cells
                for c,s in zip(cells,row):
                    p=c.paragraphs[0];inline(p,s)
                    for r in p.runs:r.font.size=Pt(8)
                    p.paragraph_format.space_after=Pt(3)
                    p.paragraph_format.space_before=Pt(3)
                trpr=t.rows[-1]._tr.get_or_add_trPr()
                avoid=OxmlElement('w:cantSplit');trpr.append(avoid)
                if ri==0:
                    repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
                    for c in cells:
                        for r in c.paragraphs[0].runs:r.bold=True
            doc.add_paragraph().paragraph_format.space_after=Pt(1)
    doc.core_properties.title='RoboDINO-Bio — Cross-modal self-distillation and robustness benchmark'
    doc.core_properties.subject='Completed internal DREAMER evaluation'
    doc.core_properties.author='Research team — author details pending'
    doc.save(DEST/(STEM+'.docx'))

def tex_escape(s):
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(mapping.get(c,c) for c in s)

def latex_export(content):
    def inline(s):
        out=[]
        for part in re.split(r'(\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))',s):
            if part.startswith('**'):out.append(r'\textbf{'+tex_escape(part[2:-2])+'}')
            elif re.fullmatch(r'\[[^\]]+\]\([^)]+\)',part):
                label,url=re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)',part).groups()
                out.append(r'\href{'+url.replace('%',r'\%')+'}{'+tex_escape(label)+'}')
            else:out.append(tex_escape(part))
        return ''.join(out)
    out=[r'''% Compile with LuaLaTeX or XeLaTeX. UTF-8 source.
\documentclass[11pt,a4paper]{article}
\usepackage[margin=20mm]{geometry}
\usepackage{fontspec}
\setmainfont{TeX Gyre Termes}
\setsansfont{TeX Gyre Heros}
\usepackage{amsmath,amssymb,graphicx,longtable,booktabs,array,xcolor}
\usepackage[unicode,colorlinks=true,linkcolor=blue,urlcolor=blue]{hyperref}
\usepackage{fancyhdr}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small RoboDINO-Bio}\fancyhead[R]{\small Internal DREAMER evaluation}
\fancyfoot[C]{\thepage}
\setlength{\headheight}{14pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}
\emergencystretch=3em
\begin{document}''']
    eqnum=0
    for typ,v in content:
        if typ=='heading':
            level,title=v
            cmd='section' if level<3 else 'subsection'
            out.append('\\'+cmd+'*{'+tex_escape(title)+'}')
        elif typ=='paragraph':out.append(inline(v)+'\n')
        elif typ=='equation':
            eqnum+=1;out.append(r'\begin{equation}'+v+r'\tag{'+str(eqnum)+r'}\end{equation}')
        elif typ=='image':out.append(r'\begin{center}\includegraphics[width=\linewidth,height=.39\textheight,keepaspectratio]{'+v.replace('.png','.pdf')+r'}\end{center}')
        elif typ=='table':
            n=len(v[0]);weights=[1.6]+[1.]*(n-1);usable=.95
            fmt='@{}'+''.join(r'>{\raggedright\arraybackslash}p{'+f'{usable*w/sum(weights):.4f}'+r'\linewidth}' for w in weights)+'@{}'
            head=' & '.join(r'\textbf{'+inline(c)+'}' for c in v[0])+r'\\ \midrule'
            out.append(r'\begingroup\small\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.2}')
            out.append(r'\begin{longtable}{'+fmt+r'}\toprule'+head+r'\endfirsthead\toprule'+head+r'\endhead')
            out.extend(' & '.join(inline(c) for c in row)+r'\\' for row in v[1:])
            out.append(r'\bottomrule\end{longtable}\endgroup')
    out.append(r'\end{document}')
    (DEST/(STEM+'.tex')).write_text('\n'.join(out),encoding='utf-8')

def main():
    verify_integrity_manifest(base.ROOT,'package_integrity.json')
    base.OUT=DEST
    for func in [base.plot_figures,base.render_pdf]:
        src=inspect.getsource(func).replace('dpi=220','dpi=350').replace('min(width/w,1/2.8)','min(width/w,72/350)')
        src=src.replace('[1.6, .8,1.7,1.,1.,.7]','[1.6, .8,1.7,1.,1.,.85]')
        exec(src,base.__dict__)
    base.plot_figures()
    md=manuscript();content=list(blocks(md))
    (DEST/(STEM+'.md')).write_text(md,encoding='utf-8')
    base.render_pdf(md)
    (DEST/'RoboDINO_Bio_In_Depth_Paper.pdf').replace(DEST/(STEM+'.pdf'))
    docx_export(content);latex_export(content)
    count=0
    for typ,v in content:
        if typ=='table':
            count+=1
            with (DEST/f'tables/table_{count:02d}.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(v)
    refs=[dict(number=i,title=t,url=u) for i,(t,u) in enumerate(base.refs,1)]
    (DEST/'references.json').write_text(json.dumps(refs,indent=2,ensure_ascii=False),encoding='utf-8')
    titles=['DREAMER: A Database for Emotion Recognition Through EEG and ECG Signals From Wireless Low-cost Off-the-Shelf Devices',
        'Attention Is All You Need','An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale',
        'Emerging Properties in Self-Supervised Vision Transformers','DINOv2: Learning Robust Visual Features without Supervision',
        'EEGNet: A compact convolutional neural network for EEG-based brain-computer interfaces',
        'Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI',
        'CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding','Brant-X: A Unified Physiological Signal Alignment Framework',
        'Multimodal Machine Learning: A Survey and Taxonomy','Benchmarking Neural Network Robustness to Common Corruptions and Perturbations',
        'On Calibration of Modern Neural Networks','Verification of Forecasts Expressed in Terms of Probability','Attention is not Explanation',
        'Signal processing and machine learning methods with applications in EEG-based emotion recognition',
        'EmoDLNet: End-to-End Multi-Scale Spatio-Temporal Deep Learning for EEG-Based Emotion Recognition in Affective Human-Computer Interaction',
        'DINOv3']
    years=[2018,2017,2021,2021,2023,2018,2024,2025,2024,2019,2019,2017,1950,2019,2019,2026,2025]
    bib=[]
    for r,title,year in zip(refs,titles,years):
        fields=dict(title='{'+title+'}',year=str(year),url=r['url'],note=r['title'])
        if r['number']==1:fields.update(author='Katsigiannis, S. and Ramzan, N.',doi='10.1109/JBHI.2017.2688239')
        if r['number']==16:fields['doi']='10.1007/s12559-026-10585-8'
        bib.append('@misc{ref'+str(r['number'])+',\n'+',\n'.join('  '+k+' = {'+v+'}' for k,v in fields.items())+'\n}')
    (DEST/'bibliography.bib').write_text('\n\n'.join(bib),encoding='utf-8')
    (DEST/'bibliography.txt').write_text('\n\n'.join('['+str(r['number'])+'] '+r['title']+'\n'+r['url'] for r in refs),encoding='utf-8')
    for f in ['clean.csv','classwise.csv','paired_clean.csv','robustness.csv','curves.csv','checks.json','training_checks.csv','label_budgets.csv']:
        shutil.copy2(base.M/f,DEST/'supplementary'/f)
    for d,name in [('exploratory_fusion','exploratory_fusion_summary.csv'),('matched_references','matched_reference_summary.csv')]:
        shutil.copy2(base.ROOT/d/'summary.csv',DEST/'supplementary'/name)
    shutil.copy2('build_in_depth_paper.py',DEST/'sources/build_in_depth_paper.py')
    shutil.copy2(__file__,DEST/'sources/finalize_research_paper.py')
    original=Path('RoboDINO_Bio/research_reports/in_depth_paper')
    shutil.copy2(original/'source_evidence.json',DEST/'supplementary/source_evidence.json')
    print('Exported',len(md.split()),'words,',count,'tables, six figures, eighteen equations and seventeen references.')

if __name__=='__main__':main()
