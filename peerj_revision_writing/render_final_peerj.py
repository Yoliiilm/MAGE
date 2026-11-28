from pathlib import Path
import pypdfium2 as pdfium
from PIL import Image,ImageDraw
from pypdf import PdfReader
import json,re
root=Path(__file__).resolve().parent/'peerj_source_20261129'
out=root/'visual_qa';out.mkdir(exist_ok=True)
pdf=pdfium.PdfDocument(str(root/'main.pdf'));thumbs=[]
for i in range(len(pdf)):
 img=pdf[i].render(scale=1.5).to_pil().convert('RGB');img.save(out/f'page-{i+1:02d}.png')
 img.thumbnail((310,430));tile=Image.new('RGB',(330,460),'#ddd');tile.paste(img,((330-img.width)//2,22));ImageDraw.Draw(tile).text((8,4),str(i+1),fill='black');thumbs.append(tile)
for start in range(0,len(thumbs),12):
 canvas=Image.new('RGB',(1320,1380),'white')
 for j,img in enumerate(thumbs[start:start+12]):canvas.paste(img,((j%4)*330,(j//4)*460))
 canvas.save(out/f'contact-{start//12+1}.png')
text='\n'.join(p.extract_text() or '' for p in PdfReader(root/'main.pdf').pages)
(out/'extracted.txt').write_text(text,encoding='utf-8')
audit={'pages':len(pdf),'unresolved_question_marks':text.count('??'),'placeholder_lines':[line for line in text.splitlines() if re.search(r'TODO|PLACEHOLDER|Author Declaration Check',line)],'rendered_pages':len(thumbs)}
(out/'PDF_AUDIT.json').write_text(json.dumps(audit,indent=2));print(audit)
