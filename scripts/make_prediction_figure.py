"""Regenerate the retained prediction figure as a portable SVG (standard library only)."""
from pathlib import Path
from html import escape
import argparse,json
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/figure4.svg');a=p.parse_args()
 saved=json.loads((ROOT/'data/analysis/analysis_bootstrap_2000.json').read_text(encoding='utf-8'));parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="440" viewBox="0 0 1000 440"><rect width="1000" height="440" fill="white"/><g font-family="Times New Roman,serif" fill="#222">']
 def line(x,y,z,t,color='#888',dash=''):
  parts.append(f'<line x1="{x}" y1="{y}" x2="{z}" y2="{t}" stroke="{color}" stroke-width="1"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
 def text(x,y,s,size=14,anchor='middle'):
  parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(s)}</text>')
 for k,ctx in enumerate(['general','utilitarian','leisure']):
  x=65+320*k;y=65;w=260;text(x+w/2,30,f'({chr(97+k)}) {ctx.capitalize()}',20)
  line(x,y+w,x+w,y+w,'#222');line(x,y,x,y+w,'#222');line(x,y+w,x+w,y);line(x+w/2,y,x+w/2,y+w,'#bbb','4 4');line(x,y+w/2,x+w,y+w/2,'#bbb','4 4')
  for v in [0,.5,1]:text(x+w*v,y+w+20,f'{v:.1f}');text(x-12,y+w*(1-v)+5,f'{v:.1f}',anchor='end')
  pairs=saved['variants']['final']['evaluations'][f'{ctx}_to_{ctx}']['pairs']
  for r in pairs:
   px=x+w*r['target_primary_p_a'];py=y+w*(1-r['predicted_p_a'])
   if r['computed_target_tie']:
    parts.append(f'<path d="M {px} {py-8} L {px+8} {py} L {px} {py+8} L {px-8} {py} Z" fill="white" stroke="#222" stroke-width="2"/>');text(x+10,y+48,'Observed tie',15,'start');text(x+10,y+66,'10–10 choices',15,'start');line(x+80,y+74,px-6,py-9,'#222')
   else:parts.append(f'<circle cx="{px}" cy="{py}" r="3.6" fill="'+('#326582' if r['direction_correct'] else '#bd652f')+'"/>')
  text(x+w/2,y+w+50,'Observed choice proportion',17)
 parts.append('<text x="18" y="200" transform="rotate(-90 18 200)" font-size="18" text-anchor="middle">Predicted choice probability</text>');text(500,423,'Blue: direction agrees    Orange: direction differs    Hollow diamond: observed tie',16);parts.append('</g></svg>')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text('\n'.join(parts),encoding='utf-8');print(a.output)
if __name__=='__main__':main()
