"""Local no-cloud browser annotation of 20 pre-extracted traffic frames.

Usage (from cv_lab): python annotate_frames.py
Opens http://127.0.0.1:8765 in the default browser.
Outputs COCO YOLO labels and required truth/boxes.csv with manual IDs and flags.
"""
import argparse
import csv
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HTML = r'''<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LR3 · Ручная разметка дорожных объектов</title>
<style>
:root{font-family:system-ui,Arial,sans-serif;color:#202938;background:#f3f6fa}
*{box-sizing:border-box} body{margin:0}header{background:#fff;padding:15px 23px;border-bottom:1px solid #dce2ea}
header h1{font-size:21px;margin:0 0 6px}header small{color:#5f6b7c}
main{display:grid;grid-template-columns:minmax(250px,310px) minmax(400px,1fr);gap:14px;padding:14px;max-width:1600px;margin:auto}
.panel,.workspace{background:#fff;border-radius:10px;box-shadow:0 2px 10px #12203610;padding:15px}
label{display:block;font-size:13px;color:#5f6b7c;margin:15px 0 6px}select,button{font-size:15px;border:1px solid #cbd5df;border-radius:7px;padding:10px;width:100%;background:#fff}
button{cursor:pointer}button:hover{background:#e9f4ff}button.primary{background:#197eae;color:white;border-color:#197eae;font-weight:700}
.buttons{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:12px}.status{color:#34445a;font-size:13px;line-height:1.5;min-height:40px}
.canvasWrap{position:relative;max-width:1280px;margin:auto;background:#18222c;line-height:0}
canvas{display:block;width:100%;height:auto;touch-action:none;cursor:crosshair}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;margin:9px 0;color:#4b596a}
.instructions{line-height:1.5;color:#4b596a;font-size:13px;margin:14px 0 0}.instructions strong{color:#212a38}
.boxEdit{border:1px solid #d7e1ea;border-radius:7px;padding:9px;margin:9px 0;font-size:13px}.boxEdit input[type=text]{width:125px;padding:5px;margin-left:6px}.boxEdit label{display:inline-block;margin:6px 12px 0 0}textarea{width:100%;height:125px;border:1px solid #dae1e9;font:12px monospace;padding:6px;resize:vertical}
@media(max-width:850px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>ЛР № 3 — ручная разметка 20 кадров</h1><small>Вся работа локально на компьютере; разметка сохраняется в truth/boxes.csv и truth/labels/ (формат YOLO COCO).</small></header>
<main><aside class="panel">
<label>Кадр для разметки</label><select id="frame"></select>
<div id="progress" class="status"></div>
<label>Класс объекта</label><select id="klass">
<option value="0">1 — person · пешеход / человек</option><option value="1">2 — bicycle · велосипед</option>
<option value="2">3 — car · легковой автомобиль</option><option value="3">4 — motorcycle · мотоцикл</option>
<option value="5">5 — bus · автобус</option><option value="7">6 — truck · грузовик</option><option value="-1">7 — unknown · спорный объект (ignore=1)</option></select>
<div class="buttons"><button id="undo">↩ Убрать рамку</button><button id="clear">Очистить</button></div>
<div class="buttons"><button id="prev">← Предыдущий</button><button id="next">Следующий →</button></div>
<div style="margin-top:12px"><button class="primary" id="save">Сохранить рамки и перейти дальше</button></div>
<p class="status" id="message"></p>
<div class="instructions"><strong>Инструкция:</strong> выделяйте объект прямоугольником мышью. Если на кадре несколько объектов — выделите каждый. Для человека на велосипеде размечайте отдельно человека и велосипед, если оба различимы. Сохраняйте даже кадры без нужных объектов (пустой файл будет считаться подтверждением).<p>Клавиши: 1–7 — классы, Ctrl/⌘+Z — отмена, S — сохранить, стрелки ← → — кадры.</p></div>
<label>Текущие рамки (класс и координаты)</label><textarea id="boxes" readonly></textarea><div id="boxEditors"></div><p class="instructions">При повторном появлении того же объекта на другом выбранном кадре вручную задайте ему тот же <b>manual_id</b>. Признак <b>occluded</b> означает частичное перекрытие. Признак <b>ignore</b> используется только для спорных случаев с пояснением в отчёте.</p>
</aside>
<section class="workspace"><div class="legend"><span>Рамки выделяются на изображении 1280×720</span><span id="frameInfo"></span></div>
<div class="canvasWrap"><canvas id="canvas" width="1280" height="720"></canvas></div>
</section></main>
<script>
const cmap={'-1':'#aaaaaa',0:'#ff6b6b',1:'#f7c548',2:'#28d6a1',3:'#d9a0ff',5:'#56acfa',7:'#ff9655'};
const klassNames={'-1':'unknown',0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'};
const frameSel=document.getElementById('frame'),klass=document.getElementById('klass'),canvas=document.getElementById('canvas');
const ctx=canvas.getContext('2d'),img=new Image();let items=[], boxes=[],index=0,down=null,current=null,dirty=false,loading=false;
const msg=(t)=>document.getElementById('message').textContent=t;
function point(event){const r=canvas.getBoundingClientRect();return {x:Math.max(0,Math.min(canvas.width,(event.clientX-r.left)*canvas.width/r.width)),y:Math.max(0,Math.min(canvas.height,(event.clientY-r.top)*canvas.height/r.height))};}
function rect(b){const x=Math.min(b.x1,b.x2),y=Math.min(b.y1,b.y2),w=Math.abs(b.x2-b.x1),h=Math.abs(b.y2-b.y1);return {x1:x,y1:y,x2:x+w,y2:y+h,id:Number(b.id)};}
function drawBox(b,i){b=rect(b); ctx.strokeStyle=cmap[b.id]||'#fff';ctx.lineWidth=3;ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);let label=klassNames[b.id]||'?';ctx.font='17px sans-serif';let tw=ctx.measureText(label).width+12;ctx.fillStyle=ctx.strokeStyle;ctx.fillRect(b.x1,Math.max(0,b.y1-23),tw,23);ctx.fillStyle='#111';ctx.fillText(label,b.x1+6,Math.max(19,b.y1-5));}
function defaultId(id){const pref={'-1':'u',0:'p',1:'b',2:'c',3:'m',5:'bus',7:'t'}[String(id)]||'o';let f=items[index];return pref+f.frame+'_'+(boxes.length+1)}
function renderEditors(){let host=document.getElementById('boxEditors');host.innerHTML='';boxes.forEach((b,i)=>{const div=document.createElement('div');div.className='boxEdit';const label=document.createElement('b');label.textContent=(i+1)+'. '+(klassNames[b.id]||'unknown')+' ';div.append(label);
const inp=document.createElement('input');inp.type='text';inp.value=b.manual_id||'';inp.placeholder='manual_id';inp.title='ID объекта внутри одного видео';inp.onchange=()=>{b.manual_id=inp.value;dirty=true};div.append(inp);
for(const prop of ['occluded','ignore']){const l=document.createElement('label');const cb=document.createElement('input');cb.type='checkbox';cb.checked=Boolean(Number(b[prop]||0));cb.onchange=()=>{b[prop]=cb.checked?1:0;dirty=true};l.append(cb,document.createTextNode(' '+prop));div.append(l)}host.append(div)})}
function render(){ctx.clearRect(0,0,canvas.width,canvas.height);if(img.complete && img.naturalWidth)ctx.drawImage(img,0,0,canvas.width,canvas.height);boxes.forEach(drawBox);if(current)drawBox(current,-1);document.getElementById('boxes').value=boxes.map((b,i)=>`${i+1}. ${klassNames[b.id]} [${[b.x1,b.y1,b.x2,b.y2].map(v=>Math.round(v)).join(', ')}]`).join('\n');}
async function load(i){if(!items.length)return;if(dirty&&!confirm('Есть несохранённые рамки. Перейти без сохранения?')){frameSel.value=index;return;}index=(i+items.length)%items.length;frameSel.value=index;const f=items[index];loading=true;msg('Загрузка кадра...');document.getElementById('frameInfo').textContent=`${f.video_id} · кадр ${f.frame} · ${f.time_s} с · ${f.group}`;
const ann=await fetch('/api/annotations?video='+encodeURIComponent(f.video_id)+'&frame='+f.frame).then(r=>r.json());boxes=(ann.boxes||[]).map(b=>b.normalized?{id:b.id,x1:b.x1*1280,y1:b.y1*720,x2:b.x2*1280,y2:b.y2*720}:b);img.onload=()=>{const ww=img.naturalWidth,hh=img.naturalHeight;boxes=boxes.map(b=>({...b,x1:b.x1*ww/1280,y1:b.y1*hh/720,x2:b.x2*ww/1280,y2:b.y2*hh/720}));canvas.width=ww;canvas.height=hh;loading=false;render();renderEditors();msg('Кадр загружен. Для создания рамки зажмите и протяните мышь.')};img.onerror=()=>msg('Не удалось загрузить изображение.');img.src=`/frame/${f.video_id}/${f.frame}.png`;dirty=false;updateProgress();}
function updateProgress(){document.getElementById('progress').textContent=`Отмечено: ${items.filter(v=>v.checked==='annotated').length} из ${items.length} · текущий ${index+1}/${items.length}`;}
canvas.addEventListener('pointerdown',e=>{if(loading)return;canvas.setPointerCapture(e.pointerId);down=point(e);current={...{x1:down.x,y1:down.y},x2:down.x,y2:down.y,id:Number(klass.value)};render()});
canvas.addEventListener('pointermove',e=>{if(!down)return;const p=point(e);current.x2=p.x;current.y2=p.y;render()});
canvas.addEventListener('pointerup',e=>{if(!down)return;const p=point(e);current.x2=p.x;current.y2=p.y;const b=rect(current);if(b.x2-b.x1>=5&&b.y2-b.y1>=5){b.manual_id=defaultId(b.id);b.occluded=0;b.ignore=b.id===-1?1:0;boxes.push(b);dirty=true;}down=null;current=null;render();renderEditors();});
canvas.addEventListener('pointercancel',()=>{down=null;current=null;render()});
async function save(){if(loading)return;const f=items[index];let response=await fetch('/api/annotations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({video:f.video_id,frame:f.frame,width:canvas.width,height:canvas.height,boxes})});let body=await response.json();if(!response.ok){msg('Ошибка сохранения: '+body.error);return;}f.checked='annotated';dirty=false;updateProgress();msg(`Сохранено: ${body.path}, рамок: ${boxes.length}`);if(index<items.length-1)await load(index+1);else msg('Сохранено! Разметка всех кадров пройдена — проверьте счётчик «Отмечено».');}
frameSel.addEventListener('change',()=>load(Number(frameSel.value)));
document.getElementById('undo').onclick=()=>{boxes.pop();dirty=true;render();renderEditors()};
document.getElementById('clear').onclick=()=>{if(confirm('Удалить все рамки на текущем кадре?')){boxes=[];dirty=true;render();renderEditors()}};
document.getElementById('prev').onclick=()=>load(index-1);document.getElementById('next').onclick=()=>load(index+1);document.getElementById('save').onclick=save;
document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT'||e.target.tagName==='TEXTAREA')return;if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='z'){e.preventDefault();boxes.pop();dirty=true;render();renderEditors()}else if(['1','2','3','4','5','6','7'].includes(e.key)){klass.selectedIndex=Number(e.key)-1}else if(e.key.toLowerCase()==='s'){e.preventDefault();save()}else if(e.key==='ArrowRight')load(index+1);else if(e.key==='ArrowLeft')load(index-1)});
fetch('/api/frames').then(r=>r.json()).then(f=>{items=f;frameSel.innerHTML=items.map((item,i)=>`<option value="${i}">${item.video_id} / ${item.frame} (${item.time_s} c) ${item.checked==='annotated'?'✓':''}</option>`).join('');load(0)}).catch(e=>msg(e.message));
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
</script></body></html>'''

CLASSES={-1,0,1,2,3,5,7}
CLASS_NAMES={-1:'unknown',0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'}
NAME_CLASS={v:k for k,v in CLASS_NAMES.items()}
BOX_FIELDS=['video_id','frame','manual_id','class_name','x1','y1','x2','y2','occluded','ignore']

def app(root):
    csv_path=root/'truth'/'frame_selection.csv'
    if not csv_path.is_file():
        raise SystemExit(f'Не найден {csv_path}. Сначала запустите prepare_frames.py.')
    def read_frames():
        with csv_path.open(newline='',encoding='utf-8') as f:
            return list(csv.DictReader(f))
    def allowed(video,frame):
        return any(r['video_id']==video and str(r['frame'])==str(frame) for r in read_frames())
    class Handler(BaseHTTPRequestHandler):
        def json_response(self,obj,status=200):
            data=json.dumps(obj,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            from urllib.parse import parse_qs
            parsed=urlparse(self.path)
            if parsed.path=='/':
                data=HTML.encode('utf-8');self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
            if parsed.path=='/api/frames':self.json_response(read_frames());return
            if parsed.path=='/api/annotations':
                q=parse_qs(parsed.query);v=q.get('video',[''])[0];f=q.get('frame',[''])[0]
                if not allowed(v,f):self.json_response({'error':'Unknown frame'},404);return
                path=root/'truth'/'labels'/v/(str(f)+'.txt');boxes=[]
                csv_box=root/'truth'/'boxes.csv'
                if csv_box.exists():
                    with csv_box.open(newline='',encoding='utf-8') as stream:
                        for row in csv.DictReader(stream):
                            if row.get('video_id')==v and row.get('frame')==str(f):
                                boxes.append({'id':NAME_CLASS.get(row['class_name'],-1),'x1':float(row['x1']),'y1':float(row['y1']),'x2':float(row['x2']),'y2':float(row['y2']),'manual_id':row['manual_id'],'occluded':int(row['occluded']),'ignore':int(row['ignore'])})
                if boxes:
                    self.json_response({'boxes':boxes});return
                if path.exists():
                    for line in path.read_text(encoding='utf-8').splitlines():
                        a=line.split()
                        if len(a)==5:
                            c,cx,cy,w,h=map(float,a)
                            boxes.append({'id':int(c),'x1':cx-w/2,'y1':cy-h/2,'x2':cx+w/2,'y2':cy+h/2,'normalized':True})
                # Existing YOLO coordinates are stored normalized; render to native pixels in client instead.
                self.json_response({'boxes':boxes});return
            p=parsed.path.split('/')
            if len(p)==4 and p[1]=='frame' and p[2] in ('tune','test') and p[3].endswith('.png'):
                v=p[2];f=p[3][:-4]
                if not f.isdecimal() or not allowed(v,f):self.json_response({'error':'Unknown frame'},404);return
                path=root/'truth'/'frames'/v/(str(f)+'.png')
                if not path.is_file():self.json_response({'error':'Image not found'},404);return
                data=path.read_bytes();self.send_response(200);self.send_header('Content-Type','image/png');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
            self.json_response({'error':'Not found'},404)
        def do_POST(self):
            if urlparse(self.path).path!='/api/annotations':self.json_response({'error':'Not found'},404);return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<200000:self.json_response({'error':'Invalid content length'},413);return
                obj=json.loads(self.rfile.read(n))
                video=obj['video'];frame=int(obj['frame']);w=float(obj['width']);h=float(obj['height']);boxes=obj['boxes']
                if video not in ('tune','test') or not allowed(video,frame):raise ValueError('Unknown frame')
                if not all(math.isfinite(t) for t in (w,h)) or not (100<=w<=4096 and 100<=h<=4096):raise ValueError('Invalid image resolution')
                if not isinstance(boxes,list) or len(boxes)>250:raise ValueError('Invalid number of boxes')
                lines=[];csv_records=[]
                for idx,box in enumerate(boxes):
                    c=int(box['id']);x1=float(box['x1']);y1=float(box['y1']);x2=float(box['x2']);y2=float(box['y2'])
                    if c not in CLASSES or not all(map(math.isfinite,(x1,y1,x2,y2))) or not (0<=x1<x2<=w and 0<=y1<y2<=h):raise ValueError('Invalid box')
                    manual_id=str(box.get('manual_id') or f'o{frame}_{idx+1}').strip()
                    if not (1<=len(manual_id)<=40) or not all(ch.isalnum() or ch in '_-' for ch in manual_id):raise ValueError('Bad manual_id (letters, numbers, _ and - only)')
                    occ=int(box.get('occluded',0));ign=int(box.get('ignore',0))
                    if occ not in (0,1) or ign not in (0,1):raise ValueError('occluded and ignore must be 0 or 1')
                    if c==-1:ign=1
                    csv_records.append({'video_id':video,'frame':frame,'manual_id':manual_id,'class_name':CLASS_NAMES[c],'x1':round(x1),'y1':round(y1),'x2':round(x2),'y2':round(y2),'occluded':occ,'ignore':ign})
                    if c!=-1:lines.append(f'{c} {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n')
                out=root/'truth'/'labels'/video/(str(frame)+'.txt');out.parent.mkdir(parents=True,exist_ok=True)
                csv_box=root/'truth'/'boxes.csv'
                prior=[]
                if csv_box.exists():
                    with csv_box.open(newline='',encoding='utf-8') as stream:
                        prior=[x for x in csv.DictReader(stream) if not (x.get('video_id')==video and x.get('frame')==str(frame))]
                with csv_box.open('w',newline='',encoding='utf-8') as stream:
                    writer=csv.DictWriter(stream,fieldnames=BOX_FIELDS);writer.writeheader();writer.writerows(prior+csv_records)
                out.write_text(''.join(lines),encoding='utf-8')
                with csv_path.open(newline='',encoding='utf-8') as f:r=csv.DictReader(f);fieldnames=r.fieldnames;rows=list(r)
                for r in rows:
                    if r['video_id']==video and int(r['frame'])==frame:r['checked']='annotated'
                with csv_path.open('w',newline='',encoding='utf-8') as f:
                    writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)
                self.json_response({'ok':True,'path':str(out.relative_to(root)),'n':len(csv_records)})
            except (ValueError,KeyError,TypeError,OverflowError) as exc:self.json_response({'error':str(exc)},400)
    return Handler


def main():
    parser=argparse.ArgumentParser(description='Interactive browser annotation for LR3')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    host='127.0.0.1';server=ThreadingHTTPServer((host,args.port),app(args.root.resolve()))
    url=f'http://{host}:{server.server_port}'
    print(f'Откройте {url} для ручной разметки; Ctrl+C — остановить сервер.')
    if not args.no_browser:threading.Timer(.6,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=='__main__':main()
