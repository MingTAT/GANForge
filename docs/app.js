(()=>{
'use strict'
const $=id=>document.getElementById(id),root=$('app'),on=(id,f)=>$(id).onclick=f,loop=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('')
const net=[Forge.generator(ORIGINAL),Forge.generator(ALIGNED)]
const pad=x=>String(x).padStart(2,'0')
let timer=null,used=false,stage
let secondary=null,cleanup=null
const end=()=>{clearInterval(timer);timer=null;clearInterval(secondary);secondary=null}
const btn=(id,t,cl='')=>'<button id="'+id+'" class="'+cl+'">'+t+'</button>'
const sel=(id,name,items,n=0)=>'<select id="'+id+'" aria-label="'+name+'">'+items.map((a,i)=>'<option value="'+i+'" '+(i===n?'selected':'')+'>'+a+'</option>').join('')+'</select>'
const groups=['2023 原模型','2026 调整组']
const cell=(id,name)=>'<canvas role="img" id="'+id+'" aria-label="'+name+'" width="28" height="28"></canvas>'
const title=(k,t,note)=>'<div class="section"><div class="eyebrow">'+k+'</div><h1>'+t+'</h1><p>'+note+'</p></div>'
function paint(el,arr,holes=[],gray=false){
 if(typeof el==='string')el=$(el)
 const c=el.getContext('2d'),out=c.createImageData(28,28)
 for(let i=0;i<784;i++)out.data.set(gray?[arr[i],arr[i],arr[i],255]:[13,43,102,arr[i]],i*4)
 for(const h of holes)for(const i of h.pixels)out.data.set([206,71,36,200],i*4)
 c.putImageData(out,0,0)
}
function slide(el){el.style.setProperty('--v',100*el.value/el.max+'%')}
function paper(c,ink,mode,t,marked){
 const z=c.getContext('2d')
 if(c.width!==1680){c.width=1680;c.height=1250}
 z.setTransform(2,0,0,2,0,0);z.clearRect(0,0,840,625)
 z.lineWidth=1
 const cx=428,cy=302,pi=Math.PI
 const line=(x,y,X,Y,col)=>{z.beginPath();z.strokeStyle=col;z.moveTo(x,y);z.lineTo(X,Y);z.stroke()}
 const dot=(x,y,r,col)=>{z.beginPath();z.fillStyle=col;z.arc(x,y,r,0,2*pi);z.fill()}
 const blue='#2857b5',drab='#476191',red='#c7492f'
 let r=131
 const rnd=()=>(r=(Math.imul(1664525,r)+1013904223)>>>0)/4294967296
 function txt(str,x,y,col=drab){z.fillStyle=col;z.font='15px ui-monospace, Menlo, monospace';z.fillText(str,x,y)}
 const cross=(x,y)=>{line(x-7,y,x+7,y,'#6980a0');line(x,y-7,x,y+7,'#6980a0')}
 for(let y=38;y<577;y+=18)for(let x=69;x<815;x+=18){
   const d=Math.hypot((x-cx)/390,(y-cy)/290)
   if(d<1.05)dot(x,y,.95,'rgba(43,80,141,'+Math.max(.01,.29-d*.19)+')')
 }
 for(let a of [0,1])for(let b of [0,1])cross(135+590*a,51+502*b)
 for(let i=0;i<=100;i++){
  const a=(i*2.62-222)*pi/180
  const x=Math.cos(a),y=Math.sin(a),s=i===t?17:i%10===0?10:3
  line(cx+x*263,cy+y*263,cx+x*(263+s),cy+y*(263+s),i===t?red:'#94a5bc')
  if(i===t)dot(cx+x*263,cy+y*263,4.5,red)
 }
 for(let i=0;i<4;i++){
  z.beginPath();z.strokeStyle=['#9faec866','#667fa866','#5476aa91','#9aaac566'][i]
  z.ellipse(cx,cy,365+i*16,70+i*25,-.38+i*.035,0,2*pi);z.stroke()
 }
 z.beginPath();z.strokeStyle='#8aa0c266';z.arc(cx,cy,250,0,2*pi);z.stroke()
 const rad=(t*.013-.19)*Math.PI
 const xr=Math.cos(rad)*397,yr=Math.sin(rad)*120
 dot(cx+.952*xr+.305*yr,cy-.305*xr+.952*yr,5,red)
 txt('Z₁',53,422);txt('Z₂',786,207);txt('28 × 28',644,42)
 const scale=16.5
 if(mode===1){
   const grid=marked?Metrics.mask(ink):ink
   const temp=document.createElement('canvas');temp.width=temp.height=28
   paint(temp,grid,marked?Metrics.holes(ink):[])
   z.imageSmoothingEnabled=false;z.drawImage(temp,cx-231,cy-231,462,462)
 }else{
   const sample=(x,y)=>x<0||y<0||x>27||y>27?0:ink[28*y+x]/255
   for(let iy=0;iy<122;iy++)for(let ix=0;ix<122;ix++){
     const X=ix*4.2-256+(iy%2)*2.1,Y=iy*4.2-256
     const u=X/scale+13.5,v=Y/scale+13.5,x=Math.floor(u),y=Math.floor(v)
     const k=u-x,l=v-y,mag=((1-k)*sample(x,y)+k*sample(x+1,y))*(1-l)+l*((1-k)*sample(x,y+1)+k*sample(x+1,y+1))
     const a=rnd(),b=rnd(),j=rnd(),w=rnd()
     if(mag<.075||mag<.30&&j>.32)continue
     const s=5*(1-mag),d=mag**1.35
     dot(cx+X+(a-.5)*s,cy+Y+(b-.5)*s,(.53+d*2.65)*(.74+w*.44),'rgba('+(a<.34?'11,43,110':a<.85?'14,63,156':'40,94,185')+','+Math.min(1,mag*1.15)+')')
   }
   for(let i=0;i<3600;i++){
     const u=rnd()*28,v=rnd()*28,m=sample(u|0,v|0)
     const f=rnd(),b=rnd(),a=rnd(),h=rnd()
     if(m<.38)continue
     const drift=(f**5)*(1-m*.45)*163
     const X=cx+(u-14)*scale-drift,Y=cy+(v-14)*scale+drift*(.35+(h-.5)*.38)
     dot(X,Y,.24+b*1.33,'rgba(10,53,132,'+(.18+a*.68)+')')
   }
 }
 if(marked&&mode===1)txt('128 / 255',72,71,red)
}
function studio(){
 let left=3,right=8,t=0,v=0,mode=0,mark=null,flat=false,cache=new Map()
 const digits=Array.from({length:10},(_,i)=>i)
 const steps=[0,12,25,38,50,62,75,88,100]
 root.innerHTML='<section class="hero"><div class="intro"><div class="eyebrow">2023 — 2026　/　LATENT SPACE</div><h1 id="question"></h1><p id="prompt"></p><div class="in">'+btn('auto','播放','solid')+btn('stop','我看见 8 了')+'</div></div><div class="plate" id="plate">'+cell('plateCanvas','模型当前生成的手写数字')+'<output class="fig" id="fig"></output>'+btn('display','查看像素')+'</div></section>'+
 '<section class="striparea"><div class="row"><strong id="reading"></strong><span class="mono">拖动红点，或选择下方任意一帧</span></div><div class="track"><div class="film">'+steps.map((x,i)=>btn('f'+i,cell('a'+i,'插值 '+x+'%'),'frame')).join('')+'</div><div class="rail"><input id="progress" aria-label="插值比例" type="range" min="0" max="100" value="0"></div><div class="labels">'+steps.map((x,i)=>'<span id="lab'+i+'">'+x+'%</span>').join('')+'</div></div></section>'+
 '<section id="reveal" class="reveal" aria-live="polite" hidden></section>'+
 '<div class="row tune"><div class="in"><label for="model">生成器</label>'+sel('model','生成器',groups)+'<label for="from">从</label>'+sel('from','起点',digits,3)+' → '+sel('to','终点',digits,8)+btn('rand','随机一组 ↗')+btn('reset','复位')+'</div><label id="flatbox"><input type="checkbox" id="flat"> 保留原始灰底</label></div>'+
 '<p class="note" id="note"></p>'
 const explore=explorer(()=>{pause();return {v,left,right,t}})
 function get(x){
   if(!cache.has(x))cache.set(x,Metrics.ink(net[v].blend(left,right,x/100),!v&&!flat))
   return cache.get(x)
 }
 function plot(){
  explore(v,left,right,t,flat?Metrics.ink(net[v].blend(left,right,t/100),true):get(t));
  $('progress').value=t;slide($('progress'))
  $('reading').textContent=left+'　⟶　'+right+'　　 '+t+'%'
  $('fig').textContent='α = '+(t/100).toFixed(2)
  $('display').textContent=mode?'切回墨点':'查看像素'
  $('plateCanvas').setAttribute('aria-label','模型从 '+left+' 到 '+right+'，插值 '+t+'%')
  paper($('plateCanvas'),get(t),mode,t,mark!==null&&!flat)
  for(const [i,x] of steps.entries()){
   $('lab'+i).className=x===t?'now':''
   $('f'+i).classList.toggle('chosen',x===t)
  }
 }
 function playText(){ $('auto').innerHTML=timer?'<span>Ⅱ</span>暂停':'<span>▶</span>'+(t===100?'重播':'播放变化') }
 function pause(){end();playText()}
 function choose(x){t=x;pause();plot()}
 function refresh(){
  pause();cache.clear();mark=null;$('reveal').hidden=true
  v=+$('model').value;left=+$('from').value;right=+$('to').value
  $('flatbox').hidden=!!v;flat=!v&&$('flat').checked
  $('question').innerHTML=left!==right?'<i>'+left+'</i> 在哪一刻<br>变成了 <i>'+right+'</i>？':'两个相同的<br>数字 <i>'+left+'</i>'
  $('prompt').textContent=left===right?'两个端点用了同一组输入。滑动时，笔画会留在原地。试着换一个终点。':'拖动时间轴。当你第一次认出 '+right+'，就按下按钮，看看那一刻的笔画。'
  $('stop').textContent='我看见 '+right+' 了';$('stop').disabled=left===right;$('auto').disabled=left===right
  $('note').textContent=(v?'2026 年调整组有些数字并不容易辨认，端点编号是识别器寻找的目标。':'这是 2023 年的生成器。默认压低灰底，把亮度映射为蓝色墨点，可随时查看像素。')+' 两端由识别器辅助挑选。每一步都在 100 维输入之间插值，再由浏览器里的模型生成。'
  steps.forEach((x,i)=>{paint('a'+i,get(x));on('f'+i,()=>choose(x))})
  choose(0)
 }
 on('auto',()=>{
  if(timer)return pause()
  if(t===100)t=0
  plot();timer=setInterval(()=>{t++;plot();if(t>=100)pause()},85);playText()
 })
 function reveal(){
  pause();mark=t
  const canonical=left===3&&right===8&&v===0,correct=x=>Metrics.ink(net[v].blend(left,right,x/100),!v)
  const first=canonical?[...new Set([mark,58,69])]:[...new Set([0,mark,100])]
  const qty=Metrics.holes(correct(mark)).length
  $('prompt').textContent='你在 '+mark+'% 认出了 '+right+'。'+(canonical?'上圈在 58% 闭合，下圈在 69% 闭合。':'这一帧里有 '+qty+' 个封闭区域。')+'往下看这几帧的对照。'
  $('reveal').hidden=false
  $('reveal').innerHTML='<div><div class="mono">YOUR FRAME　/　'+mark+'%</div><h2>你停在了 '+mark+'%</h2><p>'+(canonical?'走到 58% 时上圈闭合，到 69% 时下圈也合上了。':'这一帧有 '+qty+' 个封闭区域。单凭圈数不能判断它是什么数字。')+' 点击小图查看对应帧。红色标记至少 8 个像素的封闭空白，按亮度 128 分界，沿上下左右检查连通性。'+(v?'':' 测量时已压低灰底。')+'</p></div><div class="in">'+first.map((x,i)=>btn('jump'+i,cell('hit'+i,'封闭区域')+x+'%')).join('')+'</div>'
  first.forEach((x,i)=>{const a=correct(x);paint('hit'+i,Metrics.mask(a),Metrics.holes(a));on('jump'+i,()=>{if(flat){flat=false;$('flat').checked=false;cache.clear();steps.forEach((m,k)=>paint('a'+k,get(m)))}mode=1;choose(x)})})
 }
 on('stop',reveal)
 $('progress').oninput=e=>choose(+e.target.value)
 on('display',()=>{mode=1-mode;plot()})
 const drag=$('plateCanvas');let dragStart
 drag.onpointerdown=e=>{dragStart=[e.clientX,t];drag.setPointerCapture(e.pointerId);pause()}
 drag.onpointermove=e=>{if(dragStart)choose(Math.min(100,Math.max(0,Math.round(dragStart[1]+(e.clientX-dragStart[0])*150/drag.clientWidth))))}
 drag.onlostpointercapture=()=>dragStart=null
 for(const id of ['from','to','model','flat'])$(id).onchange=refresh
 on('rand',()=>{const i=Math.floor(Math.random()*10);$('from').value=i;$('to').value=(i+1+Math.floor(Math.random()*9))%10;refresh()})
 on('reset',()=>{mode=0;$('flat').checked=false;$('model').value=0;$('from').value=3;$('to').value=8;refresh()})
 refresh()
}


function critic(){
 root.innerHTML=title('02　/　DISCRIMINATOR','只差一个像素。','这张 8 是人写的。把它往右挪一格，再看看 2023 年的判别器怎么想。你也可以清空画板，自己写一个数字。')+
 '<section class="sandbox sheet"><div><div class="row">'+sel('sample','示例',['真迹 8　·　MNIST 844','真迹 4　·　MNIST 1549','手写画板'])+'<div class="in">'+btn('brush','橡皮擦')+btn('erase','清空')+'</div></div><div class="pad">'+cell('draw','手写或擦除，松手后重新计算')+'</div><div class="row">'+btn('left','← 左移一格')+btn('right','右移一格 →','solid')+btn('undo','撤销')+btn('original','复位')+'</div></div>'+
 '<div><div class="eyebrow">D ( x )　/　2023</div><div class="scoregrid"><div>上一次<b id="before"></b><small id="prevVerdict"></small></div><div>现在<b id="after"></b><small id="newVerdict"></small></div></div><p id="verdict" aria-live="polite"></p><h3>遮住哪一笔，结果会变？</h3><div id="analysis"><div id="map"></div><div><p class="small" id="effect"></p><div class="small">蓝色区域移除后分数下降，红色则相反。颜色深浅按本图的影响大小排列。</div></div></div><p class="small">点击色块，试着擦掉对应的 4 × 4 像素。可以撤销，也可以直接在画板上改写。</p></div></section>'+
 '<p class="note">第一个例子从 128 张真图中选出，右移一格后评分变化最大。示例编号从 0 开始。分数是原判别器对真图的倾向，0.5 为分界线。它没有学习数字类别，分数也无法衡量字写得好不好。遮挡实验比较的是激活函数之前的数值。手写内容只在设备上处理。</p>'
 const pool=Forge.decode(ORIGINAL.bank.real),canvas=$('draw')
 let a,undo=[],drawing=false,rub=false,last=null,prior=null
 function update(){
  const now=Critic.score(a),old=prior===null?null:Critic.score(prior)
  const verdict=x=>x>=.5?'判为真图':'判为生成图'
  paint(canvas,a)
  $('before').textContent=old===null?'—':old.toFixed(5);$('after').textContent=now.toFixed(5)
  $('prevVerdict').textContent=old===null?'尚未修改':verdict(old)
  $('newVerdict').textContent=verdict(now);$('after').className=now<.5?'bad':''
  $('verdict').textContent=!a.some(Boolean)?'画板为空。试着在方格中写一个数字。':old===null?'试试右移一格。':(verdict(now)!==verdict(old)?'判断翻转了。':'判断没有翻转。')+'分数变化 '+(now-old>=0?'+':'')+(now-old).toFixed(5)+'。'
  $('undo').disabled=!undo.length
  const impact=Critic.occlusion(a),max=Math.max(...impact.map(Math.abs),.000001)
  $('map').innerHTML=loop(49,i=>'<button id="m'+i+'" aria-label="擦除第 '+(Math.floor(i/7)+1)+' 行第 '+(i%7+1)+' 列" style="background:rgba('+(impact[i]>=0?'22,63,143':'194,61,37')+','+(.075+.91*Math.abs(impact[i])/max)+')"></button>')
  const summary=i=>{const q=1/(1+Math.exp(-(Critic.logit(a)-impact[i])));$('effect').textContent='遮住第 '+(1+Math.floor(i/7))+' 行第 '+(i%7+1)+' 列，分数会变成 '+q.toFixed(5)+'。'}
  summary(impact.map(Math.abs).indexOf(Math.max(...impact.map(Math.abs))))
  impact.forEach((d,i)=>{
   const b=$('m'+i);b.onfocus=b.onmouseenter=()=>summary(i)
   b.onclick=()=>{remember();a=a.map((v,k)=>((k/112|0)*7+Math.floor(k%28/4))===i?0:v);update()}
  })
 }
 function remember(){undo.push(a.slice());if(undo.length>40)undo.shift();prior=a.slice()}
 function load(){
  const idx=[12,49,-1][+$('sample').value];a=idx<0?new Uint8Array(784):pool.slice(784*idx,784*(idx+1))
  prior=null;undo=[];drawing=false;rub=false;$('brush').setAttribute('aria-pressed',false);update()
 }
 function shift(n){remember();a=a.map((v,i)=>i%28-n<0||i%28-n>27?0:a[i-n]);update()}
 on('left',()=>shift(-1));on('right',()=>shift(1));on('original',load);$('sample').onchange=load
 on('brush',()=>{rub=!rub;$('brush').setAttribute('aria-pressed',rub)})
 on('erase',()=>{remember();a.fill(0);rub=false;$('brush').setAttribute('aria-pressed',false);update()})
 on('undo',()=>{if(undo.length){prior=a.slice();a=undo.pop();update()}})
 function draw(e){
   const rect=canvas.getBoundingClientRect(),x=(e.clientX-rect.left)/rect.width*28,y=(e.clientY-rect.top)/rect.height*28
   if(!last)last=[x,y]
   const N=Math.max(1,Math.ceil(Math.hypot(x-last[0],y-last[1])*2))
   for(let k=1;k<=N;k++){
    const xx=last[0]+(x-last[0])*k/N,yy=last[1]+(y-last[1])*k/N
    for(let j=0;j<784;j++){
     const dist=Math.hypot(j%28+.5-xx,(j/28|0)+.5-yy),value=Math.max(0,Math.min(1,(rub?2.8:1.85)-dist))*255
     a[j]=rub?Math.min(a[j],255-value):Math.max(a[j],value)
    }
   }
   last=[x,y];paint(canvas,a)
 }
 canvas.onpointerdown=e=>{if(drawing)return;canvas.setPointerCapture(e.pointerId);drawing=true;last=null;remember();draw(e)}
 canvas.onpointermove=e=>{if(drawing&&canvas.hasPointerCapture(e.pointerId))draw(e)}
 canvas.onpointercancel=canvas.onpointerup=canvas.onlostpointercapture=()=>{if(drawing){drawing=false;update()}}
 load()
}
const timings=[0,1,2,5,10,20,30,50,75,100]
function scrub(ticks,init,draw,extra=''){
 $('scrub').innerHTML='<div class="controls">'+btn('advance','▶ 播放','solid')+'<input type="range" min="0" max="'+(ticks.length-1)+'" value="'+init+'" aria-label="训练轮次" id="seek"><strong id="epoch"></strong>'+extra+'</div><div class="tickbar">'+ticks.map((t,i)=>btn('jump'+i,t)).join('')+'</div>'
 let n=init
 function show(){const slider=$('seek');slider.value=n;slide(slider);$('epoch').textContent='第 '+ticks[n]+' 轮';ticks.forEach((_,i)=>$('jump'+i).setAttribute('aria-pressed',i===n));draw(ticks[n])}
 const pause=()=>{clearInterval(timer);timer=null;$('advance').textContent='▶ 播放'}
 ticks.forEach((_,i)=>on('jump'+i,()=>{pause();n=i;show()}))
 $('seek').oninput=e=>{pause();n=+e.target.value;show()}
 on('advance',()=>{if(timer)return pause();if(n===ticks.length-1){n=0;show()}
  $('advance').textContent='Ⅱ 暂停';timer=setInterval(()=>{n++;show();if(n===ticks.length-1)pause()},1200)})
 show();return show
}
function spread(el,data,first,active,choose){
 $(el).innerHTML=loop(8,i=>'<button aria-pressed="'+(active===i)+'" aria-label="输入 '+(i+first+1)+'">'+cell(el+i,'固定输入的输出')+pad(i+first+1)+'</button>')
 Array.from($(el).children).forEach((b,i)=>{paint(el+i,data.subarray((first+i)*784,(first+i+1)*784));b.onclick=()=>choose(i)})
}
const reel=(mode,t)=>Study.reel(window,mode,t,Forge.decode)
function fullScrub(draw,extra){
 let n=0
 $('scrub').innerHTML='<div class="controls">'+btn('advance','▶ 播放','solid')+'<input type="range" min="0" max="100" value="0" aria-label="训练轮次" id="seek"><strong id="epoch"></strong>'+extra+'</div><div class="tickbar">'+timings.map((t,i)=>btn('jump'+i,t)).join('')+'</div>'
 function show(nxt=n){
  n=nxt;$('seek').value=n;slide($('seek'));$('epoch').textContent='第 '+n+' 轮'
  timings.forEach((_,i)=>$('jump'+i).setAttribute('aria-pressed',timings[i]===n));draw(n)
 }
 const pause=()=>{clearInterval(timer);timer=null;$('advance').textContent='▶ 播放'}
 timings.forEach((t,i)=>on('jump'+i,()=>{pause();show(t)}))
 $('seek').oninput=e=>{pause();show(+e.target.value)}
 on('advance',()=>{if(timer)return pause();if(n===100)show(0)
  $('advance').textContent='Ⅱ 暂停';timer=setInterval(()=>{show(n+1);if(n>=100)pause()},200)})
 show();return ()=>show()
}
function replay(){
 root.innerHTML=title('03　/　TRAINING REPLAY','同一团噪声，后来呢？','两次训练从相同的随机权重出发。选中一列，前后拖动轮次，看同一个输入如何长出不同的笔画。')+
 '<div id="scrub"></div><section class="sheet grow">'+['旧设置 · 2026 复现','调整组 · 2026 重训'].map((v,i)=>'<div class="row"><h3>'+v+'</h3><span class="mono" id="loss'+i+'"></span></div><div class="stack" id="s'+i+'"></div>').join('')+'</section>'+
 '<section class="sheet inlinegrid"><div><h2 id="probe"></h2><p id="diff"></p><p class="small">两组采用不同的真图范围、批量大小和 Adam 参数，无法把差别归因于一个因素。D 和 G 分别表示判别器与生成器的平均损失。</p><a class="jump" href="#controls">单独调整一个条件 ↗</a></div><div id="trip"></div></section><p class="note">2023 年没有保存中间权重。2027 年沿用 2026 年的设置重训，逐像素核对 640 张历史样图，现可逐轮查看全部 32 列。下方时钟沿用 2026 年的实测用时，画面未经插帧。旧设置真图取值 0 到 1，批量 32，β₁ 为 0.9。调整组取值 −1 到 1，批量 64，β₁ 为 0.5。</p>'
 let pick=2
 root.insertAdjacentHTML('beforeend', timeInspector())
 const sync=frameInspector()
 const show=fullScrub(t=>{

  const offset=+$('group').value*8,slot=offset+pick
  sync(t,slot)
  const rows=['legacy','aligned'].map((k,i)=>{
   const rec=JOURNEY.stream[k][t];const data=reel(k,t)
   spread('s'+i,data,offset,pick,j=>{pick=j;show()})
   $('loss'+i).textContent=t?'D '+rec.loss[0].toFixed(3)+'　G '+rec.loss[1].toFixed(3)+'　'+JOURNEY.stream[k][t].wall.toFixed(1)+' s':'初始化'
   return data.slice(slot*784,(slot+1)*784)
  })
  $('trip').innerHTML=['旧设置','调整组','绝对差值'].map((x,i)=>'<div>'+cell('look'+i,x)+x+'</div>').join('')
  paint('look0',rows[0]);paint('look1',rows[1]);paint('look2',rows[0].map((v,i)=>Math.abs(v-rows[1][i])))
  $('probe').textContent='固定输入 '+pad(slot+1)
  $('diff').textContent='逐像素平均差值为 '+Metrics.mad(...rows).toFixed(2)+'（灰度范围 0 – 255）。差值图上墨色越深，两组在这个位置的差别越大。'
 },sel('group','固定输入分组',['输入 01 – 08','输入 09 – 16','输入 17 – 24','输入 25 – 32']))
 $('group').onchange=show
}


// The nearest example follows the main slider. A second, independent probe
// lets readers perturb one dimension without changing that audited query.
function explorer(stop){
 const lookups=[]
 root.insertAdjacentHTML('beforeend',
 '<section class="sheet inlinegrid"><div><div class="eyebrow">01 A　/　NEAREST NEIGHBOUR</div><h2>它在重复训练样本吗？</h2><p id="neighbourText"></p><p class="small">沿时间轴拖动，观察哪一张真迹最接近。差值图越深，两个像素相差越大。原模型先压低灰底。相似度只描述这一帧，不能证明模型记住了某张图。</p></div><div class="samples">'+
 ['生成图','最近真迹','绝对差值'].map((s,i)=>'<figure>'+cell('near'+i,s)+'<figcaption>'+s+'</figcaption></figure>').join('')+'</div></section>'+
 '<section class="sheet"><div class="eyebrow">01 B　/　SINGLE COORDINATE</div><h2>只动一个数，哪一笔变了？</h2><p>固定上面的字形，在 100 个输入中只改变一个。可以先让模型逐个试一遍，找出最能改变粗细或倾角的那个数。</p>'+
 '<div class="in focusbar">'+btn('widest','寻找粗细变化')+btn('tilted','寻找倾角变化')+sel('dimension','输入坐标',Array.from({length:100},(_,i)=>'第 '+(i+1)+' 维'))+btn('restoreZ','归零')+'</div>'+
 '<div class="inlinegrid"><div><div class="row"><label for="perturb">在原坐标上加</label><output class="mono" id="bump"></output></div><input type="range" min="0" max="600" value="300" id="perturb" aria-label="单个坐标偏移量"><p id="probeText" aria-live="polite"></p><p class="small" id="axisText">方向随起点变化，调整一维有时会同时影响好几处笔画。</p></div><div class="samples">'+
 ['原输入','改动后','差值'].map((s,i)=>'<figure>'+cell('probeImage'+i,s)+'<figcaption>'+s+'</figcaption></figure>').join('')+'</div></div>'+
 '<details class="explain"><summary>数字怎样算出来？</summary><p>在量化生成器的每对端点之间取 101 帧，逐一与全部对应训练图比较 784 个灰度值的均方根误差，网页按预先算好的索引读取原图。笔画按亮度 128 切分。用两倍面积除以四边周长估计粗细，用笔画像素的横坐标对纵坐标回归估计倾角，上端偏右为正。自动搜索逐一对比每维原值加减 1.5 的测量差，选差值最大的一维。灰度、形状和连笔都会影响这些估计。</p></details></section>')
 let state=null, current=null
 function adjust(h){
  const {v,left,right,t}=state
  const point=net[v].vector(left,right,t/100)
  point[+$('dimension').value]+=h
  return Metrics.ink(net[v].infer(point),v===0)
 }
 function showVariation(){
  const h=(+$('perturb').value-300)/100
  const img=h?adjust(h):current
  const before=Metrics.shape(current),after=Metrics.shape(img)
  slide($('perturb'))
  $('bump').textContent=(h>0?'+':'')+h.toFixed(2)
  paint('probeImage0',current);paint('probeImage1',img)
  paint('probeImage2',img.map((v,i)=>Math.abs(v-current[i])))
  const angle=x=>x===null?'无轮廓':x.toFixed(1)+'°'
  $('probeText').textContent='估计粗细 '+before.width.toFixed(2)+' → '+after.width.toFixed(2)+' 像素　倾角 '+angle(before.slant)+' → '+angle(after.slant)
 }
 function find(kind){
  stop()
  let max=-1,best=0
  for(let n=0;n<100;n++){
   $('dimension').value=n
   const a=Metrics.shape(adjust(-1.5))[kind],b=Metrics.shape(adjust(1.5))[kind]
   if(a!==null&&b!==null&&Math.abs(a-b)>max){best=n;max=Math.abs(a-b)}
  }
  $('dimension').value=best
  $('perturb').value=max>0?450:300
  $('axisText').textContent=max>0?'在这一帧，第 '+(best+1)+' 维的两端（−1.5 和 +1.5）相差 '+max.toFixed(2)+(kind==='width'?' 像素。':'°。')+'滑动观察中间的变化。':'这一帧没有找到可辨认的变化，换一个起点试试。'
  showVariation()
 }
 on('widest',()=>find('width'));on('tilted',()=>find('slant'))
 on('restoreZ',()=>{$('perturb').value=300;showVariation()})
 $('perturb').oninput=()=>{stop();showVariation()}
 $('dimension').onchange=()=>{stop();$('axisText').textContent='拖动滑块，只改变当前选择的一个输入。';showVariation()}
 return (v,left,right,t,ink)=>{
  current=ink;state={v,left,right,t}
  const lookup=lookups[v]??=Forge.neighbours(NEAREST[v])
  const hit=lookup(left,right,t)
  const dist=Metrics.rms(ink,hit.data)
  paint('near0',ink);paint('near1',hit.data)
  paint('near2',ink.map((value,i)=>Math.abs(value-hit.data[i])))
  $('neighbourText').textContent='在 '+hit.count.toLocaleString('en-US')+' 张训练图里，最接近的是编号 '+hit.id+' 的「'+hit.label+'」（从 0 计）。每像素均方根误差 '+dist.toFixed(2)+' / 255。'+(dist===0?'两图逐像素相同。':'两图仍有差别。')
  $('axisText').textContent='方向随起点变化，调整一维有时会同时影响好几处笔画。'
  $('perturb').value=300;showVariation()
 }
}

function timeInspector(){
 return '<section class="sheet"><div class="eyebrow">03 A　/　32 SEEDS · 101 FRAMES</div><h2>每一轮，都留下一张。</h2><p>正在跟踪 <strong id="seedWatch"></strong>。在上方任选一列，秒表跟着切换。选择一条训练记录，拖动秒表。画面停在这个时刻已完成的最后一轮，没有合成中间帧。</p>'+
 '<div class="inlinegrid"><div><div class="in focusbar">'+sel('series','选择计时轨迹',['旧设置','调整组'],1)+btn('runSeconds','▶ 逐轮看')+'</div><div class="row"><label for="seconds">实际训练时间</label><span class="mono" id="elapsed"></span></div><input id="seconds" type="range" min="0" max="1" step="0.0001" value="0"><div class="row">'+btn('backTime','上一轮')+btn('forwardTime','下一轮')+'</div><p id="lossReadout"></p><p class="small">这里可以单独逐轮查看。使用 2026 年记录的耗时和损失，2027 年复跑补齐所有列，逐轮核对第 03 列与十个检查点。</p></div><div class="samples">'+['初始化','这一轮','最后一轮'].map((s,i)=>'<figure>'+cell('snapshotAt'+i,s)+'<figcaption>'+s+'</figcaption></figure>').join('')+'</div></div>'+
 '<div class="contest"><h3>这一步谁在学？</h3><div id="process"></div><p id="processNote"></p></div></section>'
}
function frameInspector(){
 let epoch=0,idx=2
 const data=()=>JOURNEY.stream[+$('series').value?'aligned':'legacy']
 function halt(){clearInterval(secondary);secondary=null;$('runSeconds').textContent='▶ 逐轮看'}
 function seek(t,exact=true){
  epoch=t
  const frames=data(),frame=frames[t],el=$('seconds')
  el.max=frames[100].wall
  if(exact)el.value=frame.wall
  slide(el)
  $('elapsed').textContent=Number(el.value).toFixed(1)+' / '+frames[100].wall.toFixed(1)+' s'
  $('backTime').disabled=t===0;$('forwardTime').disabled=t===100
  $('lossReadout').textContent='第 '+t+' 轮　'+(t?'判别器损失 '+frame.loss[0].toFixed(3)+'　生成器损失 '+frame.loss[1].toFixed(3):'还没看过训练样本。')
  ;[frames[0],frame,frames[100]].forEach((r,i)=>paint('snapshotAt'+i,reel(+$('series').value?'aligned':'legacy',[0,t,100][i]).subarray(idx*784,idx*784+784)))
 }
 $('seconds').oninput=e=>{halt();let n=0;while(n<100&&data()[n+1].wall<=+e.target.value+.000001)n++;seek(n,false)}
 $('series').onchange=()=>{halt();seek(epoch)}
 on('backTime',()=>{halt();seek(Math.max(0,epoch-1))})
 on('forwardTime',()=>{halt();seek(Math.min(100,epoch+1))})
 on('runSeconds',()=>{
   if(secondary)return halt()
   if(timer)$('advance').click()
   if(epoch===100)seek(0)
   secondary=setInterval(()=>{seek(epoch+1);if(epoch>=100)halt()},130)
   $('runSeconds').textContent='Ⅱ 暂停'
 })
 const steps=['随机输入','生成器画图','混入真迹','判别器更新','生成器更新']
 const explain=['每次更新都重新抽取噪声。回放中额外固定了 32 个输入，方便前后对照。','100 个数经过两层隐藏层，最后变成一张 28 × 28 的图。','从 MNIST 训练集中取同一批真迹。判别器同时看真迹和刚刚生成的图。','让真迹更接近 1、生成图更接近 0。只调整判别器的参数，生成器保持不动。','重新抽取噪声。固定刚刚更新的判别器，让它的误差信号传给生成器，使下一次输出更容易得到高分。']
 function step(n){
  $('processNote').textContent=explain[n]
  steps.forEach((_,i)=>$('stepButton'+i).setAttribute('aria-pressed',i===n))
 }
 $('process').innerHTML=steps.map((s,i)=>btn('stepButton'+i,(i+1)+'　'+s)).join('<b>→</b>')
 steps.forEach((_,i)=>on('stepButton'+i,()=>step(i)))
 step(0)
 return (t,slot)=>{idx=slot;$('seedWatch').textContent='固定输入 '+pad(slot+1);halt();seek(t)}
}

const session=new Map()
const phases=['archive','legacy','aligned']
const phaseNames=['2023 原权重','2026 旧设置','2026 调整组']
const percent=(n,d)=>(100*n/d).toFixed(1).replace(/\.0$/,'')+'%'
function standings(){
 const rows=Array.from(session.values()).sort((a,b)=>b.accepted/b.rounds-a.accepted/a.rounds)
 const stages=rows.filter(r=>r.t!==null)
 $('clearScores').disabled=!rows.length
 $('rankNote').textContent=stages.length<2?'至少挑战两个重训阶段，才能比较哪一组更容易让你信以为真。':stages.length&&stages[0].accepted===0?'到目前为止，你没有把任何重训的生成图当作真迹。':
   '最容易骗过你的阶段　'+stages.filter(r=>r.accepted*stages[0].rounds===stages[0].accepted*r.rounds).map(r=>r.label).join('、')+'。生成图被你选中的比例为 '+percent(stages[0].accepted,stages[0].rounds*8)+'。'
 $('history').innerHTML=rows.length?'<table><thead><tr><th>记录</th><th>局数</th><th>你答对</th><th>机判前八</th><th>机判 0.5</th><th>生成图骗过你</th><th>双方被同一生成图骗过（前八）</th></tr></thead><tbody>'+
 rows.map(r=>'<tr><th>'+r.label+'</th><td>'+r.rounds+'</td><td>'+percent(r.human,r.rounds*16)+'</td><td>'+percent(r.top,r.rounds*16)+'</td><td>'+percent(r.machine,r.rounds*16)+'</td><td>'+percent(r.accepted,r.rounds*8)+'</td><td>'+r.both+' 张次</td></tr>').join('')+'</tbody></table>':''
}
function challenge(){
 root.innerHTML=title('04　/　BLIND TEST','哪八张出自人手？','选出 8 张真实手写样本。先看剪影，再翻开灰度原图。换一个训练阶段，看看你的眼睛和这一轮的判别器会不会一起看走眼。')+
 '<section class="sandbox sheet"><div><div class="in">'+sel('bank','选择题库',phaseNames,2)+sel('checkpoint','选择训练阶段',Array.from({length:101},(_,t)=>'第 '+t+' 轮'),100)+btn('again','换一组')+'</div><p id="result" aria-live="polite"></p><div class="in">'+btn('grade','提交判断','solid')+btn('rev','查看原图')+'</div><p id="desc"></p><div id="rescore" hidden><div class="in"><button id="rankRule">同样选 8 张</button><button id="fixedRule">固定阈值</button></div><div class="row"><label for="cut" id="cutLabel"></label><button class="linkbtn" id="half">回到 0.5</button></div><input id="cut" type="range" min="0" max="1000" value="500"><div class="scroll" id="resultsTable"></div><p class="small">误判率按 8 张生成图中判真的比例计算，漏判率按 8 张真图中判假的比例计算。切换计分不会重复记局。</p></div><div id="wrong" hidden></div></div><div class="bank" id="bankCards"></div></section>'+
 '<section class="sheet" hidden id="orderSheet"><h2>分数有顺序，门槛可以移动。</h2><p id="aucNote"></p><p class="small">从高到低排列。上方为卡号，蓝色为机判真。分数只显示三位小数，判断使用原始记录的精度。</p><div id="ruler"></div></section>'+
 '<section class="sheet"><div class="row"><h2>同一批题，换一种判法。</h2>'+btn('repeat','机器模拟 2,000 局')+'</div><p id="repeatNote">试试 2026 调整组第 1 轮。判断真迹的分数偏高，会不会掩盖机器已经学到的东西？</p></section>'+
 '<section class="sheet"><div class="row"><h2>哪一轮最容易骗过你？</h2>'+btn('clearScores','清空记录')+'</div><p id="rankNote"></p><div class="scroll" id="history"></div><p class="small">只计算你在当前页面的答题，刷新即清空。2023 原权重没有逐轮记录，单列展示。更换阶段时题目也会变化，结果只代表已完成的这些局。</p></section>'+
 '<p class="note">每局从 128 张测试集真迹中抽 8 张。2023 原模型有 128 张生成图，两个重训版本各提供 101 个阶段，每个阶段从 32 个固定输入中抽 8 张。轮次 0 对应随机初始化。答题时先压低旧版生成图的灰底，再把所有图按 128 分成黑白，减少灰底泄题。判别器按各自训练时的数值范围读取原图，机器可以选分数最高的八张，也可以按门槛独立判断。双方看到的图像处理方式仍有差别。</p>'
 let cards,chosen,old,done,raw,phase,t,useRank=true
 function replayRound(){
  const threshold=+$('cut').value/1000, scores=Study.match(cards,threshold)
  const own=Study.score(cards,chosen)
  const active=useRank?scores.ranked:scores.fixed
  $('fixedRule').setAttribute('aria-pressed',!useRank)
  $('rankRule').setAttribute('aria-pressed',useRank)
  $('cutLabel').textContent='分数 ≥ '+threshold.toFixed(3)+' 判真'
  slide($('cut'))
  const line=(name,stat,high)=>`<tr class="${high?'activeRule':''}"><th>${name}</th><td>${stat.picks.size} 张</td><td>${percent(stat.hits,16)}</td><td>${percent(stat.fp,8)}</td><td>${percent(stat.fn,8)}</td></tr>`
  $('resultsTable').innerHTML='<table><thead><tr><th>规则</th><th>判真</th><th>正确率</th><th>误判率</th><th>漏判率</th></tr></thead><tbody>'+line('你',own,false)+line('判别器 · 门槛',scores.fixed,!useRank)+line('判别器 · 前八',scores.ranked,useRank)+'</tbody></table>'
  $('result').textContent='你 '+own.hits+'/16（'+percent(own.hits,16)+'）　机器 '+active.hits+'/16（'+percent(active.hits,16)+'）'
  $('desc').textContent=useRank?'两边都选 8 张，机器按分数由高到低挑选。同分时依照洗牌后的卡号。':'机器按门槛独立判断，认出了 '+active.picks.size+' 张真迹候选。你需要选满 8 张。'
  $('aucNote').textContent=`这局的排序能力 AUC 为 ${scores.auc.toFixed(3)}。把 8 张真图和 8 张生成图两两配对，64 对中有 ${scores.better} 对真图分数更高，${scores.equal} 对同分。同分按半次计算。拖动门槛只改变判断，排序保持不变。`
  $('ruler').innerHTML=scores.order.map(i=>`<div class="${active.picks.has(i)?'hit':''}"><b>${pad(i+1)}</b><span>${cards[i].real?'真':'假'}</span>${cards[i].score.toFixed(3)}</div>`).join('')
  const shared=[],missed=[]
  Array.from($('bankCards').children).forEach((b,i)=>{
    const d=cards[i],tag=b.querySelector('span'),seen=active.picks.has(i)
    if(!d.real&&seen&&chosen.has(i))shared.push(i)
    if(d.real&&!seen&&!chosen.has(i))missed.push(i)
    tag.textContent=(d.real?'真':'假')+' · 机判'+(seen?'真':'假')
    tag.className=d.real===chosen.has(i)?'good':'bad'
    b.disabled=true;b.setAttribute('aria-label','第 '+(i+1)+' 张，'+tag.textContent+'，机器评分 '+d.score.toFixed(5));b.title=d.score.toFixed(5)
  })
  const list=shared.concat(missed)
  $('wrong').hidden=false
  $('wrong').innerHTML=`<h3>一起看错了哪几张？</h3><p class="small">你们同时把 ${shared.length} 张生成图当成了真迹，同时把 ${missed.length} 张真迹判成了生成图。卡片上的勾是你的选择，红字表示你看错了。</p><div class="in">${list.map(i=>'<figure>'+cell('wrong'+i,'共同误判 '+(i+1))+'<figcaption>#'+(i+1)+' '+(cards[i].real?'真图':'生成图')+' · '+cards[i].score.toFixed(4)+'</figcaption></figure>').join('')}</div>`
  list.forEach(i=>paint('wrong'+i,cards[i].data,[],true))
}

 function face(){
  cards.forEach((c,i)=>{const ink=Metrics.ink(c.data,old&&!c.real);paint('q'+i,raw?c.data:Metrics.mask(ink),[],raw)})
  $('rev').textContent=raw?'看剪影':'查看原图'
 }
 function score(){$('result').textContent='已选 '+chosen.size+' / 8';$('grade').disabled=chosen.size!==8}
 function deal(){
  phase=+$('bank').value;t=phase?+$('checkpoint').value:null
  $('checkpoint').hidden=!phase
  $('rescore').hidden=$('orderSheet').hidden=true
  $('repeatNote').textContent='用当前阶段的判别器在相同题库重复抽题，比较 0.5 阈值与选前八张。试试调整组第 1 轮。'
  old=phase!==2;chosen=new Set();done=raw=false;cards=Forge.round(Study.bank(window,phases[phase],t,Forge.decode))
  $('bankCards').innerHTML=loop(16,i=>'<button aria-label="第 '+(i+1)+' 张" aria-pressed="false">'+cell('q'+i,'样本 '+(i+1))+'<span></span></button>')
  $('wrong').hidden=$('rev').hidden=true;$('grade').hidden=false;$('desc').textContent='选中你认为是真迹的数字，再点一次可以取消选择。'+(!phase?'原权重只保留最终状态。':t===0?'网络还没见过训练图，有些剪影近乎空白。':'')
  Array.from($('bankCards').children).forEach((b,i)=>b.onclick=()=>{
   if(done)return
   if(chosen.has(i))chosen.delete(i)
   else if(chosen.size<8)chosen.add(i)
   else{$('desc').textContent='已选满 8 张，先取消一张再换。';return}
   b.setAttribute('aria-pressed',chosen.has(i));score();$('desc').textContent=chosen.size===8?'可以提交了。':'还需要选 '+(8-chosen.size)+' 张。'
  })
  score();face()
 }
 on('grade',()=>{
  if(done||chosen.size!==8)return
  const marks=Forge.breakdown(cards,chosen);done=true
  $('grade').hidden=true;$('rev').hidden=false
  $('rescore').hidden=$('orderSheet').hidden=false
  useRank=true;$('cut').value=500
  replayRound()
  const top=Study.match(cards).ranked
  const key=phase+'-'+t
  const sums=session.get(key)||{label:phaseNames[phase]+(phase?' 第 '+t+' 轮':''),rounds:0,human:0,top:0,machine:0,both:0,accepted:0,t}
  sums.rounds++;sums.human+=marks.human;sums.machine+=marks.machine;sums.top+=top.hits;sums.both+=cards.filter((c,i)=>!c.real&&chosen.has(i)&&top.picks.has(i)).length;sums.accepted+=marks.acceptedFake
  session.set(key,sums);standings()
 })
 on('rankRule',()=>{useRank=true;replayRound()})
 on('fixedRule',()=>{useRank=false;replayRound()})
 $('cut').oninput=()=>{useRank=false;replayRound()}
 on('half',()=>{$('cut').value=500;$('cut').oninput()})
 on('repeat',()=>{
   const {n,fixed,ranked,auc}=Study.replicate(Study.bank(window,phases[phase],t,Forge.decode))
   $('repeatNote').textContent=phaseNames[phase]+(phase?' · 第 '+t+' 轮':'')+'　｜　同一批 2,000 局，固定 0.5 答对 '+percent(fixed,n*16)+'（'+fixed+' / 32,000），取前八答对 '+percent(ranked,n*16)+'（'+ranked+' / 32,000）。平均 AUC '+auc.toFixed(3)+'。只模拟机器，种子 2023，可重复抽到同一图。'
 })
 on('rev',()=>{raw=!raw;face()})
 on('clearScores',()=>{session.clear();standings();deal()})
 on('again',deal);$('bank').onchange=$('checkpoint').onchange=deal;deal();standings()
}

function drawComparison(rows){
 const modes=['100 维噪声','卷积上采样','16 维解码','噪声 + 标签','48 步去噪']
 const pc=Forge.conditional(CONDITION)
 const gallery=rows.map(([key])=>Forge.decode(key==='aligned'?TRAINING.aligned[30].samples:COMPARE[key][30]))
 $('scrub').insertAdjacentHTML('beforebegin','<section class="sheet target"><div class="row"><h2>请写一个数字 <span id="request">7</span>。</h2><div class="in">'+sel('label','想生成的数字',Array.from({length:10},(_,i)=>i),7)+btn('seed','换一组输入生成','solid')+'</div></div>'+
 '<div id="targetRow" class="samples">'+rows.map(([k,name],i)=>'<figure class="'+(i===3?'special':'')+'">'+cell('trial'+i,name)+'<figcaption>'+name+'<br><small id="condition'+i+'"></small></figcaption></figure>').join('')+'</div>'+
 '<p id="explanation"></p><p class="small">上方取第 30 轮。只有条件 GAN 接收 0–9 的标签，浏览器用量化模型实时生成。其他模型不接收指令，保留该列原始输出。切换数字会保留输入噪声。换组会让五个模型一起换列。下方整张表保留训练时记录的标签。</p></section><h2 class="chapter">五种模型的训练记录</h2>')
 let slot=7
 function command(){
  const digit=+$('label').value
  $('request').textContent=digit
  rows.forEach(([key],i)=>{
    paint('trial'+i,key==='conditional'?pc(digit,slot):gallery[i].subarray(784*slot,784*(slot+1)))
    $('condition'+i).textContent=key==='conditional'?'指定 '+digit:'无条件'
  })
  $('explanation').textContent='第 '+pad(slot+1)+' 列，条件 GAN 收到的是「'+digit+'」。看起来像吗？改一个数字，看看同一组噪声能不能听懂指令。'
  updateDetail()
 }
 root.insertAdjacentHTML('beforeend','<section class="sheet mechanism"><div class="row"><h2>一张图是怎样画出来的？</h2>'+sel('techSlot','生成过程的输入',Array.from({length:8},(_,i)=>'输入 '+pad(i+1)),slot)+'</div>'+
 '<h3>扩散模型　/　一次生成的 48 步</h3><div id="drift" class="samples">'+['起始噪声','当前','最后一步'].map((s,i)=>'<figure>'+cell('drift'+i,s)+'<figcaption>'+s+'</figcaption></figure>').join('')+'</div>'+
 '<div class="row"><div class="in">'+btn('driftPlay','▶ 看去噪')+'<output class="mono" id="driftTime"></output></div><p class="small">这里只看第 30 轮模型，步数和训练轮数是两回事。</p></div><input id="denoise" type="range" value="24" min="0" max="48" aria-label="去噪步数">'+
 '<div class="inlinegrid"><div><h3>DCGAN　/　从 7 × 7 到 28 × 28</h3><div class="samples">'+['7 × 7','14 × 14','28 × 28'].map((s,i)=>'<figure>'+cell('feature'+i,s)+'<figcaption>'+s+'</figcaption></figure>').join('')+'</div><p class="small">前两张是生成器中间层的响应。对通道取平均，每张按峰值缩放。经过两次转置卷积得到最后的图像。</p></div>'+
 '<div><h3>VAE　/　两组输入之间</h3><div class="samples">'+['起点','中间','终点'].map((s,i)=>'<figure>'+cell('latent'+i,s)+'<figcaption>'+s+'</figcaption></figure>').join('')+'</div><input type="range" id="between" min="0" max="8" value="4" aria-label="VAE 插值"><p class="small" id="pathName"></p></div></div></section>'+
 '<section class="sheet"><h2>同样跑到第 30 轮</h2><p>用同一批 4,096 张训练图，单个进程只用一个 CPU 线程。以下耗时来自这次实验，多组训练同时进行，机器负载会影响结果。</p>'+
 '<div class="scroll"><table><thead><tr><th>模型</th><th>生成方式</th><th>参数量</th><th>训练秒数</th><th>CPU 秒</th><th>8 张耗时 ms</th><th>近邻误差</th><th>图间差异</th></tr></thead><tbody>'+
 rows.map(([k,name],i)=>{const m=EVIDENCE.cost[k];return '<tr><th>'+name+'</th><td>'+modes[i]+'</td><td>'+m.params.toLocaleString('en-US')+'</td><td>'+m.wall.toFixed(2)+'</td><td>'+m.cpu.toFixed(2)+'</td><td>'+m.ms.toFixed(3)+'</td><td>'+m.rms.toFixed(2)+'</td><td>'+m.variety.toFixed(2)+'</td></tr>'}).join('')+'</tbody></table></div>'+
 '<p class="small">近邻误差反映与真实手写样本的相似度。每张生成图取 10,000 张真实测试图中最小的像素均方根误差，再对八张求平均。图间差异衡量多样性，取八张图两两之间的平均绝对像素差。二者范围均为 0–255。模糊、噪声也会影响数值。看清晰度、连笔与可辨认性时，请同时查看上方原图。</p>'+
 '<p class="small">参数量含训练所用的全部网络。训练秒数不含保存和评估，CPU 秒为进程实际用时。生成耗时为 PyTorch 在 CPU 上输出八张的七次中位数。不同模型的输入和训练目标不同，不能凭这八张图排出优劣。</p></section>')
 const sample=(arr,j)=>arr.subarray(j*784,(j+1)*784)
 const trajectories=EVIDENCE.denoise.map(Forge.decode)
 const maps=EVIDENCE.maps.map(Forge.decode), paths=EVIDENCE.paths.map(Forge.decode)
 function walk(){
  const n=+$('denoise').value
  $('driftTime').textContent=n+' / 48';slide($('denoise'));paint('drift1',sample(trajectories[n],slot))
 }
 function mix(){
  const n=+$('between').value
  paint('latent1',sample(paths[slot],n));slide($('between'))
  $('pathName').textContent='从输入 '+pad(slot+1)+' 到 '+pad((slot+1)%8+1)+' 的 16 维插值，当前 '+(n*12.5)+'%。每一帧都经过解码器。'
 }
 function updateDetail(){
  $('techSlot').value=slot
  paint('drift0',sample(trajectories[0],slot));paint('drift2',sample(trajectories[48],slot))
  paint('feature0',sample(maps[0],slot));paint('feature1',sample(maps[1],slot));paint('feature2',sample(gallery[1],slot))
  paint('latent0',sample(paths[slot],0));paint('latent2',sample(paths[slot],8));walk();mix()
 }
 const stop=()=>{clearInterval(secondary);secondary=null;$('driftPlay').textContent='▶ 看去噪'}
 $('between').oninput=mix
 $('denoise').oninput=()=>{stop();walk()}
 on('driftPlay',()=>{
  if(secondary)return stop()
  if(timer)$('advance').click()
  $('denoise').value=0;walk();$('driftPlay').textContent='Ⅱ 暂停'
  secondary=setInterval(()=>{$('denoise').value=+$('denoise').value+1;walk();if(+$('denoise').value===48)stop()},125)
 })
 $('label').onchange=command
 $('techSlot').onchange=()=>{slot=+$('techSlot').value;command()}
 on('seed',()=>{slot=(slot+1)%8;command()})
 command()
}

function compare(){
 const rows=[['aligned','全连接 GAN','不同输入会写出相似的笔画吗？'],['dcgan','DCGAN','卷积网络怎样连接相邻笔画？'],['vae','VAE','留意模糊的轮廓与断笔。'],['conditional','条件 GAN','八列依次指定写出 0 到 7。'],['diffusion','扩散模型','每张图都经过 48 步去噪。']]
 const ticks=[0,1,5,10,30]
 root.innerHTML=title('05　/　FIVE MODELS','不同的起点，相似的终点。','先看全连接 GAN 第 03、04 列。两组不同的输入，到了第 30 轮几乎写出同一笔。点选一张图片，可以追踪它在五次存档中的变化。')+
 '<div id="scrub"></div><div id="compareRows" class="grow">'+rows.map(([k,n,tip],i)=>'<section class="model"><div><h3>'+n+'</h3><p class="small">'+tip+'</p></div><div class="stack" id="series'+i+'"></div></section>').join('')+'</div>'+
 '<div id="evidence"><h3 id="cellName"></h3><div class="stack" id="trace"></div><p class="note">每一行各自固定 8 组输入，不同行同一列的输入含义不同。五种模型都使用 MNIST 的前 4,096 张训练图，监督信号和每轮计算量不同。</p></div>'+
 '<div class="sheet inlinegrid"><div><h3>03 和 04 有多像？</h3><p id="gap"></p><p class="small">只比较这两张图的灰度差异。两个输出接近，不能单独证明整个模型只会生成同一种图。</p></div><div id="chart"></div></div>'
 drawComparison(rows)
 let row=0,column=2
 const cache=new Map()
 const bytes=(k,t)=>{const id=k+t;if(!cache.has(id))cache.set(id,Forge.decode(k==='aligned'?TRAINING.aligned[t].samples:COMPARE[k][t]));return cache.get(id)}
 const sample=(r,j,t)=>bytes(rows[r][0],t).slice(j*784,(j+1)*784)
 const gap=t=>Metrics.mad(sample(0,2,t),sample(0,3,t))
 const show=scrub(ticks,4,t=>{
  rows.forEach(([k],i)=>spread('series'+i,bytes(k,t),0,i===row?column:-1,j=>{row=i;column=j;show()}))
  $('cellName').textContent=rows[row][1]+'　/　输入 '+pad(column+1)
  $('trace').innerHTML=ticks.map((x,i)=>'<button aria-pressed="'+(t===x)+'" id="snapshot'+i+'">'+cell('step'+i,'第 '+x+' 轮')+'第 '+x+' 轮</button>').join('')
  ticks.forEach((x,i)=>{paint('step'+i,sample(row,column,x));on('snapshot'+i,()=>$('jump'+i).click())})
  $('gap').textContent='第 '+t+' 轮逐像素平均差值为 '+gap(t).toFixed(2)+'，初始为 '+gap(0).toFixed(2)+'。范围 0 到 255，数值越小，两张图越像。'
  const xs=x=>32+428*x/30,ys=x=>120-gap(x)*8.6
  $('chart').innerHTML='<svg class="graph" viewBox="0 0 494 154" role="img" aria-label="不同轮次的平均绝对灰度差"><path d="M32 15V120H461" fill="none" stroke="#b7bfc3"/><polyline points="'+ticks.map(x=>xs(x)+','+ys(x)).join(' ')+'" fill="none" stroke="#153e96" stroke-width="2"/>'+ticks.map((x,i)=>'<circle cx="'+xs(x)+'" cy="'+ys(x)+'" r="'+(x===t?6:3)+'" fill="'+(x===t?'#b44222':'#153e96')+'"/><text x="'+xs(x)+'" y="140" text-anchor="middle">'+x+'</text>'+(i!==1?'<text x="'+xs(x)+'" y="'+(ys(x)-12)+'" text-anchor="middle">'+gap(x).toFixed(2)+'</text>':'')).join('')+'</svg>'
 })
}

// Keep the original studio URL usable. Load the larger research assets only on demand.
const dependencies={studio:[], atlas:['cloud'], notes:['source','critic'], train:['practice','minigan'], controls:['runs'], critic:['critic'], time:['journey','legacya','legacyb','aligneda','alignedb'], challenge:['verdicts','legacya','legacyb','aligneda','alignedb'], compare:['timeline','comparison','conditional','evidence']}
const assets=new Map()
function loadAsset(name){
 if(document.getElementById("bundled-"+name))return Promise.resolve()
 if(assets.has(name))return assets.get(name)
 const action=new Promise((resolve,reject)=>{
  const el=document.createElement('script')
  el.src=name+'.js?v=20270101-1'
  el.onload=resolve
  el.onerror=()=>{assets.delete(name);reject(new Error('Could not load '+name))}
  document.head.append(el)
 })
 assets.set(name,action)
 return action
}
let pageId=0
async function route(){
 end()
 if(cleanup){cleanup();cleanup=null}
 const current=++pageId
 const link=location.hash.slice(1)
 const chapter=()=>{cleanup=Chapters(stage,{root,$,btn,on,sel,pad,loop,paint,net,title,cell,slide,percent})}
 const menu={studio,critic,time:replay,challenge,compare,atlas:chapter,notes:chapter,train:chapter,controls:chapter}
 stage=Object.hasOwn(menu,link)?link:(link==='replay'?'time':'studio')
 document.querySelectorAll('nav a').forEach(a=>{if(a.hash==='#'+stage)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')})
 if(used)window.scrollTo(0,0)
 used=true
 try {
  if(dependencies[stage].length){
   root.innerHTML='<section class="section" aria-live="polite"><p>正在读取这一页的实验记录…</p></section>'
   await Promise.all(dependencies[stage].map(loadAsset))
  }
  if(current!==pageId)return
  menu[stage]()
 } catch(e){
  if(current!==pageId)return
  root.innerHTML='<section class="section"><h2>这一页没有载入成功。</h2><p>请检查网络，或确认本地文件夹内的实验数据完整。</p>'+btn('retry','重新打开')+'</section>'
  on('retry',route)
  console.error(e)
 }
}
window.addEventListener('hashchange',route)
route()
})()

