(()=>{
'use strict'
const $=id=>document.getElementById(id), root=$('desk')
const loop=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('')
const A=Forge.generator(ORIGINAL),B=Forge.generator(ALIGNED)
let timer,stage=null
function constellation(){
 const light=Forge.decode(ORIGINAL.reference).slice(8*784,9*784)
 const star=loop(160,i=>'<circle cx="'+(i*53%414)+'" cy="'+(i*37%199)+'" fill="#c7fde2" r="'+(.2+(i*31%21)/24)+'" opacity="'+((i%5+1)/7)+'"/>')
 const ring=loop(5,i=>'<ellipse rx="'+(115+17*i)+'" ry="'+(24+6*i)+'" transform="rotate('+(-25+i*6)+')" fill="none" stroke="'+(i===1?'#edbb80':'#7bb9ac')+'" opacity="'+(i===1?.9:.36)+'" stroke-width=".8"/>')
 const glyph=loop(784,i=>{let v=(light[i]-117)/138;if(v<.22)return '';return '<circle r="'+(v*2.95).toFixed(2)+'" cx="'+((i%28-13.5)*6)+'" cy="'+((Math.floor(i/28)-13.5)*6)+'" fill="#f5d6a2" opacity="'+v+'"/>'})
 $('orbit').innerHTML=star+'<g transform="translate(209 104)">'+ring+'<circle r="84" stroke="#417674" stroke-dasharray="1.5 4" fill="none"/>'+glyph+'<circle r="5" cx="115" cy="-39" fill="#ffae70"/></g>'
}
function draw(el,arr,clean=false){
 el.width=el.height=28
 const ctx=el.getContext('2d'),im=ctx.createImageData(28,28)
 for(let i=0;i<784;i++){
  let v=clean?Math.max(0,2*arr[i]-255):arr[i]
  im.data.set([v,v,v,255],4*i)
 }
 ctx.putImageData(im,0,0)
}
function strip(el,bytes,start=0){
 el.innerHTML=loop(8,i=>'<canvas role="img" aria-label="样本 '+(start+i+1)+'"></canvas>')
 Array.from(el.children).forEach((cn,i)=>draw(cn,bytes.subarray((i+start)*784,(i+start+1)*784)))
}
function select(label,id,values,index){
 return '<select aria-label="'+label+'" id="'+id+'">'+values.map((v,i)=>'<option value="'+i+'" '+(index===i?'selected':'')+'>'+v+'</option>').join('')+'</select>'
}
const modelChoice=()=>select('选择模型','model',['2023 原权重','2026 调整组'],0)
function studio(){
 const digits=Array.from({length:10},(_,i)=>i)
 root.innerHTML='<div class="flex"><h2>3 走到 8，中间是什么？</h2>'+modelChoice()+'</div><p>拖动滑块，改变生成器收到的 100 个数。停在半路，看看新的一笔是从哪里长出来的。</p><div class="bench"><div class="path"><div class="end"><canvas id="left"></canvas>'+select('左端点','from',digits,3)+'</div><canvas id="large" role="img" aria-label="本地推理的手写数字"></canvas><div class="end"><canvas id="right"></canvas>'+select('右端点','to',digits,8)+'</div></div><div class="track"><button id="auto">自动穿行</button><input aria-label="插值比例" type="range" min="0" max="100" id="t" value="0"><output class="num" id="alpha"></output></div></div><div class="flex"><label><input type="checkbox" id="clean" checked> 压低灰底</label><button id="dice">换两个端点 ↗</button></div><p id="caveat" class="sub"></p>'
 const refresh=()=>{
  const old=$('model').value==='0',model=old?A:B,clean=$('clean').checked&&old,i=+$('from').value,j=+$('to').value
  $('clean').disabled=!old
  draw($('left'),model.blend(i,j,0),clean);draw($('right'),model.blend(i,j,1),clean)
  draw($('large'),model.blend(i,j,+$('t').value/100),clean)
  $('alpha').textContent=$('t').value+'%'
  $('caveat').textContent=(old?'旧程序用 (x + 1) / 2 显示结果，容易留下灰底。勾选后将负值截到 0，只改变显示。':'调整组可能只学到几种重复笔画，编号是识别器想找的目标，并不保证写得像。')+' 两端由识别器辅助挑选，中间每一步都由浏览器里的量化模型重新计算。'
 }
 for(const id of ['from','to','model','clean','t'])$(id).oninput=refresh
 $('dice').onclick=()=>{let i=Math.floor(Math.random()*10);$('from').value=i;$('to').value=(i+1+Math.floor(Math.random()*9))%10;$('t').value=0;refresh()}
 let dir=1
 $('auto').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('auto').textContent='自动穿行';return}
 $('auto').textContent='暂停';timer=setInterval(()=>{let t=+$('t').value;if(!t||t===100)dir=t?-1:1;$('t').value=t+dir;refresh()},64)}
 refresh()
}
const epochs=[0,1,2,5,10,20,30,50,75,100]
function control(ticks,init){
 return '<div class="track"><button id="auto">播放</button><input aria-label="训练轮次" id="t" type="range" min="0" max="'+(ticks.length-1)+'" value="'+init+'"><output class="num" id="epoch"></output></div>'
}
function slider(ticks,paint){
 const show=()=>{let t=ticks[+$('t').value];$('epoch').textContent='第 '+t+' 轮';paint(t)}
 $('t').oninput=show
 $('auto').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('auto').textContent='播放';return}
 $('auto').textContent='暂停'
 if(+$('t').value===ticks.length-1){$('t').value=0;show()}
 timer=setInterval(()=>{let v=+$('t').value+1;$('t').value=v;show();if(v>=ticks.length-1)$('auto').click()},1050)}
 show()
}
function replay(){
 root.innerHTML='<div class="flex"><h2>同一团噪声，100 轮之后</h2>'+select('样本组','group',['01 – 08','09 – 16','17 – 24','25 – 32'],0)+'</div><p>两行从同一组初始权重开始。盯住一列，看看什么时候开始出现笔画，什么时候又退回去。</p>'+control(epochs,5)+'<div class="bench">'+['旧设置 · 2026 复现','调整组 · 2026 重训'].map((label,i)=>'<div class="flex"><strong>'+label+'</strong><span class="num" id="loss'+i+'"></span></div><div id="row'+i+'" class="strip"></div>').join('<hr>')+'</div><p class="sub">D 与 G 分别是判别器与生成器每轮的平均损失。数值本身不能判断画得好不好。每列输入固定，时间轴只显示实际保存的轮次。</p>'
 $('group').onchange=()=>$('t').oninput()
 slider(epochs,t=>['legacy','aligned'].forEach((n,i)=>{const rec=TRAINING[n][t];strip($('row'+i),Forge.decode(rec.samples),+$('group').value*8);$('loss'+i).textContent=t?'D '+rec.loss[0].toFixed(3)+'  G '+rec.loss[1].toFixed(3):'初始化'}))
}
function game(){
 root.innerHTML='<div class="play"><div><div class="k">BLIND TEST　/　16</div><h2>你比判别器看得准吗？</h2><p>下面有八张来自真实手写测试集。选出它们，再和同一轮里的判别器比一比。每张判断正确得一分。</p><div class="row">'+modelChoice()+'<button id="again">换一组</button></div><div class="row"><button id="grade" class="primary" disabled>提交判断</button><output id="score" aria-live="polite"></output></div><p class="sub" id="detail"></p></div><div id="board"></div></div>'
 let cards,selected
 function deal(){
   const old=$('model').value==='0'
   cards=Forge.round((old?ORIGINAL:ALIGNED).bank)
   selected=new Set()
   $('score').textContent='0 / 8'
   $('grade').disabled=true
   $('detail').textContent='判别器用 0.5 作为分界线。'+(old?'旧模型输入的灰度映射也用于真图，避免用背景颜色直接泄露答案。':'')
   $('board').innerHTML=loop(16,i=>'<button aria-label="样本 '+(i+1)+'" aria-pressed="false"><canvas></canvas><span></span></button>')
   Array.from($('board').children).forEach((el,i)=>{
     const card=cards[i];draw(el.querySelector('canvas'),old&&card.real?card.data.map(v=>Math.round((255+v)/2)):card.data)
     el.onclick=()=>{
       if(selected.has(i))selected.delete(i)
       else if(selected.size<8)selected.add(i)
       else{$('score').textContent='先取消一张';return}
       $('score').textContent=selected.size+' / 8'
       $('grade').disabled=selected.size!==8
       el.setAttribute('aria-pressed',selected.has(i))
     }
   })
 }
 $('model').onchange=deal;$('again').onclick=deal
 $('grade').onclick=()=>{
   const {human,machine}=Forge.judge(cards,selected)
   $('score').textContent='你 '+human+'/16　模型 '+machine+'/16'
   $('detail').textContent='✓ 表示你选的真图。下方标出实际来源与判别器的猜测，橙色表示你判断有误。'
   $('grade').disabled=true
   Array.from($('board').children).forEach((el,i)=>{
     const card=cards[i],label=(card.real?'真':'假')+' · 机判'+(card.score>=.5?'真':'假')
     el.disabled=true;el.setAttribute('aria-label','样本 '+(i+1)+' '+label)
     el.querySelector('span').textContent=label
     el.querySelector('span').className=selected.has(i)===card.real?'good':'bad'
   })
 }
 deal()
}
function compare(){
 const ticks=[0,1,5,10,30]
 const rows=[['aligned','全连接 GAN','只看像素，生成器和判别器轮流练习。'],['dcgan','DCGAN','卷积网络能否让相邻的笔画连接起来？'],['vae','VAE','从概率分布采样，留意笔画交叠的地方。'],['conditional','条件 GAN','依次要求写出 0 至 7，你能认出几个？'],['diffusion','扩散模型','从固定噪声出发，经过 48 步去噪。']]
 root.innerHTML='<h2>同一本练习簿，五种学法</h2><p>相同的 4,096 张手写数字。每种模型都保留八个固定输入。同列只在同一行内可追踪，不同模型的输入含义不同。</p>'+control(ticks,4)+rows.map(([key,name,why])=>'<div class="bench"><div class="flex"><b>'+name+'</b><span class="sub">'+why+'</span></div><div class="strip" id="'+key+'"></div></div>').join('')+'<p class="sub">每轮计算量和监督信号不同，少量样本只能观察现象，无法给模型排名。第 0 轮为随机初始化。</p>'
 slider(ticks,t=>rows.forEach(([key])=>strip($(key),Forge.decode(key==='aligned'?TRAINING.aligned[t].samples:COMPARE[key][t]))))
}
function boot(){clearInterval(timer);timer=null;const routes={studio,time:replay,challenge:game,compare}
 stage=location.hash.slice(1);if(!Object.hasOwn(routes,stage))stage='studio'
 for(const a of document.querySelectorAll('nav a')){if(a.hash==='#'+stage)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')}
 routes[stage]()
}
constellation();boot();window.addEventListener('hashchange',boot)
})()
