'use strict'

// Additional experiments share styles and navigation with the original studio.
function Chapters(page,{root,$,btn,on,sel,pad,loop,paint,net,title,cell,slide,percent}){
 const series=(id,label,number=4)=>'<div class="smallGallery g'+number+'">'+loop(number,i=>'<figure>'+cell(id+i,label+' '+(i+1))+'<figcaption>'+pad(i+1)+'</figcaption></figure>')+'</div>'
 const strip=(prefix,bytes,n=4)=>{for(let i=0;i<n;i++)paint(prefix+i,bytes.subarray(i*784,(i+1)*784))}
 const fixed=(x,n=2)=>x==null?'—':x.toFixed(n)
 const link=(hash,name)=>'<a class="jump" href="#'+hash+'">'+name+' ↗</a>'
 function plot(id,values,extra=[],active=null,colors=['#163e9b','#ba402b']){
   const rows=[values,extra],top=Math.max(.01,...values,...extra),last=values.length-1||1
   const lines=rows.map((v,i)=>'<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.5" points="'+v.map((a,k)=>a==null?'':(14+494*k/last)+','+(116-104*a/top)).join(' ')+'"/>').join('')
   $(id).innerHTML='<svg viewBox="0 0 528 143" aria-hidden="true"><g fill="none" stroke="#c4cdd2"><path d="M14 12H508 M14 64H508 M14 116H508" stroke-dasharray="3,5"/></g>'+lines+(active==null?'':'<path d="M'+(14+494*active/last)+' 4v115" stroke="#222826"/>')+'<g fill="#56606c" font-family="monospace" font-size="12"><text x="14" y="139">0</text><text x="508" y="139" text-anchor="end">'+(values.length-1)+' 轮</text><text x="520" y="12" text-anchor="end">'+fixed(top)+'</text></g></svg>'
 }
function train(){
 const catalog={
  lr:['学习率',[.0002,.001,.005,.02,.08],1],
  batch:['每批样本数',[8,16,32,64],2],
  width:['潜在向量维度',[2,8,16,32,64],2],
  updates:['每次更新 G 前，D 学几次',[1,2,4],0],
  scaled:['真实图像归一化',['原范围 0 到 1','对齐 −1 到 1'],1],
  count:['训练池大小',[1,8,64,256,512,1024],5]
 }
 const keys=Object.keys(catalog)
 const presets=[['基准',{}],['把步子迈大',{lr:4}],['只留一张真迹',{count:0}],['多练判别器',{updates:2}],['复原范围错位',{scaled:0}]]
 const data=Forge.decode(PRACTICE)
 root.innerHTML=title('07　/　TRAIN A GAN','把它教坏，需要几步？','试着先跑基准，把结果钉住。下一次只给它看一张真迹，或者把学习率提到 0.08。观察八个相同的输入还会不会写出不同的笔画。')+
 `<div class="sheet runGrid"><div><div class="eyebrow">01　/　参数</div>
 <div class="in presets">${presets.map(([name],i)=>btn('preset'+i,name)).join('')}</div>
 <div class="miniSettings">${keys.map(k=>`<label>${catalog[k][0]}${sel('opt'+k,catalog[k][0],catalog[k][1],catalog[k][2])}</label>`).join('')}</div>
 <p>真实训练样本 · 前四张</p>${series('realMini','训练图')}
 <div class="in runbuttons">${btn('start','开始训练','solid')}${btn('pause','暂停')}${btn('one','只走一轮')}${btn('pin','钉住结果')}</div>
 <p id="trainState" role="status"></p></div>
 <div><div class="row"><div class="eyebrow">02　/　固定输入</div><span id="liveEpoch" class="mono"></span></div>
 ${series('live','当前输出',8)}
 <div id="liveNumbers" class="facts"></div>
 <div class="row"><b>损失</b><span><span class="blue">● 判别器</span>　<span class="rust">● 生成器</span></span></div>
 <div class="traceGraph" id="lossGraph"></div>
 <label for="localEpoch">翻看已经跑完的每一轮</label><input type="range" aria-label="本机训练轮数" id="localEpoch" min="0" value="0" max="1">
 <p id="taste" class="small"></p></div></div>
 <section class="sheet" id="reference" hidden><div class="row"><h2>把两次训练放在一起</h2>${btn('unpin','移除对照')}</div><p id="savedCfg"></p>${series('saved','已钉住的输出',8)}<p id="savedNumbers"></p><p id="delta"></p></section>
 <section class="sheet"><h2>这一页在你的设备上训练。</h2><p>简化网络使用 MNIST 训练集前 1,024 张缩小到 14 × 14 的图。生成器由选定维度经过 32 个隐藏单元生成 196 个灰度，判别器经过 16 个单元判断真伪。二者采用二元交叉熵与 Adam，β₁ 为 0.5。每轮有放回抽取 256 张，按批量分组。增加判别器次数时，在同一真图批次上更换噪声。</p>
 <p>随机流固定，相同设置可重复。同一轮的图间差异为 8 张输出两两比较的平均绝对灰度差。低差异既可能来自坍塌，也可能来自尚未学到结构。图像直接映射到 0–255，未做去灰底校正。每次最多训练 100 轮，改动参数会重新初始化。离开这一页，训练和钉住的样本均会清除。</p>${link('controls','对照完整网络的训练记录')}</section>`
 const settings=()=>Object.fromEntries(keys.map(k=>[k,k==='scaled'?+$('opt'+k).value===1:catalog[k][1][+$('opt'+k).value]]))
 const desc=cfg=>keys.map(k=>catalog[k][0]+' '+(k==='scaled'?catalog[k][1][+cfg[k]]:cfg[k])).join('　·　')
 let pool=null,history=[],pinned=null,running=false,busy=false,at=0,oneStep=false,ticket=0
 const expand=(x,i)=>Uint8Array.from({length:784},(_,j)=>x[i*196+(j/56|0)*14+(j%28>>1)])
 function render(){
  const r=history[at]
  if(!r)return
  for(let i=0;i<8;i++)paint('live'+i,expand(r.pixels,i))
  $('liveEpoch').textContent='第 '+at+' / 100 轮'
  $('localEpoch').max=Math.max(1,history.length-1)
  $('localEpoch').value=at;slide($('localEpoch'))
  $('liveNumbers').innerHTML=['D 损失','G 损失','图间差异'].map((x,i)=>`<div>${x}<strong>${i===2?fixed(r.mad):fixed(r.loss?.[i],3)}</strong></div>`).join('')
  plot('lossGraph',history.map(x=>x.loss?.[0]??null),history.map(x=>x.loss?.[1]??null),at)
  $('taste').textContent=`D 已更新 ${r.dSteps} 次，G 已更新 ${r.gSteps} 次。${at===0?'初始随机权重，尚未看到真迹。':r.mad<2?'八张输出很接近，向前翻几轮，看看何时开始变得相似。':'损失变低时，线条也变得更清楚了吗？'}`
  if(pinned){
   const diffs=keys.filter(k=>pinned.cfg[k]!==settings()[k])
   $('delta').textContent=`当前与钉住的记录${diffs.length?'改变了 '+diffs.map(k=>catalog[k][0]).join('、'):'参数相同'}。当前第 ${at} 轮，图间差异 ${fixed(r.mad)}。${at!==pinned.frame.epoch?'把两次训练调到同一轮，更方便比较。':''}`
  }
 }
 function status(message){
  $('start').disabled=busy||running||!history.length
  $('start').textContent=history.length>100?'重新训练':history.length>1?'继续训练':'开始训练'
  $('pause').disabled=!running
  $('one').disabled=running||busy||!history.length||history.length>100
  $('pin').disabled=!history.length
  $('localEpoch').disabled=running||busy||history.length<=1
  $('trainState').textContent=message
 }
 function next(){if(!busy&&running){busy=true;pool.postMessage({step:true})}}
 function reset(autoplay=false,skipWorker=false){
  const generation=++ticket
  pool?.terminate()
  history=[];running=false;busy=true;oneStep=false;at=0
  const cfg=settings()
  for(let i=0;i<4;i++)paint('realMini'+i,expand(data,i%cfg.count))
  for(let i=0;i<8;i++)paint('live'+i,new Uint8Array(784))
  $('liveNumbers').innerHTML='';$('lossGraph').innerHTML='';$('taste').textContent='';$('liveEpoch').textContent='';$('localEpoch').value=0;slide($('localEpoch'))
  status('正在初始化网络…')
  function received(e){
   if(generation!==ticket)return
   if(e.data.error){running=busy=false;status('训练出错，请更换参数。');return}
   busy=false;history.push(e.data);at=history.length-1
   if(at===0)running=autoplay
   if(oneStep||at===100)running=false
   oneStep=false;render()
   status(running?'训练中，可随时按暂停。':at===100?'100 轮已完成。':at?'已暂停，既有结果保留。':'已初始化，点击开始训练。')
   next()
  }
  // In restricted browsers use one short task per epoch if Blob Workers are unavailable.
  function fallback(){
    if(generation!==ticket)return
    if(history.length){running=busy=false;status('工作线程停止。更改任一参数可重新开始。');return}
    pool?.terminate()
    const model=miniGAN(cfg,data)
    let id
    pool={postMessage(){id=setTimeout(()=>{if(ticket===generation)received({data:model.step()})},12)},terminate(){clearTimeout(id)}}
    received({data:model.snapshot()})
  }
  if(skipWorker)return fallback()
  const src=miniGAN.toString()+`
let model
self.onmessage=e=>{
 try{
  if(!e.data.step)model=miniGAN(e.data.cfg,e.data.data)
  self.postMessage(e.data.step?model.step():model.snapshot())
 }catch{self.postMessage({error:true})}
}`
  let url
  try{
   url=URL.createObjectURL(new Blob([src],{type:'text/javascript'}))
   pool=new Worker(url);pool.onmessage=received
   pool.onerror=e=>{e.preventDefault();fallback()}
   pool.postMessage({cfg,data})
  }catch{fallback()}finally{if(url)URL.revokeObjectURL(url)}
 }
 on('pause',()=>{running=false;status('等这一轮完成后暂停。')})
 on('start',()=>{if(history.length===101)return reset(true);running=true;status('训练中…');next()})
 on('one',()=>{running=oneStep=true;status('运行一轮…');next()})
 on('pin',()=>{
   pinned={cfg:settings(),frame:history[at]}
   const frame=pinned.frame
   $('reference').hidden=false
   $('savedCfg').textContent='已钉住 · '+desc(pinned.cfg)
   for(let i=0;i<8;i++)paint('saved'+i,expand(frame.pixels,i))
   $('savedNumbers').textContent=`第 ${at} 轮，图间差异 ${fixed(frame.mad)}。D 损失 ${fixed(frame.loss?.[0],3)}，G 损失 ${fixed(frame.loss?.[1],3)}。`
   $('reference').scrollIntoView({block:'nearest'});render()
 })
 on('unpin',()=>{pinned=null;$('reference').hidden=true})
 $('localEpoch').oninput=e=>{at=+e.target.value;render()}
 function changed(){
   const cfg=settings()
   presets.forEach(([,values],i)=>$('preset'+i).setAttribute('aria-pressed',keys.every(k=>+$('opt'+k).value===(values[k]??catalog[k][2]))))
   reset()
 }
 presets.forEach(([,values],i)=>on('preset'+i,()=>{
  keys.forEach(k=>$('opt'+k).value=values[k]??catalog[k][2]);changed()
 }))
 keys.forEach(k=>$('opt'+k).onchange=changed)
 changed()
 return ()=>{ticket++;pool?.terminate()}
}
function controls(){
 const choices={
  fastD:['判别器频率','每步练 1 次 → 3 次','每次仍用同一批真图，额外两次单独抽取噪声。'],
  few:['训练图数量','4,096 张 → 8 张','重复最初八张，保持每轮的总抽样次数。'],
  single:['训练图数量','4,096 张 → 1 张','只重复第一张图，这个极端条件没有学习多样性的机会。'],
  beta:['Adam 动量 β₁','0.5 → 0.9','两边优化器都更依赖此前积累的梯度。'],
  hot:['学习率','0.0002 → 0.005','生成器与判别器同时增大更新步幅。'],
  range:['真图像素','−1～1 → 0～1','生成器仍用 Tanh。判别器可能利用负值区分真伪。'],
  batch:['每批样本','64 张 → 32 张','每轮看过同样多的图，参数更新次数翻倍。'],
  narrow:['有效噪声维度','100 → 2','保留原始层宽，后 98 个坐标在训练和取样时都置零。'],
  legacy:['旧设定复跑 · 三项','范围、批量与动量同时改变','这一组还原原有三项设置，不能用来判断单个参数的影响。']
 }
 const keys=Object.keys(choices)
 const cases=[
  ['判别器太强？','fastD',5,'第 5 轮，判别器给 32 张生成图的平均分只有 0.00078，128 张真图全部判对。生成器的损失仍在增加。把时间拖到第 30 轮，最初的优势还在吗？'],
  ['模式坍塌？','few',29,'第 29 轮，32 个输入两两之间的平均像素差从基准的 24.249 缩到 2.267，字形也聚在一起。这是模式坍塌的迹象。训练池本身很窄，无法只用这个数判断还剩几种写法。'],
  ['损失下降，字变好了吗？','beta',10,'从第 9 轮到第 10 轮，生成器损失从 6.06 降至 5.45，与最近训练图的平均距离却从 72.17 升至 79.86。请比较同一列的两张字。距离也不能代替人对字形的判断。'],
  ['它在背题吗？','few',28,'第 28 轮，32 个输入中有一张生成图尤其接近训练集第 7 张。把它与真迹和差异图放在一起看。单个近邻是记忆风险的线索，不能证明模型复制了数据。']
 ]
 const basis=RUNS.trials.aligned.epochs
 root.innerHTML=title('06　/　CONTROLLED RUNS','同一滴墨，换一个条件。','为什么换一套参数，字迹就变了？从同一组初始权重出发，固定输入和每轮抽样量。先看一个失败的瞬间，再沿时间找它的起点。')+
 `<section class="sheet"><div class="in presets">${cases.map(([n],i)=>btn('fault'+i,n)).join('')}</div>
 <div id="caseNote" class="annotate" aria-live="polite"></div>
 <div class="row">${sel('factor','选择训练设置',Object.values(choices).map(c=>c[0]+'　'+c[1]))}<div class="in">${btn('backward','上一轮')}<b id="runNumber" class="mono"></b>${btn('forward','下一轮')}</div></div>
 <input id="runEpoch" type="range" min="0" max="30" value="5" aria-label="对照轮数">
 <div class="runGrid">${['基准 · 2026 调整组','试验 · 仅改一项'].map((label,i)=>`<div><div class="eyebrow" id="lane${i}">${label}</div>${series('arm'+i,'固定输入')}</div>`).join('')}</div>
 <p id="setting"></p><div id="prior" hidden><h3>同一试验的上一轮</h3>${series('before','此前输出')}</div>
 <div id="pairs" hidden><h3>哪张最相似？</h3><div class="smallGallery g3">${['生成图','最近训练图','绝对灰度差'].map((n,i)=>`<figure>${cell('pair'+i,n)}<figcaption>${n}</figcaption></figure>`).join('')}</div><p id="pairInfo"></p></div>
 </section><section class="sheet runGrid"><div><h2>在这一轮</h2><div id="measures" class="scroll"></div></div>
 <div><div class="in">${sel('measure','图表指标',['图间差异','D 损失','G 损失','距训练图','生成图平均分'])}<span class="blue">● 基准</span><span class="rust">● 试验</span></div><div id="studyPlot" class="traceGraph"></div>
 <p>图间差异越低，不同输入写出的笔画越接近。距训练图是逐张查找像素均方根误差最小的训练图，再对 32 个输入取平均。不同大小的训练池会改变最近距离。</p></div></section>
 <details class="sheet"><summary>种子、样本与指标的计算</summary><p>使用同一全连接网络，初始化种子 2023，32 个固定输入的种子 726，上面依序展示前四个。基准用 MNIST 前 4,096 张，每批 64 张，Adam 学习率 0.0002，β₁ 为 0.5。每轮各走 64 步，除非切换批量或频率。</p>
 <p>损失为当轮更新的均值。分数在该轮结束后重新计算，真图为固定的 128 张测试图，假图为 32 张探针。图间差异对 496 对输出计算平均绝对灰度差。距离和差异按显示范围 0–255 计算，真图范围错位的两组先将灰度翻倍再减 255、截去负值，可能掩盖差异。模型得分用原始浮点输出。</p>
 <p>这些是单个种子的实际记录。没有挑选样本替代不理想的输出，案例特写另行标出。初始轮尚未训练，不记录损失。</p></details>
 <div class="in chapterLinks">${link('train','用小网络亲手试一次')}${link('time','看两条完整主轨迹')}</div>`
 const state=() => [keys[+$('factor').value],+$('runEpoch').value]
 function render(){
  const [key,i]=state(),run=RUNS.trials[key].epochs,a=basis[i],b=run[i]
  const which=cases.findIndex(x=>x[1]===key&&x[2]===i)
  $('caseNote').hidden=which<0
  $('caseNote').textContent=cases[which]?.[3]||''
  cases.forEach((c,j)=>$('fault'+j).setAttribute('aria-pressed',j===which))
  $('runNumber').textContent=`第 ${pad(i)} / 30 轮`
  $('backward').disabled=!i;$('forward').disabled=i===30;slide($('runEpoch'))
  $('lane1').textContent='试验 · '+choices[key][1]
  $('setting').textContent=choices[key][2]
  strip('arm0',Forge.decode(a.samples));strip('arm1',Forge.decode(b.samples))
  $('prior').hidden=which!==2
  if(which===2)strip('before',Forge.decode(run[i-1].samples))
  $('pairs').hidden=!b.match
  if(b.match){
   const m=b.match,u=Forge.decode(m.query),v=Forge.decode(RUNS.examples).slice(m.y*784,(m.y+1)*784)
   paint('pair0',u);paint('pair1',v);paint('pair2',u.map((x,j)=>Math.abs(x-v[j])))
   $('pairInfo').textContent=`在 32 张输出中挑出最接近训练集的一张。输入 ${pad(m.x+1)} 距训练图 ${m.y+1} 的均方根误差为 ${m.minimum}，距 10,000 张测试图中最近的一张为 ${m.other}。`
  }
  const measures=[x=>x.mad,x=>x.d[0],x=>x.d[1],x=>x.nearest,x=>x.avgFake]
  const rows=[['D 损失',x=>fixed(x.d[0],5)],['G 损失',x=>fixed(x.d[1],4)],['真图平均分',x=>fixed(x.avgReal,5)],['假图平均分',x=>fixed(x.avgFake,5)],['真图判真',x=>x.trueCount+'/128'],['假图判真',x=>x.accepted+'/32'],['图间差异',x=>fixed(x.mad,3)],['距训练图',x=>fixed(x.nearest,3)]]
  $('measures').innerHTML=`<table><thead><tr><th>指标 · 阈值 0.5</th><th>基准</th><th>试验</th></tr></thead><tbody>${rows.map(([label,f])=>`<tr><th>${label}</th><td>${f(a)}</td><td>${f(b)}</td></tr>`).join('')}</tbody></table>`
  const metric=measures[+$('measure').value]
  plot('studyPlot',basis.map(metric),run.map(metric),i)
 }
 cases.forEach(([,key,i],j)=>on('fault'+j,()=>{$('factor').value=keys.indexOf(key);$('runEpoch').value=i;$('measure').value=[4,0,2,3][j];render()}))
 $('runEpoch').oninput=$('factor').onchange=$('measure').onchange=render
 on('backward',()=>{$('runEpoch').stepDown();render()})
 on('forward',()=>{$('runEpoch').stepUp();render()})
 $('fault0').click()
}
function atlas(){
 const all=new Float32Array(Forge.decode(CLOUD.vectors).buffer)
 const vectors=Array.from({length:all.length/100},(_,i)=>all.subarray(i*100,i*100+100))
 const n=vectors.length
 root.innerHTML=title('08　/　LATENT SPACE','相似的字，住得近吗？','这里有 768 个固定的随机输入。点一枚字，比较它在图上的邻居和它在 100 维空间里的邻居。换一次投影，看看原来挤在一起的字会分开多远。')+
 `<section class="sheet"><div class="row"><div class="in">${sel('atlasModel','选择生成器',['2023 原模型','2026 调整组'])}${sel('projection','选择投影',['按成图投影','按潜向量投影'])}</div>
 <div class="in">${btn('out','缩小')}<span id="magnification" class="mono"></span>${btn('zoom','放大')}${btn('home','全图')}${btn('nextPoint','随机选点')}</div></div>
 <div class="atlasLayout"><div>
 <canvas id="field" tabindex="0" role="img" aria-label="768 张字的投影图。按方向键平移，加减号缩放，按方括号依次选点，Home 恢复全图。"></canvas>
 <p class="small">拖动平移，滚轮或双指缩放。淡点表示被遮挡的字。红圈表示选点，蓝线连向下方选定的六个邻居。</p><p id="kept"></p></div>
 <aside><div class="row"><div class="eyebrow" id="pointName"></div><label>第 <input id="pointId" type="number" min="1" max="${n}" value="1" aria-label="输入点的编号"> 点</label></div>
 <div class="smallGallery g3">${['实时生成','最近训练图','绝对灰度差'].map((x,i)=>`<figure>${cell('sample'+i,x)}<figcaption>${x}</figcaption></figure>`).join('')}</div><p id="neighbourNote"></p>
 <details><summary>查看这 100 个输入值</summary><div id="coords" class="mono"></div></details>
 <div class="row neighborHeading"><h3>它的六位邻居</h3>${sel('space','邻居的距离',['二维投影','100 维输入','784 维成图'])}</div>
 <div id="beside">${loop(6,i=>`<button id="visit${i}">${cell('near'+i,'邻近输出 '+(i+1))}<span id="nearText${i}" class="mono"></span></button>`)}</div><p class="small" id="overlap"></p>
 </aside></div></section>
 <details class="sheet"><summary>为什么一张图画不全？</summary>
 <p>从标准正态分布一次抽取 768 个 100 维向量，种子 808，不按数字筛选。两套模型共享输入。成图模式在各自的 784 个像素上分别做主成分分析（PCA），潜向量模式对随机输入做 PCA。只画方差最大的两个方向。缩略图为预计算结果，选中的大图和邻居由当前设备重新推理。</p>
 <p>邻居按所选空间的欧氏距离排列。右侧真图另按显示灰度的像素均方根误差从训练集检索，标签只属于真图。原模型的背景校正与字形页一致。最近图可能长得并不像，不能据此确定是否记忆训练集。</p></details>
 <div class="chapterLinks">${link('studio','回到两端之间的插值')}</div>`
 const c=$('field'),ctx=c.getContext('2d'),texture=document.createElement('canvas')
 texture.width=32*14;texture.height=Math.ceil(n/32)*14
 const brush=texture.getContext('2d')
 let selected=0,mode=0,dataset,pool,plane,imageSpace,neighbours,hover=-1
 let w=0,h=0,cx=0,cy=0,unit=0,scale=1,tx=0,ty=0
 const xy=i=>[w/2+tx+(plane[i][0]-cx)*unit*scale,h/2+ty-(plane[i][1]-cy)*unit*scale]
 const projection=()=>+$('projection').value, space=()=>+$('space').value
 const write=i=>Metrics.ink(net[mode].infer(vectors[i]),mode===0)
 function textureMap(){
  const small=Forge.decode(dataset.thumbs),buf=brush.createImageData(texture.width,texture.height)
  for(let i=0;i<n;i++)for(let p=0;p<196;p++){
   buf.data.set([13,43,102,small[196*i+p]],4*((14*(i>>5)+(p/14|0))*texture.width+(i%32)*14+p%14))
  }
  brush.putImageData(buf,0,0)
 }
 function draw(){
  if(!w||!neighbours)return
  ctx.clearRect(0,0,w,h)
  ctx.strokeStyle='#1b499218';ctx.lineWidth=.8
  ctx.beginPath()
  const stride=Math.min(w,h)*scale/8
  for(let x=(w/2+tx)%stride;x<w;x+=stride){ctx.moveTo(x,0);ctx.lineTo(x,h)}
  for(let y=(h/2+ty)%stride;y<h;y+=stride){ctx.moveTo(0,y);ctx.lineTo(w,y)}
  ctx.stroke()
  const size=Math.min(54,Math.max(18,Math.min(w,h)*.055*Math.pow(scale,.39)))
  function mark(i,kind=''){
   const [x,y]=xy(i)
   if(kind){
    ctx.fillStyle='#f8f7f2';ctx.strokeStyle=kind;ctx.lineWidth=kind==='#ba402b'?2:1
    ctx.beginPath();ctx.arc(x,y,size*.61,0,2*Math.PI);ctx.fill();ctx.stroke()
   }
   ctx.drawImage(texture,14*(i%32),14*(i>>5),14,14,x-size/2,y-size/2,size,size)
  }
  ctx.fillStyle='#16479655'
  const placed=new Set(),visible=[]
  for(let i=0;i<n;i++){
   const [x,y]=xy(i)
   if(x<0||x>w||y<0||y>h)continue
   ctx.fillRect(x-1,y-1,2,2)
   const key=Math.floor(x/size)*10000+Math.floor(y/size)
   if(!placed.has(key)){placed.add(key);visible.push(i)}
  }
  ctx.globalAlpha=.76
  for(const i of visible)mark(i)
  ctx.globalAlpha=1
  const [x,y]=xy(selected)
  ctx.lineWidth=.9;ctx.strokeStyle='#163e9b9e'
  ctx.beginPath()
  for(const {i} of neighbours){ctx.moveTo(x,y);ctx.lineTo(...xy(i))}
  ctx.stroke()
  for(const {i} of neighbours)mark(i,'#163e9b77')
  if(hover>=0)mark(hover,'#163e9b')
  mark(selected,'#ba402b')
  $('magnification').textContent=fixed(scale,1)+'×'
  $('out').disabled=scale<=1;$('zoom').disabled=scale>=64
 }
 function resize(){
  const dpr=Math.min(2,window.devicePixelRatio||1)
  w=c.clientWidth;h=c.clientHeight
  c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0)
  const xs=plane.map(v=>v[0]),ys=plane.map(v=>v[1])
  cx=(Math.max(...xs)+Math.min(...xs))/2;cy=(Math.max(...ys)+Math.min(...ys))/2
  unit=Math.min((w-44)/(Math.max(...xs)-Math.min(...xs)),(h-44)/(Math.max(...ys)-Math.min(...ys)))
  draw()
 }
 function select(i,follow=false){
  selected=i;hover=-1
  const idx=dataset.refs[i],u=write(i),v=pool.subarray(idx*784,(idx+1)*784)
  $('pointName').textContent='Z / '+String(i+1).padStart(3,'0')
  $('pointId').value=i+1
  paint('sample0',u);paint('sample1',v);paint('sample2',u.map((x,k)=>Math.abs(x-v[k])))
  $('neighbourNote').textContent=`在 ${dataset.n.toLocaleString('en-US')} 张训练图中，距第 ${dataset.ids[idx]+1} 张最近。真图标作 ${dataset.labels[idx]}，均方根误差 ${fixed(Metrics.rms(u,v))}。`
  $('coords').innerHTML=Array.from(vectors[i],(x,k)=>`<span>${k+1}　${fixed(x,4)}</span>`).join('')
  const projected=Study.nearest(plane,i,2),raw=Study.nearest(vectors,i,100)
  if(space()===2&&!imageSpace)imageSpace=vectors.map((_,j)=>write(j))
  neighbours=space()===0?projected:space()===1?raw:Study.nearest(imageSpace,i,784)
  neighbours.forEach(({i:j,d},k)=>{
   paint('near'+k,write(j));$('nearText'+k).textContent='#'+(j+1)+' · '+fixed(d,1)
   on('visit'+k,()=>select(j,true))
  })
  $('overlap').textContent=`编号后为欧氏距离。二维和 100 维各自的六位邻居，只有 ${projected.filter(o=>raw.some(r=>r.i===o.i)).length} 位重合。点字继续走。`
  if(follow&&scale>1){const [x,y]=xy(i);tx+=w/2-x;ty+=h/2-y}
  draw()
 }
 function project(){
  plane=projection()?CLOUD.latent:dataset.xy
  const kept=projection()?CLOUD.retained:dataset.explained
  $('kept').textContent=`把 ${projection()?100:784} 维压到二维，只保留 ${fixed(100*kept,1)}% 的方差。图上靠近的两个点，在原空间可能相隔很远。`
  scale=1;tx=ty=0;resize();select(selected)
 }
 function change(){
  mode=+$('atlasModel').value;dataset=CLOUD.sets[mode];pool=Forge.decode(dataset.nearby);imageSpace=null
  textureMap();project()
 }
 function zoom(f,x=w/2,y=h/2){
  const next=Math.min(64,Math.max(1,scale*f)),k=next/scale
  tx=(x-w/2)*(1-k)+tx*k;ty=(y-h/2)*(1-k)+ty*k;scale=next
  if(scale===1)tx=ty=0
  hover=-1;draw()
 }
 function closest([x,y]){
  let best=Infinity,hit=0
  plane.forEach((_,i)=>{const [a,b]=xy(i),d=(x-a)**2+(y-b)**2;if(d<best){best=d;hit=i}})
  return hit
 }
 const contacts=new Map()
 let moved=false,start,span=0
 const point=e=>{const rect=c.getBoundingClientRect();return [e.clientX-rect.left,e.clientY-rect.top]}
 const pinch=()=>{const [a,b]=contacts.values();return Math.hypot(a[0]-b[0],a[1]-b[1])}
 c.onpointerdown=e=>{
  c.setPointerCapture(e.pointerId)
  start=point(e);contacts.set(e.pointerId,start);moved=contacts.size>1
  if(contacts.size===2)span=pinch()
 }
 c.onpointermove=e=>{
  const p=point(e),prev=contacts.get(e.pointerId)
  if(!prev){hover=closest(p);draw();return}
  contacts.set(e.pointerId,p)
  if(contacts.size===2){
   const length=pinch(),[a,b]=contacts.values()
   if(span>0)zoom(length/span,(a[0]+b[0])/2,(a[1]+b[1])/2)
   span=length;return
  }
  if(Math.hypot(p[0]-start[0],p[1]-start[1])>4)moved=true
  if(moved){tx+=p[0]-prev[0];ty+=p[1]-prev[1];hover=-1;draw()}
 }
 c.onpointerup=e=>{if(!moved&&contacts.has(e.pointerId))select(closest(point(e)));contacts.delete(e.pointerId)}
 c.onpointercancel=e=>contacts.delete(e.pointerId)
 c.onpointerleave=()=>{hover=-1;draw()}
 c.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0017),...point(e))},{passive:false})
 c.onkeydown=e=>{
  const k=e.key
  if(['+','=','-'].includes(k))zoom(k==='-'?1/1.5:1.5)
  else if(k==='Home')project()
  else if(k==='['||k===']')select((selected+(k===']'?1:-1)+n)%n,true)
  else if(k.startsWith('Arrow')){
   tx+=k==='ArrowRight'?-35:k==='ArrowLeft'?35:0;ty+=k==='ArrowDown'?-35:k==='ArrowUp'?35:0;draw()
  }else return
  e.preventDefault()
 }
 on('zoom',()=>zoom(1.75,...xy(selected)));on('out',()=>zoom(1/1.75,...xy(selected)))
 on('home',project);on('nextPoint',()=>select((selected+1+Math.floor(Math.random()*(n-1)))%n,true))
 $('projection').onchange=project;$('atlasModel').onchange=change;$('space').onchange=()=>select(selected)
 $('pointId').onchange=()=>select(Math.min(n-1,Math.max(0,Math.trunc(+$('pointId').value)-1)),true)
 change()
 const observer=new ResizeObserver(resize);observer.observe(c)
 return ()=>observer.disconnect()
}
function notes(){
 const tree='https://github.com/MingTAT/GANForge/tree/a96ec6d4035120ceda5b14aefca69a9fd317f6ee'
 const groups=[
  [1,8,'准备工具'],[9,26,'生成器如何从随机数写出一张字'],[27,43,'判别器怎样把一张图压成一个数'],
  [44,56,'权重、优化器和真图的范围'],[57,78,'先让判别器分辨真伪'],[79,88,'再让生成器改变判断'],[89,94,'保留下来的和没有保留下来的']
 ]
 const remarks={
  1:'张量计算与反向求导。',2:'导入模型、层和损失函数。',3:'原脚本导入绘图工具，但没有保存中途的样张。',4:'原脚本导入后未使用。',5:'获取手写数字和标签。',6:'把灰度图转为浮点张量。',7:'按批抽取样本。',
  10:'把生成网络定义为一个可训练模块。',11:'初始化时构造层。',12:'让父类记录子模块和参数。',13:'数据依次流过下列层。',
  14:'100 个随机坐标先组合成 256 个特征，无类别输入。',15:'把负值截为零，引入非线性。',16:'扩展到 512 个特征，供多个像素共用。',17:'再次加入非线性，否则连续线性层可合并。',18:'逐个输出 784 个像素，不使用卷积核。',19:'Tanh 把每个像素限制在 −1 到 1 之间。',22:'一次可以输入多个随机向量。',23:'调用前面定义的所有层。',24:'还原批次、单通道、高、宽。改变形状不引入卷积。',25:'返回合成图，仍然保留梯度。',28:'创建与生成器分开的模块。',29:'定义用于打分的层。',30:'评分的计算顺序。',31:'先组合整张图的像素。没有局部卷积核或空间权重共享。',32:'负值一侧保留 0.2 倍斜率，负激活仍能传递梯度。',33:'进一步压缩特征。',34:'同样保留负区间梯度。',35:'每张图只输出一个原始分数。',36:'把分数映到 0～1。它不保证是校准好的真实概率。',39:'接收真图或生成图。',40:'把 28 × 28 按同一顺序展平。',41:'逐层计算分数。',42:'返回每张图的判真分数。',
  45:'随机初始化生成器。旧脚本没有固定随机种子。',46:'判别器独立初始化。',49:'二元交叉熵，让输出靠近给定目标。',50:'Adam 只更新生成器参数，未另设 β₁，默认 0.9。',51:'判别器有自己的 Adam 状态，步长相同。',54:'ToTensor 把 MNIST 的字节变成 0～1 的真图。这里没有再转换为 −1～1。',55:'每批 32 张，打乱顺序。',58:'训练 100 轮。',59:'读入整批真图，忽略数字标签，所以无法点名要一个 7。',61:'真图的目标分数为 1。',62:'假图的目标分数为 0。',64:'给真图打分。',65:'若真图分数太低，损失增大。',67:'为每个样本抽取一个 100 维标准正态向量。',68:'生成第一批假图。',70:'这次前向计算的结果立即被下一行覆盖，没有用于更新。',71:'切断生成器的梯度路径，单独训练判别器。',72:'若假图分数太高，损失增大。',74:'两部分直接相加，所以 D 损失和 G 损失不宜直接比大小。',75:'清空判别器此前累积的梯度。',76:'计算 D 的梯度。',77:'更新判别器一次。',80:'重新抽噪声，与刚才那批不同。',81:'生成新图。',82:'保留梯度穿过判别器、传回生成器的路径。',84:'把目标换成 1，让生成器学会提高假图的分数。',85:'清空 G 的旧梯度。',86:'反向求导，此处也为 D 计算了梯度。',87:'只有 G 的优化器执行更新。D 的梯度会在下一批清空。',90:'缩进在内层循环之外，打印的是最后一批的损失。复跑记录的是全轮均值。',93:'训练结束才保存生成器参数，缺少中间快照和优化器状态。',94:'同样只保存判别器的最终参数。'
 }
 const code=(line)=>line.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
 const read=groups.map(([start,end,name],j)=>`<details class="walk" ${j===1?'open':''}><summary><span class="mono">${pad(start)}–${pad(end)}</span>　${name}</summary>${loop(end-start+1,i=>{
  const k=start+i,text=SAVEDCODE[k-1]
  return `<div class="codeRow${remarks[k]?'':' mutedLine'}"><code><span>${pad(k)}</span>${code(text)}</code><div>${remarks[k]||''}</div></div>`
 })}</details>`).join('')
 const table=[['样本','60,000 张','4,096 张','4,096 张'],['真图范围','0～1','0～1','−1～1'],['生成器','Tanh','Tanh','Tanh'],['每批','32','32','64'],['Adam β₁','0.9','0.9','0.5'],['学习率','0.0002','0.0002','0.0002'],['训练轮数','100','100','100'],['随机种子','未设定','2023','2023'],['可回看','最终权重','0～100 轮','0～100 轮']]
 root.innerHTML=title('09　/　WHAT I MISUNDERSTOOD IN 2023','重读一份旧代码。','2023 年的 README 写了 DCGAN。翻到实现里，却找不到一个卷积层。沿着 94 行代码，看看当年的网络实际做了什么，今天又能验证多少。')+
 `<div class="in chapterLinks"><a class="jump" href="${tree}" target="_blank" rel="noopener">查看 2023 年存档 ↗</a>${link('compare','看真正的卷积网络')}</div>
 <section class="sheet runGrid"><div><div class="eyebrow">01　/　结构</div><h2>把 784 个数摆成方形。</h2><p>全连接层直接从所有输入组合出每个像素。它很容易搭建，足以让一张 28 × 28 的小图参与对抗训练。代价是相同笔画出现在不同位置时，网络没有共享的局部滤镜可借用。第 24 行的 reshape 只是重新排列这些数。</p></div>
 <div><div class="eyebrow">02　/　范围</div><h2>判别器也可能找捷径。</h2><p>第 19 行让假图可以出现负值，第 54 行的真图却不会。在某些阶段，判别器可能只凭灰度范围就能区分图像。调整组还动了批量和动量，因此两条轨迹的差别不能全算在归一化上。</p>${link('controls','把三个参数逐一分开')}</div></section>
 <section class="sheet"><div class="eyebrow">03　/　重新加载权重</div><h2>2023 年的两份文件还能工作吗？</h2>
 <div class="runGrid"><div><h3>给生成器相同的输入</h3><div class="smallGallery g3">${['原权重输出','浏览器量化','绝对灰度差'].map((name,i)=>`<figure>${cell('verify'+i,name)}<figcaption>${name}</figcaption></figure>`).join('')}</div>
 <div class="in">${sel('validateG','选择生成输入',Array.from({length:10},(_,i)=>'端点 '+i),3)}<span class="mono" id="mae"></span></div><p>原始文件由 PyTorch 读取。这里将预存的参考输出与网页用 8 位量化权重计算的结果逐像素比较，灰度范围 0～255，未校正灰底。</p></div>
 <div><h3>把手写样本右移一个像素</h3><div class="smallGallery g3">${['测试图','右移一格','绝对灰度差'].map((name,i)=>`<figure>${cell('check'+i,name)}<figcaption>${name}</figcaption></figure>`).join('')}</div><p id="fragility"></p><p>从测试题库选出这个敏感的例子，移动没有丢失墨迹。两个分数均由浏览器加载原浮点参数后计算。它展示一个反例，不能推断所有数字都如此。</p>${link('critic','用自己的字检验判别器')}</div></div></section>
 <section class="sheet"><div class="eyebrow">04　/　训练条件</div><h2>哪些时间可以找回来？</h2>
 <div class="scroll"><table><thead><tr><th>设置</th><th>2023 原脚本</th><th>旧设定复跑</th><th>调整组复跑</th></tr></thead><tbody>${table.map(r=>'<tr>'+r.map((v,j)=>j?'<td>'+v+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('')}</tbody></table></div><p>原脚本只在最后保存两份权重。2026 年重新训练了两组小样本实验。2027 年用相同种子复跑，与已有的 640 张检查点图像逐像素核对后，补全了两个版本每一轮的 32 个输入。</p>${link('time','比较两条时间轴')}</section>
 <section class="sheet"><div class="eyebrow">05　/　GAN.PY</div><h2>把解释放回代码旁。</h2><p>左侧为原文件，注解只描述代码行为和设计取舍。原作者当时的动机没有记录。</p>${read}</section>`
 function verify(){
  const id=+$('validateG').value
  const x=Forge.decode(ORIGINAL.reference).slice(id*784,(id+1)*784),y=net[0].blend(id,0,0)
  paint('verify0',x);paint('verify1',y);paint('verify2',x.map((v,i)=>Math.abs(v-y[i])))
  $('mae').textContent='平均绝对灰度差 '+fixed(Metrics.mad(x,y),3)
 }
 $('validateG').onchange=verify;verify()
 const x=Forge.decode(ORIGINAL.bank.real).slice(12*784,13*784),y=x.map((_,i)=>i%28===0?0:x[i-1])
 paint('check0',x);paint('check1',y);paint('check2',x.map((v,i)=>Math.abs(v-y[i])))
 $('fragility').textContent=`题库第 13 张真迹。判真分数 ${fixed(Critic.score(x),5)} → ${fixed(Critic.score(y),5)}。`
}
 return {train,controls,atlas,notes}[page]()
}
