'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib')
const Forge=require('../docs/engine.js'),Study=require('../docs/study.js')
const Metrics=require('../docs/metrics.js'),miniGAN=require('../docs/minigan.js')
global.window={}
for(const name of ['archive','new','journey','timeline','legacya','legacyb','aligneda','alignedb','verdicts','cloud','source','practice','runs'])require('../docs/'+name+'.js')
const {RUNS,ORIGINAL,ALIGNED,JOURNEY,TRAINING,CLOUD,PRACTICE,SAVEDCODE}=window
const {decode}=Forge
const raw=(part,type,offset)=>zlib.gunzipSync(fs.readFileSync(path.join(__dirname,'../data/MNIST/raw/'+part+'-'+type+'-ubyte.gz'))).subarray(offset)
const train=raw('train','images-idx3',16)
const frame=(arr,i)=>arr.subarray(784*i,784*(i+1))
const bank=(mode,t)=>Study.bank(window,mode,t,decode)

test('all 6,464 cells are available for replay and all 202 replays for blind testing',()=>{
 let counts=0,old=0
 for(const mode of ['legacy','aligned']){
  for(let t=0;t<=100;t++){
   const output=Study.reel(window,mode,t,decode)
   counts+=output.length/784
   assert.deepEqual(frame(output,2),decode(JOURNEY.stream[mode][t].probe))
   const b=bank(mode,t)
   assert.equal(b.scoreReal.length,128)
   assert.equal(b.scoreFake.length,32)
   for(const p of b.scoreReal.concat(b.scoreFake))assert.ok(p>=0&&p<=1)
   assert.deepEqual(decode(b.fake),output)
   if(TRAINING[mode][t]){
    old+=output.length/784
    assert.deepEqual(b,Forge.checkpoint(window,mode,t))
   }
   if(t<=30)assert.deepEqual(decode(RUNS.trials[mode].epochs[t].samples),Metrics.ink(output.subarray(0,4*784),mode==='legacy'))
  }
 }
 assert.equal(counts,6464);assert.equal(old,640)
 assert.equal(bank('archive'),ORIGINAL.bank)
})

test('fixed threshold, same-eight rule, shared errors and tied AUC',()=>{
 const cards=Array.from({length:16},(_,i)=>({real:i%2===0,score:.5}))
 const tie=Study.match(cards)
 assert.equal(tie.auc,.5);assert.equal(tie.equal,64)
 assert.equal(tie.fixed.fp,8);assert.equal(tie.fixed.fn,0)
 assert.deepEqual([...tie.ranked.picks],[0,1,2,3,4,5,6,7])
 assert.equal(Study.match(cards,.501).fixed.fn,8)
 for(const card of cards)card.score=card.real ? .3 : .1
 const next=Study.match(cards)
 assert.equal(next.ranked.hits,16);assert.equal(next.fixed.hits,8)
 assert.equal(next.auc,1)
 assert.equal(Study.match(cards,.2).fixed.hits,16)
 assert.throws(()=>Study.match(cards,-1))
 assert.throws(()=>Study.match(cards.slice(1)))
})

test('a seed reproduces dealt cards and the 2,000-round aggregate',()=>{
 const b=bank('aligned',1),random=Study.seed(2023)
 let fixed=0,ranked=0,auc=0
 for(let i=0;i<12;i++){
  const round=Forge.round(b,random)
  const result=Study.match(round)
  fixed+=Forge.judge(round,result.ranked.picks).machine
  ranked+=result.ranked.hits;auc+=result.auc
 }
 assert.deepEqual(Study.replicate(b,12),{n:12,fixed,ranked,auc:auc/12})
 assert.deepEqual(Study.replicate(b),{n:2000,fixed:15878,ranked:29142,auc:.944453125})
})

test('eight intervention arms change one variable, and the four named cases match the records',()=>{
 const {aligned,legacy,fastD,beta,few}=RUNS.trials
 assert.equal(Object.keys(RUNS.trials).length,10)
 for(const tr of Object.values(RUNS.trials)){
  const changes=Object.keys(tr.config).filter(k=>tr.config[k]!==aligned.config[k])
  assert.equal(changes.length,tr===aligned?0:tr===legacy?3:1)
  assert.equal(tr.epochs.length,31)
  for(const [i,r] of tr.epochs.entries()){
   assert.equal(decode(r.samples).length,4*784)
   if(i>0)assert.ok(r.d.every(Number.isFinite))
   assert.ok(r.mad>=0&&r.nearest>=0)
  }
 }
 assert.equal(fastD.epochs[5].trueCount,128)
 assert.equal(fastD.epochs[5].avgFake,.00078)
 assert.equal(few.epochs[29].mad,2.267)
 assert.equal(aligned.epochs[29].mad,24.249)
 assert.ok(beta.epochs[10].d[1]<beta.epochs[9].d[1]&&beta.epochs[10].nearest>beta.epochs[9].nearest)
 const m=few.epochs[28].match,query=decode(m.query)
 assert.equal(m.minimum,14.061)
 assert.equal(m.y,6)
 assert.equal(+Metrics.rms(query,frame(train,m.y)).toFixed(3),m.minimum)
 assert.deepEqual(Buffer.from(decode(RUNS.examples)),train.subarray(0,784*8))
})

test('a browser-sized GAN performs repeatable updates, including the six adjustable settings',()=>{
 const images=decode(PRACTICE)
 assert.equal(images.length,1024*196)
 const defaults={lr:.001,batch:32,width:16,updates:1,count:1024,scaled:true}
 const model=miniGAN(defaults,images),first=model.snapshot(),after=model.step()
 assert.equal(first.epoch,0)
 assert.equal(after.epoch,1);assert.equal(after.gSteps,8)
 assert.notDeepEqual(after.pixels,first.pixels)
 assert.deepEqual(after,miniGAN(defaults,images).step())
 for(const change of [{lr:.08},{batch:64},{width:2},{updates:4},{scaled:false},{count:1}]){
  const run=miniGAN({...defaults,...change},images),r=run.step()
  assert.equal(r.dSteps,r.gSteps*(change.updates||1))
  assert.ok(r.loss.every(Number.isFinite))
  assert.notDeepEqual(r.pixels,after.pixels)
 }
 assert.throws(()=>miniGAN({...defaults,width:0},images))
})

test('both point clouds use true vectors, source images, labels and exact nearest neighbours',()=>{
 const z=new Float32Array(decode(CLOUD.vectors).buffer),labels=raw('train','labels-idx1',8)
 assert.equal(z.length,76800)
 assert.equal(CLOUD.latent.length,768)
 for(const [mode,set] of CLOUD.sets.entries()){
  assert.equal(set.xy.length,768)
  assert.ok(set.explained>CLOUD.retained&&set.explained<1)
  const saved=decode(set.nearby),thumbs=decode(set.thumbs)
  assert.equal(thumbs.length,768*196)
  const net=Forge.generator(mode?ALIGNED:ORIGINAL)
  for(const [ref,i] of set.ids.entries()){
   assert.ok(i>=0&&i<set.n)
   assert.equal(labels[i],set.labels[ref])
   assert.deepEqual(Buffer.from(frame(saved,ref)),frame(train,i))
  }
  for(const point of [0,386,767]){
   const y=Metrics.ink(net.infer(z.subarray(point*100,(point+1)*100)),!mode)
   for(let k=0;k<196;k++){
    const j=Math.floor(k/14)*56+(k%14)*2
    assert.ok(Math.abs(thumbs[point*196+k]-(y[j]+y[j+1]+y[j+28]+y[j+29])/4)<=.5)
   }
   let best=Infinity,id=-1
   for(let r=0;r<set.n;r++){
    let d=0
    for(let j=0;j<784&&d<best;j++)d+=(y[j]-train[r*784+j])**2
    if(d<best){best=d;id=r}
   }
   assert.equal(set.ids[set.refs[point]],id)
  }
  const nn=Study.nearest(set.xy,47,2)
  assert.equal(nn.length,6)
  assert.ok(nn.every(({i,d},j)=>i!==47&&(!j||d>=nn[j-1].d)))
 }
})

test('the annotated source matches every original Python line',()=>{
 const script=fs.readFileSync(path.join(__dirname,'../gan.py'),'utf8')
 assert.deepEqual(SAVEDCODE,script.replace(/\r?\n$/,'').split(/\r?\n/))
 assert.equal(SAVEDCODE.length,94)
})
