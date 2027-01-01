// Shared by the lab, offline HTML and Node tests. No external dependencies.
const Study=(()=>{
 'use strict'
 function reel(data,mode,t,decode){
   const a=data[mode.toUpperCase()+'AREEL'],b=data[mode.toUpperCase()+'BREEL']
   const bytes=new Uint8Array(32*784)
   bytes.set(decode(a[t]));bytes.set(decode(b[t]),16*784)
   return bytes
 }
 function bank(data,phase,t,decode){
   if(phase==='archive')return data.ORIGINAL.bank
   const scores=data.VERDICTS[phase][t]
   return {real:data.ORIGINAL.bank.real,fake:btoa(String.fromCharCode(...reel(data,phase,t,decode))),
           scoreReal:scores.real,scoreFake:scores.fake}
 }
 function score(cards,picks) {
   let fp=0,fn=0
   cards.forEach((c,i)=>{
     if(c.real&&!picks.has(i))fn++
     if(!c.real&&picks.has(i))fp++
   })
   return {fp,fn,hits:cards.length-fp-fn,picks}
 }
 function match(cards,threshold=.5) {
   if(cards.length!==16||cards.filter(c=>c.real).length!==8||!(threshold>=0&&threshold<=1))throw Error('Expected an 8 + 8 round and a threshold in [0, 1]')
   const order=cards.map((_,i)=>i).sort((a,b)=>cards[b].score-cards[a].score||a-b)
   const ranked=score(cards,new Set(order.slice(0,8)))
   const fixed=score(cards,new Set(order.filter(i=>cards[i].score>=threshold)))
   let better=0,equal=0
   for(const pos of cards)if(pos.real)for(const neg of cards)if(!neg.real) {
     if(pos.score>neg.score)better++
     if(pos.score===neg.score)equal++
   }
   return {order,ranked,fixed,better,equal,auc:(better+.5*equal)/64}
 }
 function seed(s) {
   return ()=>((s=Math.imul(1664525,s)+1013904223>>>0)/4294967296)
 }
 // Match Forge.round's three Fisher-Yates permutations, dropping only the images.
 function replicate(bank,n=2000) {
   const random=seed(2023)
   function shuffle(a){
     for(let i=a.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
     return a
   }
   let fixed=0,ranked=0,auc=0
   for(let i=0;i<n;i++){
     const cards=[]
     for(const real of [true,false]){
       const source=real?bank.scoreReal:bank.scoreFake
       for(const key of shuffle([...source.keys()]).slice(0,8))cards.push({real,score:source[key]})
     }
     const result=match(shuffle(cards))
     fixed+=result.fixed.hits
     ranked+=result.ranked.hits
     auc+=result.auc
   }
   return {n,fixed,ranked,auc:auc/n}
 }
 function nearest(points,index,dim,count=6){
   const target=points[index]
   return Array.from(points,(v,i)=>{
     let d=0
     for(let j=0;j<dim;j++)d+=(v[j]-target[j])**2
     return {i,d:Math.sqrt(d)}
   }).filter(o=>o.i!==index).sort((a,b)=>a.d-b.d||a.i-b.i).slice(0,count)
 }
 return {reel,bank,match,score,replicate,seed,nearest}
})()
if(typeof module!=='undefined')module.exports=Study
