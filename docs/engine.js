'use strict';
const Forge=(()=>{
 const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0))
 const floats=s=>new Float32Array(decode(s).buffer)
 const fixed=(t,n)=>decode(t.samples).slice(784*n,784*(n+1))
 function generator(record){
   const layers=record.generator.map(({w,bias,scale})=>[new Int8Array(decode(w).buffer),floats(bias),floats(scale)])
   const points=floats(record.anchors)
   function infer(z){
     if(z.length!==100)throw new Error("Expected 100 inputs")
     let a=z
     for(const [weights,bias,scale] of layers){
       const out=new Float32Array(bias.length)
       for(let i=0,k=0;i<out.length;i++){
         let sum=0
         for(let j=0;j<a.length;j++)sum+=weights[k++]*a[j]
         const val=sum*scale[i]+bias[i]
         out[i]=out.length===784?Math.tanh(val):Math.max(0,val)
       }
       a=out
     }
     return Uint8Array.from(a,v=>Math.round((v+1)*127.5))
   }
   function blend(i,j,t){
     if(![i,j].every(k=>Number.isInteger(k)&&k>=0&&k<10)||!(t>=0&&t<=1))throw new RangeError("Invalid interpolation")
     return infer(Float32Array.from({length:100},(_,k)=>points[100*i+k]*(1-t)+points[100*j+k]*t))
   }
   return {infer,blend}
 }
 function shuffle(a,rand){for(let i=a.length-1;i>0;i--){let j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function round(bank,random=Math.random){
   const items=[]
   for(const kind of ['real','fake']){
     const data=decode(bank[kind]),scores=bank[kind==='real'?'scoreReal':'scoreFake']
     for(let i of shuffle(Array.from(scores.keys()),random).slice(0,8)){
       items.push({real:kind==='real',score:scores[i],data:data.slice(i*784,(i+1)*784)})
     }
   }
   return shuffle(items,random)
 }
 function judge(cards,choice){
   if(cards.length!==16||choice.size!==8||![...choice].every(i=>Number.isInteger(i)&&i>=0&&i<16))throw new Error("Choose eight examples")
   return {human:cards.filter((o,i)=>o.real===choice.has(i)).length,machine:cards.filter(o=>o.real===(o.score>=.5)).length}
 }
 return {decode,generator,round,judge,fixed}
})()
if(typeof module!=='undefined')module.exports=Forge
