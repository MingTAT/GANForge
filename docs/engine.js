'use strict';
const Forge=(()=>{
 const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0))
 const floats=s=>new Float32Array(decode(s).buffer)
 const fixed=(t,n)=>decode(t.samples).slice(784*n,784*(n+1))
 function network(packed,size,slope=0){
   const layers=packed.map(({w,bias,scale})=>[new Int8Array(decode(w).buffer),floats(bias),floats(scale)])
   return function infer(z){
     if(z.length!==size)throw new Error("Expected "+size+" inputs")
     let a=z
     for(const [weights,bias,scale] of layers){
       const out=new Float32Array(bias.length)
       for(let i=0,k=0;i<out.length;i++){
         let sum=0
         for(let j=0;j<a.length;j++)sum+=weights[k++]*a[j]
         const val=sum*scale[i]+bias[i]
         out[i]=out.length===784?Math.tanh(val):Math.max(slope*val,val)
       }
       a=out
     }
     return Uint8Array.from(a,v=>Math.round((v+1)*127.5))
   }
 }
 function generator(record){
   const infer=network(record.generator,100),points=floats(record.anchors)
   function vector(i,j,t){
     if(![i,j].every(k=>Number.isInteger(k)&&k>=0&&k<10)||!(t>=0&&t<=1))throw new RangeError("Invalid interpolation")
     return Float32Array.from({length:100},(_,k)=>points[100*i+k]*(1-t)+points[100*j+k]*t)
   }
   return {infer,vector,blend:(i,j,t)=>infer(vector(i,j,t))}
 }
 function conditional(record){
   const infer=network(record.layers,74,0.2), noise=floats(record.noise)
   return (digit,slot)=>{
     if(!Number.isInteger(digit)||digit<0||digit>9||!Number.isInteger(slot)||slot<0||slot>7)throw new RangeError('Invalid label or sample')
     const input=new Float32Array(74)
     input.set(noise.subarray(slot*64,slot*64+64))
     input[64+digit]=4
     return infer(input)
   }
 }
 function neighbours(record){
   const refs=new DataView(decode(record.refs).buffer), images=decode(record.images)
   return (left,right,percent)=>{
     const ref=refs.getUint16(((10*left+right)*101+percent)*2,true)
     return {id:record.ids[ref],label:record.labels[ref],data:images.subarray(784*ref,784*(ref+1)),count:record.count}
   }
 }
 function checkpoint(data,phase,epoch){
   if(phase==='archive')return data.ORIGINAL.bank
   const scores=data.JOURNEY.scores[phase][epoch]
   return {real:data.ORIGINAL.bank.real,fake:data.TRAINING[phase][epoch].samples,
           scoreReal:scores.real,scoreFake:scores.fake}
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
 function breakdown(cards,choice){
   const result=judge(cards,choice)
   result.shared=[];result.sharedReal=[];result.acceptedFake=0
   cards.forEach((card,i)=>{
     if(!card.real&&choice.has(i)){
       result.acceptedFake++
       if(card.score>=.5)result.shared.push(i)
     }else if(card.real&&!choice.has(i)&&card.score<.5)result.sharedReal.push(i)
   })
   return result
 }
 return {decode,generator,round,judge,fixed,conditional,neighbours,checkpoint,breakdown}
})()
if(typeof module!=='undefined')module.exports=Forge
