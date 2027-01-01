// Capture browser-vector outputs, not a PyTorch approximation.
'use strict'
const fs=require('node:fs')
global.window={}
const Forge=require('../docs/engine.js')
for(const name of ['archive','new'])require('../docs/'+name+'.js')
const input=fs.readFileSync(process.argv[2])
const z=new Float32Array(input.buffer,input.byteOffset,input.length/4)
const result=[]
for(const [k,record] of [window.ORIGINAL,window.ALIGNED].entries()){
 const gen=Forge.generator(record)
 for(let i=0;i<z.length;i+=100){
  const raw=gen.infer(z.subarray(i,i+100))
  result.push(k?raw:raw.map(v=>Math.max(0,2*v-255)))
 }
}
fs.writeFileSync(process.argv[3],Buffer.concat(result))
