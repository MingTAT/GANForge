// Emit the exact browser inputs to the nearest-neighbour audit.
// Pipe these bytes to nearest.py. Each row is a display-normalised digit.
'use strict'
const {writeSync}=require('node:fs')
global.window={}
const Forge=require('../docs/engine.js')
for(const name of ['archive','new'])require('../docs/'+name+'.js')
for(const [k,record] of [window.ORIGINAL,window.ALIGNED].entries()){
 const net=Forge.generator(record)
 for(let i=0;i<10;i++)for(let j=0;j<10;j++){
  const block=Buffer.alloc(101*784)
  for(let t=0;t<=100;t++){
   const raw=net.blend(i,j,t/100)
   block.set(k?raw:raw.map(v=>Math.max(0,2*v-255)),784*t)
  }
  let emitted=0
  while(emitted<block.length)emitted+=writeSync(1,block,emitted,block.length-emitted)
 }
}
