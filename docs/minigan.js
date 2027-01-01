// A live, small 14x14 MNIST GAN. This function also runs as standalone worker code.
// One hidden layer per model, non-saturating generator loss, Adam and batch means.
function miniGAN(options,images){
 'use strict'
 const {lr,batch,width,updates,count,scaled}=options
 if(![.0002,.001,.005,.02,.08].includes(lr)||![8,16,32,64].includes(batch)||![2,8,16,32,64].includes(width)||![1,2,4].includes(updates)||![1,8,64,256,512,1024].includes(count)||typeof scaled!=='boolean'||images.length<196*count)throw Error('Invalid model settings')
 const vec=n=>new Float64Array(n)
 const rng=s=>()=>((s=Math.imul(1664525,s)+1013904223>>>0)/4294967296)
 const draws=rng(2006),learning=rng(3367),others=rng(729),probe=rng(28)
 const sigmoid=x=>1/(1+Math.exp(-x))
 const softplus=x=>Math.max(0,x)+Math.log1p(Math.exp(-Math.abs(x)))
 function noise(r){
   const v=vec(width)
   // Changing width keeps the first coordinates and number of random draws fixed.
   for(let i=0;i<64;i+=2){
     const a=Math.sqrt(-2*Math.log(1-r())),b=2*Math.PI*r()
     if(i<width){v[i]=a*Math.cos(b);v[i+1]=a*Math.sin(b)}
   }
   return v
 }
 function dense(n,m,rand){
   const k=(n+1)*m,w=vec(k),g=vec(k),mu=vec(k),var2=vec(k)
   for(let i=0;i<n*m;i++)w[i]=(rand()*2-1)*Math.sqrt(6/(n+m))
   let steps=0
   function forward(x) {
     const y=vec(m)
     for(let j=0,u=0;j<m;j++){
       let s=w[n*m+j]
       for(let i=0;i<n;i++)s+=w[u++]*x[i]
       y[j]=s
     }
     return y
   }
   function grad(x,dy,add,needInput=true) {
     const dx=needInput?vec(n):null
     for(let j=0,u=0;j<m;j++){
       const b=dy[j]
       if(add)g[n*m+j]+=b
       for(let i=0;i<n;i++,u++){
         if(add)g[u]+=b*x[i]
         if(needInput)dx[i]+=b*w[u]
       }
     }
     return dx
   }
   function apply(){
     const ma=1/(1-.5**++steps),mb=1/(1-.999**steps)
     for(let i=0;i<k;i++){
       const a=g[i]/batch
       mu[i]=.5*mu[i]+.5*a;var2[i]=.999*var2[i]+.001*a*a
       w[i]-=lr*mu[i]*ma/(Math.sqrt(var2[i]*mb)+1e-8)
       g[i]=0
     }
   }
   return {forward,grad,apply}
 }
 const ga=dense(width,32,rng(1)),gb=dense(32,196,rng(2))
 const da=dense(196,16,rng(3)),db=dense(16,1,rng(4))
 function generate(z){
   const h=ga.forward(z)
   for(let i=0;i<h.length;i++)h[i]=Math.max(0,h[i])
   const x=gb.forward(h)
   for(let i=0;i<x.length;i++)x[i]=Math.tanh(x[i])
   return {h,x}
 }
 function judge(x,label,add){
   const a=da.forward(x)
   for(let i=0;i<a.length;i++)if(a[i]<0)a[i]*=.2
   const v=db.forward(a)[0]
   const h=db.grad(a,[sigmoid(v)-label],add)
   for(let i=0;i<a.length;i++)if(a[i]<0)h[i]*=.2
   return {dx:da.grad(x,h,add,!add),loss:softplus(label?-v:v)}
 }
 const train=Array.from({length:count},(_,i)=>Float64Array.from(
   images.subarray(196*i,196*(i+1)),v=>scaled?v/127.5-1:v/255))
 const fixed=Array.from({length:8},()=>noise(probe))
 let epoch=0
 function snapshot(loss=null){
   const probes=fixed.map(z=>generate(z).x)
   let dist=0
   const pixels=new Uint8Array(8*196)
   probes.forEach((x,i)=>{
     for(let j=0;j<196;j++){
       if(!Number.isFinite(x[j]))throw Error('Non-finite output')
       pixels[i*196+j]=Math.round(127.5*(1+x[j]))
       for(let h=0;h<i;h++)dist+=Math.abs(pixels[i*196+j]-pixels[h*196+j])
     }
   })
   return {epoch,loss,pixels,mad:dist/(28*196),gSteps:epoch*256/batch,dSteps:epoch*256*updates/batch}
 }
 function step(){
   let dl=0,gl=0
   for(let t=0;t<256;t+=batch){
     const rows=Array.from({length:batch},()=>train[Math.floor(draws()*count)])
     for(let k=0;k<updates;k++){
       for(const x of rows){
         dl+=judge(x,1,true).loss
         dl+=judge(generate(noise(k?others:learning)).x,0,true).loss
       }
       da.apply();db.apply()
     }
     for(let i=0;i<batch;i++){
       const z=noise(learning),{h,x}=generate(z)
       const {dx,loss}=judge(x,1,false)
       gl+=loss
       for(let j=0;j<x.length;j++)dx[j]*=1-x[j]*x[j]
       const dh=gb.grad(h,dx,true)
       for(let j=0;j<h.length;j++)if(h[j]===0)dh[j]=0
       ga.grad(z,dh,true,false)
     }
     ga.apply();gb.apply()
   }
   epoch++
   return snapshot([dl/(256*updates),gl/256])
 }
 return {step,snapshot}
}
if(typeof module!=='undefined')module.exports=miniGAN
