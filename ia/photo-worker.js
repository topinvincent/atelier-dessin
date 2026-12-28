// Cinq modèles d'IA tournent ici, sur l'appareil : Informative Drawings dessine au trait (t), U²-Net repère le sujet (s), TEED complète les lignes douces (b),
// YuNet trouve les visages (v) et Depth Anything V2 devine le relief (r).
// La page ouvre trois ouvriers et confie à chacun ses modèles.
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
const m={};
const tenseur=(px,S,f)=>{const a=new Float32Array(S*S*3);for(let i=0;i<S*S;i++)for(let k=0;k<3;k++)a[k*S*S+i]=f(px[i*4+k]/255,k);return new ort.Tensor('float32',a,[1,3,S,S])};
const passe=async(s,x)=>(await s.run({[s.inputNames[0]]:x}))[s.outputNames[0]].data.slice();
const M=[.485,.456,.406],E=[.229,.224,.225],Y=[104.007,116.669,122.679];
const relief384=(R,S)=>{const N=Math.round(Math.sqrt(R.length));let a=1e9,b=-1e9;for(const v of R){if(v<a)a=v;if(v>b)b=v}const D=new Float32Array(S*S);for(let y=0;y<S;y++)for(let x=0;x<S;x++){const u=Math.min(N-1.001,x*N/S),v=Math.min(N-1.001,y*N/S),i=u|0,j=v|0,p=u-i,q=v-j,g=(s,t)=>R[(j+t)*N+i+s];D[y*S+x]=((g(0,0)*(1-p)+g(1,0)*p)*(1-q)+(g(0,1)*(1-p)+g(1,1)*p)*q-a)/(b-a||1)}
 // médiane : les franges et les moustaches disparaissent, les grandes formes restent nettes
 let M=D;for(let t=0;t<2;t++){const B=new Float32Array(M);for(let y=3;y<S-3;y++)for(let x=3;x<S-3;x++){const l=[];for(let v=-3;v<4;v+=(t?1:2))for(let u=-3;u<4;u+=(t?1:2))if(u*u+v*v<11)l.push(M[(y+v)*S+x+u]);l.sort((p,q)=>p-q);B[y*S+x]=l[l.length>>1]}M=B}return M};
// YuNet : pour chaque visage, les yeux, le nez et les coins de la bouche
const visages=(r,N,S)=>{const l=[];for(const p of[8,16,32]){const w=N/p,c=r['cls_'+p].data,o=r['obj_'+p].data,k=r['kps_'+p].data;for(let i=0;i<w*w;i++){const s=Math.sqrt(c[i]*o[i]);if(s>.75)l.push({s,p:[0,1,2,3,4].map(j=>[(k[i*10+j*2]+i%w)*p/N*S,(k[i*10+j*2+1]+Math.floor(i/w))*p/N*S])})}}
 l.sort((a,b)=>b.s-a.s);const g=[];for(const{p}of l){const e=Math.hypot(p[1][0]-p[0][0],p[1][1]-p[0][1]);if(e>S*.035&&!g.some(q=>Math.hypot(q[2][0]-p[2][0],q[2][1]-p[2][1])<e))g.push(p);if(g.length>4)break}return g};
onmessage=async({data:d})=>{
 if(d.wasm){ort.env.wasm.wasmBinary=d.wasm;for(const k of['t','s','b','v','r'])if(d[k])m[k]=await ort.InferenceSession.create(new Uint8Array(d[k]),{executionProviders:['wasm']}).catch(e=>{setTimeout(()=>{throw e})});return Object.values(m).every(Boolean)&&postMessage({pret:1})}
 try{const r={},{S,px,petit,moyen,grand}=d;
  if(m.t)r.encre=await passe(m.t,tenseur(px,S,v=>v));
  if(m.s)r.masque=await passe(m.s,tenseur(petit,320,(v,k)=>(v-M[k])/E[k]));
  // TEED attend du bleu-vert-rouge, moyenne retirée
  if(m.b){const q=new Float32Array(S*S*3);for(let i=0;i<S*S;i++)for(let k=0;k<3;k++)q[k*S*S+i]=px[i*4+2-k]-Y[k];r.bords=await passe(m.b,new ort.Tensor('float32',q,[1,3,S,S]))}
  if(m.v){const N=640,q=new Float32Array(N*N*3);for(let i=0;i<N*N;i++)for(let k=0;k<3;k++)q[k*N*N+i]=grand[i*4+2-k];r.visages=visages(await m.v.run({[m.v.inputNames[0]]:new ort.Tensor('float32',q,[1,3,N,N])}),N,S)}
  if(m.r)r.relief=relief384(await passe(m.r,tenseur(moyen,392,(v,k)=>(v-M[k])/E[k])),S);
  postMessage(r,Object.values(r).filter(a=>a.buffer).map(a=>a.buffer))}catch(e){postMessage({err:String(e)})}};
