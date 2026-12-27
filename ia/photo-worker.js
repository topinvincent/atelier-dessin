// Trois petits modèles d'IA tournent ici, sur l'appareil : Informative Drawings dessine au trait (t), U²-Net repère le sujet (s), TEED complète les lignes douces (b).
// La page ouvre deux ouvriers et confie à chacun ses modèles.
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
const m={};
const tenseur=(px,S,f)=>{const a=new Float32Array(S*S*3);for(let i=0;i<S*S;i++)for(let k=0;k<3;k++)a[k*S*S+i]=f(px[i*4+k]/255,k);return new ort.Tensor('float32',a,[1,3,S,S])};
const passe=async(s,x)=>(await s.run({[s.inputNames[0]]:x}))[s.outputNames[0]].data.slice();
const M=[.485,.456,.406],E=[.229,.224,.225],Y=[104.007,116.669,122.679];
onmessage=async({data:d})=>{
 if(d.wasm){ort.env.wasm.wasmBinary=d.wasm;for(const k of['t','s','b'])if(d[k])m[k]=await ort.InferenceSession.create(new Uint8Array(d[k]),{executionProviders:['wasm']}).catch(e=>{setTimeout(()=>{throw e})});return Object.values(m).every(Boolean)&&postMessage({pret:1})}
 try{const r={},{S,px,petit}=d;
  if(m.t)r.encre=await passe(m.t,tenseur(px,S,v=>v));
  if(m.s)r.masque=await passe(m.s,tenseur(petit,320,(v,k)=>(v-M[k])/E[k]));
  // TEED attend du bleu-vert-rouge, moyenne retirée
  if(m.b){const q=new Float32Array(S*S*3);for(let i=0;i<S*S;i++)for(let k=0;k<3;k++)q[k*S*S+i]=px[i*4+2-k]-Y[k];r.bords=await passe(m.b,new ort.Tensor('float32',q,[1,3,S,S]))}
  postMessage(r,Object.values(r).map(a=>a.buffer))}catch(e){postMessage({err:String(e)})}};
