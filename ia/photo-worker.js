// Trois petits modèles d'IA tournent ici, sur l'appareil : U²-Net repère le sujet, Informative Drawings dessine au trait, TEED complète les lignes douces.
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
let pret;
const charge=async()=>{const noms=['ort-wasm-simd-threaded.wasm','traits.onnx','sujet.onnx','bords.onnx'],poids=[14848852,8602686,4574861,248429],total=poids.reduce((a,b)=>a+b),lu=[0,0,0,0];
 const bufs=await Promise.all(noms.map(async(n,i)=>{const r=await fetch(n);if(!r.ok)throw Error(n);const f=r.body.getReader(),m=[];for(;;){const{done,value}=await f.read();if(done)break;m.push(value);lu[i]+=value.length;postMessage({p:Math.min(.99,lu.reduce((a,b)=>a+b)/total)})}return new Uint8Array(await new Blob(m).arrayBuffer())}));
 ort.env.wasm.wasmBinary=bufs[0];const o={executionProviders:['wasm']};return{t:await ort.InferenceSession.create(bufs[1],o),s:await ort.InferenceSession.create(bufs[2],o),b:await ort.InferenceSession.create(bufs[3],o)}};
const tenseur=(px,S,f)=>{const a=new Float32Array(S*S*3);for(let i=0;i<S*S;i++)for(let k=0;k<3;k++)a[k*S*S+i]=f(px[i*4+k]/255,k);return new ort.Tensor('float32',a,[1,3,S,S])};
onmessage=async({data:{id,S,px,petit}})=>{try{const m=await(pret??=charge().catch(e=>{pret=null;throw e}));postMessage({id,calcul:1});
 const M=[.485,.456,.406],E=[.229,.224,.225],s=await m.s.run({[m.s.inputNames[0]]:tenseur(petit,320,(v,k)=>(v-M[k])/E[k])}),masque=s[m.s.outputNames[0]].data.slice();
 const t=await m.t.run({[m.t.inputNames[0]]:tenseur(px,S,v=>v)}),encre=t[m.t.outputNames[0]].data.slice();
 // TEED attend du bleu-vert-rouge, moyenne retirée
 const q=new Float32Array(S*S*3),Y=[104.007,116.669,122.679];for(let i=0;i<S*S;i++)for(let k=0;k<3;k++)q[k*S*S+i]=px[i*4+2-k]-Y[k];
 const b=await m.b.run({[m.b.inputNames[0]]:new ort.Tensor('float32',q,[1,3,S,S])}),bords=b[m.b.outputNames[0]].data.slice();postMessage({id,S,encre,bords,masque},[encre.buffer,bords.buffer,masque.buffer])}catch(e){postMessage({id,err:String(e)})}};
