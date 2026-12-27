// réseau d'abord, copie locale si l'iPad est hors connexion
const C='atelier-3';
addEventListener('install',e=>{self.skipWaiting();e.waitUntil(caches.open(C).then(c=>c.addAll(['./','modeles.json','icone.png'])))});
addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n.startsWith('atelier-')&&n!==C).map(n=>caches.delete(n)))).then(()=>self.clients.claim())));
addEventListener('fetch',e=>{if(e.request.method!=='GET')return;
 // les modèles d'IA sont lourds et ne changent pas : copie locale d'abord
 if(/\/ia\/.*\.(onnx|wasm)$/.test(e.request.url)){e.respondWith(caches.match(e.request).then(m=>m||fetch(e.request).then(r=>{if(r.ok){const k=r.clone();caches.open(C).then(c=>c.put(e.request,k)).catch(()=>{})}return r})));return}
 e.respondWith(fetch(e.request).then(r=>{if(r.ok||r.type==='opaque'){const k=r.clone();caches.open(C).then(c=>c.put(e.request,k))}return r}).catch(()=>caches.match(e.request,{ignoreSearch:true}).then(r=>r||Response.error())))});
