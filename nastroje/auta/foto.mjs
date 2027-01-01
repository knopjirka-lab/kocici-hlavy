import {createRequire} from 'module';import fs from 'fs';const {chromium}=createRequire('/opt/node-tools/node_modules/')('playwright');
// Snímky modelů aut přímo z hra.js. Nejdřív: node srv.mjs &   Pak: C=3 node foto.mjs /tmp/o.jpg 0 t77,popular 34,z,b,p   (0 = zblízka, 1 = zjednodušený; typ „tram“ má pohledy T1-T4)
const [,,out,low,ids,poh='34']=process.argv;const H=fs.readFileSync('../../hra.js','utf8'),vyrez=H.slice(H.indexOf('/* ============================== VOZY ='),H.indexOf('const wheelsOf ='));fs.writeFileSync('/tmp/all.js','(()=>{'+fs.readFileSync('zaklad.js','utf8')+vyrez+fs.readFileSync('studio.js','utf8')+'})();');
const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});const p=await b.newPage();p.on('pageerror',e=>console.log('ERR',String(e.stack||e).slice(0,500)));p.on('console',m=>m.type()==='error'&&console.log(m.text().slice(0,300)));
await p.goto('http://127.0.0.1:8200/');await p.waitForFunction(()=>window.__ok,null,{timeout:15000});
const P={T1:[[9,3.2,15],[0,1.7,-2],30],T2:[[-10,3.4,-22],[0,1.7,-6],28],T3:[[16,2,0],[0,1.9,0],36],T4:[[0,1.9,20],[0,1.9,0],14],B1:[[7,2.6,9],[0,1.3,0],30],B2:[[-7,2.6,-9],[0,1.3,0],30],34:[[4.2,1.9,6.4],[0,.72,0],28],z:[[-4.2,2.1,-6.4],[0,.72,0],28],b:[[9,1.1,0],[0,.78,0],28],p:[[0,1.1,9.5],[0,.8,0],20]};
console.log(await p.evaluate(()=>window.mezery));const L=ids==='vse'?await p.evaluate(()=>window.__ids):ids.split(',');const files=[];
for(const id of L)for(const v of poh.split(',')){const r=await p.evaluate(([id,low,a])=>[(id==='tram'?window.postavT(low):window.postav([id],low)),window.foto(640,400,...a)],[id,low==='1',P[v]]);if(v===poh.split(',')[0])console.log(r[0]);const f=`/tmp/g_${id}_${v}.jpg`;fs.writeFileSync(f,Buffer.from(r[1].split(',')[1],'base64'));files.push(f);}
await b.close();fs.writeFileSync('/tmp/files.txt',files.join('\n'));
import {execSync} from 'child_process';const n=+process.env.C||3;execSync(`python3 -c "
from PIL import Image,ImageDraw
F=open('/tmp/files.txt').read().split();n=${n};r=-(-len(F)//n);I=Image.new('RGB',(640*n,400*r))
for i,f in enumerate(F):
  a=Image.open(f);ImageDraw.Draw(a).text((8,8),f[7:-4],fill='black');I.paste(a,(i%n*640,i//n*400))
I.save('${out}',quality=88)"`);
