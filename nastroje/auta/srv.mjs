import http from 'http';import fs from 'fs';
http.createServer((q,s)=>{const p=q.url.split('?')[0],f=p==='/k.js'?'../../knihovny.js':p==='/all.js'?'/tmp/all.js':p==='/'?'g.html':'';if(!f||!fs.existsSync(f)){s.writeHead(404);return s.end()}s.writeHead(200,{'content-type':f.endsWith('.js')?'text/javascript':'text/html; charset=utf-8'});s.end(fs.readFileSync(f))}).listen(8200,'127.0.0.1');
