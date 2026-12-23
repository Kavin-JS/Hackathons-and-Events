// Zero-dependency backend: shared drop slots and orders, saved to data.json. Run: node server.js
const http = require('http'), fs = require('fs'), path = require('path');
const {share, subtotal} = require('./docs/logic');
let db = {slots:{}, orders:[]};
try { db = JSON.parse(fs.readFileSync('data.json')); } catch {}
const SLOTS = ['8:00 pm','9:30 pm','11:00 pm'];
const send = (res,code,body,type='application/json') => { res.writeHead(code,{'Content-Type':type}); res.end(type === 'application/json' ? JSON.stringify(body) : body); };
http.createServer((req,res) => {
  const url = new URL(req.url,'http://x');
  if(req.method === 'POST'){
    let raw = '';
    req.on('data', d => { raw += d; if(raw.length > 1e4) req.destroy(); });
    req.on('end', () => {
      try {
        const {slot,user,cart} = JSON.parse(raw);
        if(!SLOTS.includes(slot) || typeof user !== 'string') throw 0;
        const set = new Set(db.slots[slot] || []).add(user.slice(0,40));
        db.slots[slot] = [...set];
        let out = {members:set.size, fee:share(set.size)};
        if(url.pathname === '/api/order'){
          if(!Array.isArray(cart) || !cart.length) throw 0;
          out = {orderId:'CS-' + (10241 + db.orders.length), total:subtotal(cart) + out.fee};
          db.orders.push({...out, slot, user, cart});
        }
        fs.writeFileSync('data.json', JSON.stringify(db));
        send(res,200,out);
      } catch { send(res,400,{error:'bad request'}); }
    });
    return;
  }
  const name = url.pathname === '/' ? 'index.html' : path.basename(url.pathname);
  const file = path.join(__dirname,'docs',name);
  if(!fs.existsSync(file)) return send(res,404,{error:'not found'});
  send(res,200,fs.readFileSync(file), name.endsWith('.js') ? 'text/javascript' : 'text/html; charset=utf-8');
}).listen(process.env.PORT || 3000, () => console.log('http://localhost:' + (process.env.PORT || 3000)));
