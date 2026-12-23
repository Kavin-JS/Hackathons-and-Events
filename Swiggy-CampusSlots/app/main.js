const $ = id => document.getElementById(id);
const STEPS = ['Slot locked','Restaurants preparing','Rider picked up all bags','Arrived at campus gate'];
let slot, members = 1, cart = [], menu = [], timer, run = 0;
let user; try { user = sessionStorage.user ||= 'u' + Math.random().toString(36).slice(2,8); } catch { user = 'u' + Math.random().toString(36).slice(2,8); }
let online = location.protocol.startsWith('http');
const post = async (url, body) => { const r = await fetch(url,{method:'POST',body:JSON.stringify(body)}); if(!r.ok) throw new Error(r.status); return r.json(); };
function show(id){ document.querySelectorAll('section').forEach(s => s.hidden = s.id !== id); scrollTo(0,0); }
function simulate(){ online = false; clearInterval(timer); timer = setInterval(() => { if(members < 6){ members++; draw(); } }, 3000); }
async function sync(){ try { members = (await post('/api/join',{slot,user})).members; draw(); } catch { simulate(); } }
function pick(s){
  slot = s; members = 1; $('error').textContent = ''; show('order'); draw(); clearInterval(timer);
  if(online){ timer = setInterval(sync, 1500); sync(); } else simulate();
}
const count = n => cart.filter(i => i.name === n).length;
const btn = n => count(n) ? `<span><button data-r="${n}" aria-label="Remove one ${n}">−</button> <b>${count(n)}</b> <button data-n="${n}" aria-label="Add one ${n}">+</button></span>` : `<button data-n="${n}">Add</button>`;
function draw(){
  const fee = share(members);
  $('status').textContent = `${slot} · delivery ₹${fee}`;
  $('hint').textContent = `${members} joined${online ? '' : ' (simulated)'} · ` + (fee > MIN_SHARE ? 'fee falls as more join' : 'lowest fee reached');
  $('meter').style.width = Math.min(100, members / 6 * 100) + '%';
  document.querySelectorAll('[data-qty]').forEach(e => { const h = btn(e.dataset.qty); if(e.innerHTML !== h) e.innerHTML = h; });
  $('cart').innerHTML = [...new Set(cart.map(i => i.name))].map(n => `<div class="row" style="padding:2px 0"><span>${count(n)} × ${n}</span><span>₹${subtotal(cart.filter(i => i.name === n))}</span></div>`).join('');
  $('total').textContent = cart.length ? `₹${subtotal(cart) + fee} incl. delivery` : 'Your cart is empty';
  $('pay').disabled = !cart.length;
}
async function load(){
  for(const r of await swiggy.search_restaurants()){
    const items = await swiggy.get_restaurant_menu(r.id); menu.push(...items);
    $('menu').insertAdjacentHTML('beforeend', `<h2>${r.name}</h2>` + items.map(i =>
      `<div class="row"><div>${i.name}<small>₹${i.price}</small></div><span data-qty="${i.name}">${btn(i.name)}</span></div>`).join(''));
  }
}
function ask(){
  const found = suggest(menu, parseInt($('budget').value.replace(/\D/g,''), 10) || 0);
  $('answer').innerHTML = found.length ? found.map(i => `<button data-n="${i.name}">+ ${i.name} ₹${i.price}</button>`).join('') : '<p>Try a budget of ₹50 or more.</p>';
}
async function pay(){
  $('pay').disabled = true; $('error').textContent = '';
  let o;
  try { o = online ? await post('/api/order',{slot,user,cart}) : await swiggy.place_food_order(cart); }
  catch { $('error').textContent = 'Order failed. Check the server and try again.'; $('pay').disabled = false; return; }
  clearInterval(timer); const me = ++run;
  $('oid').textContent = `${o.orderId} · ${slot} · ₹${o.total ?? subtotal(cart) + share(members)} (demo)`;
  $('steps').innerHTML = STEPS.map(s => `<li>${s}</li>`).join(''); show('track');
  for(const li of $('steps').children){ if(me !== run) return; li.classList.add('done'); await new Promise(r => setTimeout(r, 1200)); }
}
function home(clear){ run++; clearInterval(timer); if(clear){ cart = []; $('budget').value = ''; $('answer').innerHTML = ''; } show('home'); }
document.addEventListener('click', e => {
  const b = e.target.closest('button'); if(!b) return; const d = b.dataset;
  if(d.slot) pick(d.slot);
  if(d.n){ cart.push(menu.find(i => i.name === d.n)); draw(); }
  if(d.r){ cart.splice(cart.findIndex(i => i.name === d.r),1); draw(); }
});
$('ask').onclick = ask; $('budget').onkeydown = e => { if(e.key === 'Enter') ask(); };
$('pay').onclick = pay; $('back').onclick = () => home(false); $('again').onclick = () => home(true); load();
