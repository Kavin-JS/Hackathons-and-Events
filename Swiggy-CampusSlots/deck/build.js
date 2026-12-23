const fs = require('fs'), P = require('pptxgenjs');
const r = fs.existsSync('research/results.json') ? JSON.parse(fs.readFileSync('research/results.json')) : null;
const p = new P(); p.layout = 'LAYOUT_16x9';
const S = [
['Campus insight',['Hypothesis: small late-night orders feel expensive','Hypothesis: many riders reach the same gate separately',
 ...(r ? [`Survey of ${r.n} students: ${r.feeDrop}% have dropped an order over fees`,`${r.wouldWait}% would wait for a slot to pay less`,`Quote: "${r.quote}"`] : ['Validation: survey to be completed before submission'])]],
['Proposed solution: Swiggy CampusSlots',['Fixed campus drop slots (8:00, 9:30, 11:00 pm)','Each student orders and pays separately; the delivery fee is shared','Differs from Group Order: no shared host cart, open to the whole campus','Assistant suggests dishes within a budget']],
['User journey',['Student: pick slot → order → watch fee fall → collect at gate','Restaurant: receives orders early, prepares for the slot','Rider: one trip to the gate with several bags','Swiggy: closes the slot, batches and assigns riders']],
['Business impact (illustrative)',['Example: 8 orders per trip instead of 1','Illustrative ₹60 trip fee: ₹10 each at 6 or more students','Test for: more orders, repeat use, lower cost per delivery','Trade-off: less fee revenue per order; pilot must show net gain']],
['Execution plan',['Pilot: 1 campus, 1 slot, 2 weeks','Pilot estimate (assumed): ₹52,000 = engineering ₹40,000 + ambassadors ₹6,000 + launch credits ₹6,000','Needs: gate access, restaurant capacity, pooled-order support','Risks: too few joiners, late drop, mixed-up bags','Metrics: orders per trip, on-time %, repeat rate, margin per trip']]];
for (const [t,b] of S){ const shot = t === 'User journey' && fs.existsSync('video/screen.png'); const s = p.addSlide(); s.background = {color:'FFF8F3'};
 s.addText(t,{x:.6,y:.4,w:8.8,h:.8,fontSize:30,bold:true,color:'B34700',isTextBox:true});
 s.addText(b.map((x,i)=>({text:x,options:{bullet:true,breakLine:i<b.length-1}})),{x:.6,y:1.45,w:shot?6:8.8,h:3.6,fontSize:19,color:'222222',paraSpaceAfter:14,valign:'top',isTextBox:true}); if(shot) s.addImage({path:'video/screen.png',x:7,y:1.3,w:2.2,h:3.91,altText:'Swiggy CampusSlots app screen'}); }
p.writeFile({fileName:'deck/CampusSlots_case.pptx'});
