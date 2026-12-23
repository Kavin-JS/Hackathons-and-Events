const TRIP_FEE = 60, MIN_SHARE = 10;          // assumptions, not Swiggy pricing
const share = n => Math.max(MIN_SHARE, Math.ceil(TRIP_FEE / Math.max(1, n)));
const subtotal = cart => cart.reduce((s,i) => s + i.price, 0);
const suggest = (items, budget) => items.filter(i => i.price <= budget).sort((a,b) => b.price - a.price).slice(0,3);
if (typeof module !== 'undefined') module.exports = {share, subtotal, suggest};
