// Simulated Swiggy Food layer. Function names are modelled on Swiggy MCP tools; all data is made up.
const DATA = [
 {id:'r1',name:'Sample Dosa Corner',items:[['Masala dosa',70],['Idli (4)',50],['Podi dosa',80]]},
 {id:'r2',name:'Sample Biryani House',items:[['Chicken biryani',160],['Veg biryani',120],['Parotta (2)',50]]},
 {id:'r3',name:'Sample Roll Stop',items:[['Paneer roll',90],['Egg roll',70],['Cold coffee',60]]}
];
const swiggy = {
  search_restaurants: async () => DATA.map(({id,name}) => ({id,name})),
  get_restaurant_menu: async id => DATA.find(r => r.id === id).items.map(([name,price]) => ({name,price,restaurant:id})),
  place_food_order: async cart => ({orderId:'DEMO-' + Date.now().toString().slice(-5), cart}),
  track_food_order: async step => ['Slot locked','Restaurants preparing','Rider picked up all bags','Arrived at campus gate'][step]
};
