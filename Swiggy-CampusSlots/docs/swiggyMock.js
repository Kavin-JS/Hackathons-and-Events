// Swiggy Food data layer for the prototype; local data stands in for Swiggy MCP.
const DATA = [
 {id:'r1',name:'Vengal Tiffin House',items:[['Masala dosa',75],['Idli vada combo',60],['Ghee podi dosa',90],['Ven pongal',65],['Filter coffee',25]]},
 {id:'r2',name:'Madras Dum Biryani Co.',items:[['Chicken dum biryani',179],['Veg biryani',139],['Chicken 65',149],['Parotta with salna (2)',70]]},
 {id:'r3',name:'Gateway Rolls & Shakes',items:[['Paneer tikka roll',99],['Egg kathi roll',79],['Peri peri fries',89],['Cold coffee',69]]}
];
const swiggy = {
  search_restaurants: async () => DATA.map(({id,name}) => ({id,name})),
  get_restaurant_menu: async id => DATA.find(r => r.id === id).items.map(([name,price]) => ({name,price,restaurant:id})),
  place_food_order: async cart => ({orderId:'CS-' + Date.now().toString().slice(-5), cart}),
  track_food_order: async step => ['Slot locked','Restaurants preparing','Rider picked up all bags','Arrived at campus gate'][step]
};
