const a = require('assert'), {share,subtotal,suggest} = require('./docs/logic');
a.equal(share(1),60); a.equal(share(3),20); a.equal(share(8),10);
a.equal(subtotal([{price:70},{price:50}]),120);
a.equal(suggest([{price:40},{price:200}],100).length,1);
console.log('tests passed');
