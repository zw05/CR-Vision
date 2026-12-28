// Run with node test.cjs. The simulator is independent of the browser UI.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const html = fs.readFileSync(__dirname + "/index.html","utf8");
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
assert.equal(scripts.length,2);
scripts.forEach(code=>new Function(code));
const {start,step,play,deck} = new Function(scripts[0]+";return {start,step,play,deck}")();

const waiting=start();
waiting.players.forEach(p=>p.ready=Infinity);
for(let i=0;i<900;i++)step(waiting);
assert.equal(waiting.result,"Draw");
assert.equal(waiting.players[0].elixir,10);
const hand=start();
const p=hand.players[0];
assert.throws(()=>play(hand,0,{id:7,lane:0}));
for(const id of [0,4,5,6,7]){
  p.elixir=10;
  play(hand,0,{id,lane:0});
  assert.equal(p.elixir,10-deck[id].cost);
  assert.equal(p.hand.includes(0),id===7);
}
p.elixir=0;
assert.throws(()=>play(hand,0,{id:0,lane:1}));
function match(){
  const s=start();
  while(!s.result){
    step(s);
    assert.ok(s.tick<=900);
    for(const player of s.players){
      assert.ok(player.elixir>=0 && player.elixir<=10);
      assert.equal(player.hand.length,4);
      assert.deepEqual([...player.hand,...player.queue].sort(),[0,1,2,3,4,5,6,7]);
    }
  }
  assert.ok(s.events.length>=12);
  assert.ok(s.players.some(p=>p.hp<750));
  const tick=s.tick;
  step(s);assert.equal(s.tick,tick);
  return s;
}
const s=match();
assert.deepEqual(s,match());
console.log("Passed:",s.result,s.tick/10,"seconds,",s.events.length,"plays.");
