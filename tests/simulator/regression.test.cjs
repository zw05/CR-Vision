const test = require("node:test");
const assert = require("node:assert/strict");
const { start, step, play, decide, trace } = require("../../simulator/trace.cjs");
const reference = require("../../simulator/reference.json");

function idle() {
  const s = start();
  for (const p of s.players) p.ready = Infinity;
  return s;
}

test("two fresh matches reproduce all reference plays and both final health values", () => {
  const state = start();
  assert.deepEqual(trace(state), reference);
  const before = structuredClone(state);
  step(state);
  assert.deepEqual(state, before);
  assert.deepEqual(trace(), reference);
});

test("unaffordable, absent and invalid-lane plays leave state untouched", () => {
  const s = start();
  s.players[0].elixir = 1;
  const before = structuredClone(s);
  for (const move of [{id: 0, lane: 0}, {id: 7, lane: 0}, {id: 3, lane: 2}]) {
    assert.throws(() => play(s, 0, move), /Illegal play/);
    assert.deepEqual(s, before);
  }
});

test("a card reappears in the played slot exactly four other plays later", () => {
  const s = start(), p = s.players[0];
  for (const id of [0, 4, 5, 6, 7]) {
    p.elixir = 10;
    const next = p.queue[0];
    play(s, 0, {id, lane: 0});
    assert.deepEqual(p.hand, [next, 1, 2, 3]);
    assert.equal(p.hand.includes(0), id === 7);
  }
});

test("tick 600 regenerates normally, tick 601 doubles, then elixir caps", () => {
  const s = idle(), p = s.players[0];
  s.tick = 599;
  step(s);
  assert.ok(Math.abs(p.elixir - (5 + 1 / 28)) < 1e-10);
  step(s);
  assert.ok(Math.abs(p.elixir - (5 + 3 / 28)) < 1e-10);
  p.elixir = 9.99;
  step(s);
  assert.equal(p.elixir, 10);
});

test("two lethal attacks in one tick draw regardless of unit order", () => {
  for (const order of [[0, 1], [1, 0]]) {
    const s = idle();
    for (const side of order) {
      s.players[side].hp = 1;
      play(s, side, {id: 0, lane: side});
      s.units.at(-1).x = side ? 1 : 99;
    }
    step(s);
    assert.deepEqual(s.players.map(p => p.hp), [0, 0]);
    assert.equal(s.result, "Draw");
  }
});

test("timeout compares remaining health only after the last tick", () => {
  for (const [hp, expected] of [[750, "Draw"], [749, "Ember wins"]]) {
    const s = idle();
    s.tick = 898;
    s.players[0].hp = hp;
    step(s);
    assert.equal(s.result, "");
    step(s);
    assert.equal(s.result, expected);
  }
});

test("scripted choices are unchanged by hidden opposing hand, queue or elixir", () => {
  for (const side of [0, 1]) {
    const s = start(), other = s.players[1 - side];
    const expected = decide(s, side);
    other.elixir = 0;
    [other.hand, other.queue] = [other.queue, other.hand];
    assert.deepEqual(decide(s, side), expected);
  }
});

// Perturb the opening decks only in tests. The production demo always starts identically.
function opening(seed) {
  const s = start();
  for (const p of s.players) {
    const deck = [...p.hand, ...p.queue];
    for (let i = deck.length - 1; i > 0; i--) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const j = Math.floor(seed / 2 ** 32 * (i + 1));
      [deck[i], deck[j]] = [deck[j], deck[i]];
    }
    p.hand = deck.slice(0, 4);
    p.queue = deck.slice(4);
  }
  return s;
}

test("100 test-only deck shuffles preserve legal state and replay deterministically", t => {
  const starts = new Set(), outcomes = {}, traces = new Set();
  for (let seed = 1; seed <= 100; seed++) {
    const s = opening(seed);
    starts.add(JSON.stringify(s.players.map(p => p.hand)));
    while (!s.result && s.tick < 900) {
      step(s);
      for (const p of s.players) {
        assert.ok(p.hp >= 0 && p.hp <= 750 && p.elixir >= 0 && p.elixir <= 10);
        assert.equal(p.hand.length, 4);
        assert.equal([...p.hand, ...p.queue].sort().join(","), "0,1,2,3,4,5,6,7");
      }
    }
    assert.ok(s.result, "timeout failed for seed " + seed);
    assert.deepEqual(trace(s), trace(opening(seed)), "replay diverged for seed " + seed);
    outcomes[s.result] = (outcomes[s.result] || 0) + 1;
    traces.add(JSON.stringify(s.events));
  }
  assert.equal(starts.size, 100);
  t.diagnostic(JSON.stringify({distinctHands: starts.size, distinctTraces: traces.size, outcomes}));
});
