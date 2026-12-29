// Read the trusted local practice engine, never user-supplied replay data.
const fs = require("node:fs");
const html = fs.readFileSync(__dirname + "/../index.html", "utf8");
const engine = html.match(/<script id="engine">([\s\S]*?)<\/script>/);
if (!engine) throw Error("Missing practice engine in index.html");
const { start, step, play, decide } = new Function(
  engine[1] + "\nreturn {start, step, play, decide}"
)();

function trace(state = start()) {
  for (let i = 0; i < 900 && !state.result; i++) step(state);
  if (!state.result) throw Error("Match did not terminate within 900 ticks");
  return {
    source: "scripted-practice-v1",
    seconds: state.tick / 10,
    result: state.result,
    plays: state.events,
    finalHP: Object.fromEntries(state.players.map(p => [p.name, p.hp])),
  };
}

module.exports = { start, step, play, decide, trace };
if (require.main === module) console.log(JSON.stringify(trace(), null, 2));
