// Unit tests for the real page handlers with synthetic media and DOM stand-ins.
const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const page = fs.readFileSync(path.join(__dirname, "../../index.html"), "utf8");
const scripts = [...page.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join("\n");

function setup(capture,localStorage,fetch,MediaRecorder) {
  const noop = ()=>{};
  const pen = new Proxy({createLinearGradient:()=>({addColorStop:noop})}, {
    get:(o,k)=>o[k] || noop
  });
  const element = ()=>({
    value:"", style:{}, children:[], clientWidth:390, getContext:()=>pen,
    setAttribute:noop, pause:noop, load:noop, play:async()=>{}, removeAttribute:noop,
    click:noop, focus:noop, reset:noop, reportValidity:()=>true, append(...els){this.children.push(...els)},
    replaceChildren(){this.children=[]}
  });
  const nodes = Object.fromEntries([...page.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],element()]));
  const $ = id=>nodes[id];
  $("team").value="0"; $("speed").value="1";
  let next, blob;
  const env = {
    localStorage,fetch,MediaRecorder,
    document:{getElementById:$,createElement:element},
    window:{addEventListener:noop,location:{hostname:fetch?"127.0.0.1":""}},
    requestAnimationFrame:fn=>next=fn, Path2D:class {}, setTimeout:noop, confirm:()=>true,
    navigator:{mediaDevices:{getDisplayMedia:capture}},
    URL:{revokeObjectURL:noop,createObjectURL:value=>{blob=value;return "blob:fixture"}}
  };
  new Function(...Object.keys(env),scripts)(...Object.values(env));
  return {$, frame:t=>next(t), read:async()=>JSON.parse(await blob.text())};
}

test("speed, pause, player, mode change, restart and practice export",async()=>{
  const {$,frame,read}=setup();
  $("speed").value="4";
  for(let i=1;i<=5;i++)frame(i*100);
  assert.equal($("clock").textContent,"1:28");
  const draw=$("next").textContent;
  $("team").value="1";$("team").onchange();
  assert.notEqual($("next").textContent,draw);
  assert.ok($("feed").innerHTML.includes("Azure"));
  assert.ok($("history").width>0);
  $("toggle").onclick();frame(600);
  assert.equal($("status").textContent,"Paused");
  $("toggle").onclick();$("videoTab").onclick();frame(700);frame(800);frame(900);
  $("simTab").onclick();$("export").onclick();
  const log=await read();
  assert.equal(log.source,"scripted-practice-v1");
  assert.equal(log.seconds,2);
  assert.equal(log.plays.length,2);
  $("restart").onclick();assert.equal($("clock").textContent,"1:30");
});

const settled=()=>new Promise(resolve=>setImmediate(resolve));
const ok=data=>({ok:true,json:async()=>data});

test("custom decks persist locally and follow recordings without exporting preset names",async()=>{
  const data=new Map(), posts=[];
  const storage={getItem:key=>data.get(key),setItem:(key,value)=>data.set(key,value)};
  const {$,read}=setup(null,storage,async(path,request)=>{
    if(path==="/api/status")return ok({ok:true});
    posts.push([path,request.body]);
    return ok({id:"clip"});
  });
  await settled();
  $("newDeck").onclick();
  $("presetName").value="Private preset";
  const cards={"My Giant":5,Archer:2,Spirit:1,Copy:"variable",Tank:6,Rain:3,Fire:4,Freeze:4};
  Object.entries(cards).forEach(([name,cost],i)=>{
    $("deckRows").children[2*i].value=name;
    $("deckRows").children[2*i+1].value=String(cost);
  });
  const submit=()=>$("deckEditor").onsubmit({preventDefault(){}});
  $("deckRows").children[0].value="tank";
  submit();
  assert.equal(data.size,0);
  $("deckRows").children[0].value="My Giant";
  submit();
  assert.deepEqual($("cards").children.map(o=>o.value),[...Object.keys(cards),"Wait"]);
  $("file").files=[new Blob(["data"],{type:"video/mp4"})];$("file").onchange();
  $("video").currentTime=1;$("action").value="My Giant";$("mark").onclick();
  await $("copy").onclick();
  const saved=JSON.parse(posts[1][1]);
  assert.deepEqual(saved.deck,cards);
  assert.doesNotMatch(posts[1][1],/Private preset/);
  $("save").onclick();
  assert.deepEqual(await read(),saved);
  $("playerDeck").value="0";$("playerDeck").onchange();await settled();
  assert.equal(JSON.parse(posts[2][1]).deck,undefined);
  const reload=setup(null,storage).$;
  assert.equal(reload("playerDeck").children[0].textContent,"Private preset");
});

test("human plays South, waits, restarts and records only completed games",async()=>{
  const data=new Map();
  const storage={getItem:key=>data.get(key),setItem:(key,value)=>data.set(key,value)};
  const posts=[];
  const {$,frame}=setup(null,storage,async(path,request)=>{
    if(path==="/api/status")return ok({ok:true});
    posts.push([path,JSON.parse(request.body)]);
    return ok({id:"match"});
  });
  await settled();
  $("speed").value="4";
  $("team").value="1";
  $("mode").onclick();
  for(const id of ["team","spectator","speed","export"])assert.equal($(id).hidden,true);
  $("route").value="1";
  $("toggle").onclick();
  for(let i=1;i<=12;i++)frame(i*100);
  assert.doesNotMatch($("feed").innerHTML,/Azure/);
  assert.match($("feed").innerHTML,/Ember/);
  $("hand").children[0].onclick();
  frame(1300);
  assert.match($("feed").innerHTML,/Azure.*?South/);
  assert.ok($("hand").children.every(card=>card.disabled));
  $("restart").onclick();
  assert.equal(data.size,0);
  $("toggle").onclick();
  for(let i=14;i<=920;i++)frame(i*100);
  assert.equal($("status").textContent,"Ember wins");
  const matches=JSON.parse(data.get("cr-vision.matches.ember-v1"));
  assert.equal(matches.length,1);
  const [match]=matches;
  assert.deepEqual(posts,[["/api/match_results",match]]);
  assert.equal(match.botSide,"Ember");
  assert.equal(match.botVersion,"ember-v1");
  assert.equal(match.outcome,"win");
  assert.match(match.opening,/^[0-7]{8}-[0-7]{8}$/);
  const reload=setup(null,storage).$;
  reload("mode").onclick();
  assert.match(reload("stats").textContent,/100.0% wins/);
  $("mode").onclick();
  assert.equal($("spectator").hidden,false);
});

test("draws count toward the bot win rate and unreadable records are preserved",()=>{
  let record='[{"outcome":"win"},{"outcome":"draw"},{"outcome":"loss"}]';
  const {$}=setup(null,{getItem:()=>record,setItem:()=>assert.fail()});
  $("mode").onclick();
  assert.match($("stats").textContent,/33.3% wins/);
  record="invalid";
  $("restart").onclick();
  assert.match($("stats").textContent,/unavailable/);
});

test("seek, delete and export sorted markers with zero and missing elixir",async()=>{
  const {$,read}=setup();
  $("videoTab").onclick();
  $("file").files=[{name:"example.webm"}];$("file").onchange();$("video").onloadedmetadata();
  function mark(seconds,action,lane,elixir){
    $("video").currentTime=seconds;$("action").value=action;
    $("lane").value=lane;$("cost").value=elixir;$("mark").onclick();
  }
  mark(12.4,"Cannon","Center","5");
  mark(8,"Wait","Unknown","0");
  $("player").value="Opponent";
  mark(11,"Hog Rider","Left","");
  mark(15,"Mistake","Unknown","");
  $("notes").children[0].children[1].onclick();
  $("notes").children[0].children[0].onclick();
  assert.equal($("video").currentTime,11);
  $("save").onclick();
  const out=await read();
  assert.deepEqual(out,require("./recording.json"));
  $("video").onerror();assert.equal($("mark").disabled,true);
  $("file").onchange();assert.equal($("player").value,"Player");
  assert.equal($("notes").children.length,0);
});

test("capture cancellation and switching modes before or after selection",async()=>{
  let resolve,stopped=0;
  const track={stop(){stopped++}};
  const stream={getTracks:()=>[track],getVideoTracks:()=>[track]};
  const {$}=setup(()=>new Promise(done=>resolve=done));
  $("videoTab").onclick();
  const pending=$("share").onclick();
  $("simTab").onclick();$("videoTab").onclick();resolve(stream);await pending;
  assert.equal(stopped,1);
  assert.equal($("share").disabled,false);
  $("videoTab").onclick();
  const active=$("share").onclick();resolve(stream);await active;
  assert.equal($("video").srcObject,stream);
  $("simTab").onclick();
  assert.equal(stopped,2);
  assert.equal($("video").srcObject,null);
  const cancelled=setup(async()=>{throw Error("cancelled")}).$;
  cancelled("videoTab").onclick();await cancelled("share").onclick();
  assert.match(cancelled("hint").textContent,/did not start/);
});

test("copy is explicit, retries keep the ID and edits during saves serialize",async()=>{
  const posts=[];
  let finish;
  const {$}=setup(null,null,async(path,request)=>{
    if(path==="/api/status")return ok({ok:true});
    posts.push([path,request]);
    if(posts.length===2)return {ok:false,json:async()=>({error:"Full"})};
    if(posts.length===3)await new Promise(resolve=>finish=resolve);
    return ok({id:"clip"});
  });
  await settled();
  $("videoTab").onclick();
  const file=new Blob(["data"],{type:"video/mp4"});
  $("file").files=[file];$("file").onchange();
  $("video").currentTime=1.5;$("action").value="Cannon";$("mark").onclick();
  assert.equal(posts.length,0);
  await $("copy").onclick();
  assert.equal(posts[0][1].body,file);
  assert.equal(posts[0][1].headers["Content-Type"],"video/mp4");
  assert.match($("session").textContent,/Full/);
  const retry=$("copy").onclick();
  assert.equal($("open").disabled,true);
  $("notes").children[0].children[1].onclick();
  assert.equal(posts.length,3);
  finish();await retry;
  assert.deepEqual(posts.map(([url])=>url),["/api/recordings",...Array(3).fill("/api/annotations/clip")]);
  assert.ok(posts.every(([,req])=>req.headers["X-CR-Vision"]==="1" && req.method==="POST"));
  assert.equal(JSON.parse(posts[2][1].body).annotations[0].action,"Cannon");
  assert.deepEqual(JSON.parse(posts[3][1].body).annotations,[]);
  assert.match($("session").textContent,/Saved · clip/);
  assert.equal($("open").disabled,false);
});

test("watching never records, recording saves video and annotations on stop",async()=>{
  const posts=[],track={stop(){}};
  let recorded=0;
  class Recorder {
    start(){this.state="recording";recorded++}
    stop(){
      this.state="inactive";
      this.ondataavailable({data:new Blob(["frame"],{type:"video/webm"})});
      queueMicrotask(()=>this.onstop());
    }
  }
  const {$}=setup(async constraints=>{
    assert.deepEqual(constraints,{video:true,audio:false});
    return {getTracks:()=>[track],getVideoTracks:()=>[track]};
  },null,async(path,request)=>{
    if(path==="/api/status")return ok({ok:true});
    posts.push([path,request.body]);
    return ok({id:"live"});
  },Recorder);
  await settled();
  $("videoTab").onclick();
  await $("share").onclick();$("stop").onclick();
  assert.equal(recorded,0);
  $("video").currentTime=.3;
  await $("capture").onclick();
  assert.match($("session").textContent,/Recording without audio/);
  $("video").currentTime=2;$("action").value="Wait";$("mark").onclick();
  assert.equal(posts.length,0);
  $("stop").onclick();await settled();
  assert.equal(recorded,1);
  assert.deepEqual(posts.map(([url])=>url),["/api/live_sessions","/api/annotations/live"]);
  assert.equal(await posts[0][1].text(),"frame");
  const saved=JSON.parse(posts[1][1]);
  assert.equal(saved.source,"live-screen");
  assert.equal(saved.annotations[0].seconds,1.7);
  $("notes").children[0].children[0].onclick();
  assert.equal($("video").currentTime,1.7);
  $("video").currentTime=3;$("action").value="Cannon";$("mark").onclick();
  await settled();
  assert.equal(posts[2][0],"/api/annotations/live");
  assert.equal(JSON.parse(posts[2][1]).annotations[1].seconds,3);
});
