/*
  ui_smoke_test.js  (OPTIONAL: needs Node.js)
  Opens the real web page in a simulated browser (jsdom), clicks every demo button and checks that the
  pipeline, the customer app, the tickets and the reset all react. 40+ checks.

  How to run (backend must be running with a fresh database):
      npm install jsdom
      python backend.py                (terminal 1)
      node ui_smoke_test.js            (terminal 2)
*/
const {JSDOM,VirtualConsole}=require("jsdom");
const errs=[];const vc=new VirtualConsole();vc.on("jsdomError",e=>errs.push("jsdomError: "+(e.detail&&e.detail.stack?e.detail.stack.split("\n")[0]:e.message)));vc.on("error",e=>errs.push("console.error: "+e));
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
class FakeChart{constructor(c,cfg){this.data=cfg.data;this.options=cfg.options;this.updates=0;FakeChart.last=this}update(){this.updates++}resize(){}}
const out=[];const ok=(n,c,d="")=>{out.push((c?"PASS  ":"FAIL  ")+n+(c||!d?"":"   -> "+d));};
(async()=>{
 const dom=await JSDOM.fromURL("http://127.0.0.1:5000/",{runScripts:"dangerously",pretendToBeVisual:true,virtualConsole:vc,beforeParse(w){w.Chart=FakeChart;w.fetch=(u,o)=>fetch(new URL(u,"http://127.0.0.1:5000").href,o);}});
 const w=dom.window,d=w.document,$=s=>d.querySelector(s),$$=s=>[...d.querySelectorAll(s)];
 const cards=()=>$$("#grid .pcard:not(.leaving)");
 const stages=i=>$$(`#pipes .pipe:nth-child(${i}) .step`).map(s=>s.dataset.state).join(",");
 const mode=i=>$(`#pipes .pipe:nth-child(${i})`).dataset.mode;
 const click=async(sel,ms=2600)=>{ $(sel).click(); await sleep(ms); };
 await sleep(2500);
 ok("page loads: store dropdown has 6 stores",$$("#storeSel option").length===6,$$("#storeSel option").length);
 ok("KPI 'stores online' = 6",$("#kStores").textContent==="6");
 ok("both rules are shown as pipelines (freezer + delivery), 4 steps each",$$("#pipes .pipe").length===2&&$$("#pipes .pipe:first-child .step").length===4);
 ok("idle at start",mode(1)==="idle"&&mode(2)==="idle"&&stages(1)==="idle,idle,idle,idle");
 ok("customer app shows 8-10 products with icons",cards().length>=8&&cards().length<=10&&cards().every(c=>c.textContent.length>5));
 ok("category chips present (All + 4)",$$("#cats button").length===5);
 ok("chart created with 6 stores + danger line (7 datasets)",FakeChart.last&&FakeChart.last.data.datasets.length===7);
 ok("storefront warning is hidden",$("#notice").classList.contains("hidden"));
 const before=cards().length, frozenBefore=cards().filter(c=>/Frozen/.test(c.textContent)).length;
 ok("store has 4 frozen items",frozenBefore===4,frozenBefore);
 await click("#btnFailure",3200);
 ok("FREEZER FAILURE: pipeline goes to 'incident' by itself",mode(1)==="incident",mode(1));
 ok("   steps: ingested done, root cause done, action done, self-healing ready (active)",stages(1)==="done,done,done,active",stages(1));
 ok("   step 2 explains the root cause",/Freezer hardware failure/.test($("#pipes .pipe:first-child .step:nth-child(2)").textContent));
 ok("   step 3 shows the ticket number chip and '4 frozen items hidden'",/MOCK-INC|INC00/.test($("#pipes .pipe:first-child .step:nth-child(3)").textContent)&&/4 frozen items hidden/.test($("#pipes .pipe:first-child").textContent));
 ok("CUSTOMER APP: frozen items disappeared",cards().length===before-4&&!cards().some(c=>/Frozen/.test(c.textContent)),cards().length);
 ok("CUSTOMER APP: maintenance banner shown with the exact text",!$("#notice").classList.contains("hidden")&&/Some frozen items are temporarily unavailable at this store due to quality maintenance\./.test($("#notice").textContent));
 ok("KPI alerts = 1 and open tickets = 1",$("#kAlerts").textContent==="1"&&$("#kTickets").textContent==="1");
 ok("ticket table has a High priority open row",/High/.test($("#tickets").textContent)&&/Open/.test($("#tickets").textContent));
 ok("complaint feed shows AI categories",$$("#feed li").length>=5&&/Spoilage/.test($("#feed").textContent));
 ok("activity timeline tells the story",/sensor jumped/.test($("#activity").textContent)&&/hidden on the customer app/.test($("#activity").textContent)&&/created/.test($("#activity").textContent));
 ok("store card for #101 shows items hidden",/4 items hidden/.test($("#storeCards").textContent));
 ok("chart received new data",FakeChart.last.updates>0&&FakeChart.last.data.datasets[0].data.some(v=>v>-10));
 ok("no duplicate ticket (still 1 row)",$$("#tickets tr").length===1);
 for(const v of ["customer","ops","split"]){ $(`#viewTabs [data-view=${v}]`).click(); await sleep(150);
   const cHidden=$("#customer").classList.contains("hidden"),oHidden=$("#ops").classList.contains("hidden");
   ok(`view '${v}': customer ${v==="ops"?"hidden":"visible"}, command center ${v==="customer"?"hidden":"visible"}`,cHidden===(v==="ops")&&oHidden===(v==="customer")); }
 await click("#btnRecover",2600);
 ok("RECOVERY: pipeline shows 'Self-healed' with all 4 steps done",mode(1)==="recovered"&&stages(1)==="done,done,done,done",mode(1)+" "+stages(1));
 ok("   frozen items are back in the customer app",cards().length===before&&cards().filter(c=>/Frozen/.test(c.textContent)).length===4,cards().length);
 ok("   banner is gone, ticket is Resolved, alerts 0",$("#notice").classList.contains("hidden")&&/Resolved/.test($("#tickets").textContent)&&$("#kAlerts").textContent==="0");
 await click("#btnSpike",1800);
 ok("SENSOR SPIKE ONLY: no ticket yet, pipeline 'building'",mode(1)==="building",mode(1));
 for(const t of ["ice cream poori pighal gayi","kulfi paani ban gayi bhaiya","frozen momos geele aur kharab the"]){
   $("#complaintText").value=t; $("#btnSend").click(); await sleep(1300);
   if(t.startsWith("ice"))ok("typed complaint 1: AI result card shown",!$("#sendResult").classList.contains("hidden")&&/Spoilage/.test($("#sendResult").textContent));
   if(t.startsWith("kulfi"))ok("   after 2 complaints: still no ticket",mode(1)==="building"&&cards().length===before,mode(1));
 }
 await sleep(2200);
 ok("TYPED 3rd spoilage complaint triggers the rule instantly (ticket + items hidden)",mode(1)==="incident"&&cards().length===before-4,mode(1)+" "+cards().length);
 await click("#btnRecover",2500);
 ok("recovered again",mode(1)==="recovered"&&cards().length===before);
 await click("#btnDelay",3200);
 ok("RIDER DELAY: delivery pipeline becomes 'incident' (Medium), frozen items NOT hidden",mode(2)==="incident"&&/Medium/.test($("#pipes .pipe:nth-child(2)").textContent)&&cards().length===before&&$("#notice").classList.contains("hidden"),mode(2));
 await click("#btnClear",2500);
 ok("clear delay -> self-healed",mode(2)==="recovered",mode(2));
 $("#storeSel").value="104";$("#storeSel").dispatchEvent(new w.Event("change"));await sleep(1800);
 ok("select store #104 Koramangala: customer app + pipeline switch",/#104 Koramangala, Bengaluru/.test($("#custStore").textContent)&&mode(1)==="idle"&&cards().length>=8,$("#custStore").textContent);
 await click("#btnFailure",3200);
 ok("failure at store #104 works independently",mode(1)==="incident"&&$$("#storeCards button")[3].textContent.includes("items hidden"));
 $("#storeSel").value="101";$("#storeSel").dispatchEvent(new w.Event("change"));await sleep(1800);
 ok("store #101 is unaffected by #104's failure",cards().length===before&&$("#notice").classList.contains("hidden"));
 await click("#btnReset",2600);
 ok("RESET: no tickets, no alerts, nothing hidden",$$("#tickets tr").length===0&&$("#kAlerts").textContent==="0"&&!$$("#storeCards button").some(b=>b.textContent.includes("items hidden")));
 ok("RESET: pipelines idle again",mode(1)==="idle"&&mode(2)==="idle");
 ok("no JavaScript errors",errs.length===0,errs.slice(0,3).join(" | "));
 console.log(out.join("\n"));console.log("\n"+out.filter(l=>l.startsWith("PASS")).length+" of "+out.length+" UI checks passed");
 process.exit(out.some(l=>l.startsWith("FAIL"))?1:0);
})().catch(e=>{console.log("CRASH",e);process.exit(2)});
