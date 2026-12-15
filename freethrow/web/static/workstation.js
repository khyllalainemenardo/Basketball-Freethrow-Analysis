"use strict";
const el=id=>document.getElementById(id);
async function api(path,body){
  const res=await fetch("/api/"+path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await res.json();
  if(!res.ok)throw Error(typeof data.detail==="string"?data.detail:"Check the entered values.");
  return data;
}
function options(id,rows){el(id).replaceChildren(...rows.map(([value,label])=>new Option(label,value)));}
function form(id,callback){el(id).onsubmit=async e=>{
  e.preventDefault();const button=e.currentTarget.querySelector("button");button.disabled=true;
  try{await callback(new FormData(el(id)));await refresh();}catch(err){el(id==="login"?"login-status":"status").textContent=err.message;}finally{button.disabled=false;}
};}
async function refresh(){
  const me=(await api("session")).user;if(!me)return;
  el("guest").hidden=true;el("guest-nav").hidden=true;el("workspace").hidden=false;el("account-nav").hidden=false;
  el("identity").textContent=me.code+" · "+me.role;
  el("workspace-analysis").hidden=el("analyse-link").hidden=me.role!=="researcher";
  el("manage").hidden=me.role!=="researcher";el("assignments").hidden=false;
  if(me.role==="researcher"){
    const db=await api("registry"), config=p=>[p.id,p.study+" v"+p.version];
    const active=db.participants.filter(p=>db.consents.filter(c=>c.participant===p.code).at(-1)?.status==="active").map(p=>[p.code,p.code]);
    el("withdrawn-runs").replaceChildren(...db.withdrawn_runs.map(r=>{
      const button=document.createElement("button");button.textContent="Delete withdrawn recording · "+r.trial+" · "+r.id;
      button.onclick=async()=>{if(!confirm("Permanently remove this run and its stored artifacts under the approved retention protocol?"))return;
        try{const res=await fetch("/api/runs/"+r.id,{method:"DELETE"});if(!res.ok)throw Error((await res.json()).detail);await refresh();}catch(e){el("status").textContent=e.message;}};
      return button;
    }));
    options("people",active);options("withdraw-code",active);
    const drafts=db.protocols.filter(p=>!p.locked).map(config);
    options("versions",drafts);el("lock-help").hidden=drafts.length>0;el("lock").querySelector("button").disabled=!drafts.length;options("locked",db.protocols.filter(p=>p.locked).map(config));
    options("study-filter",[["","All studies"],...Array.from(new Set(db.protocols.map(p=>p.study)),s=>[s,s])]);
  }
  el("task-help").textContent={
    researcher:"Open a record to annotate frames, check agreement, evaluate estimates or read a saved report.",
    annotator:"Open a record to mark the shooting-side joints and the four shot phases on plain frames. Your labels are saved under your own account; model estimates and the other annotator's labels stay hidden.",
    reviewer:"Open a record to compare the two annotators' versions, record your decision and import the reviewed reference, which is then locked.",
    coach:"Open a report to see the measurements for the trials you are permitted to view. Reports describe measurements only; they are not a diagnosis or a promise of improvement.",
  }[me.role]??"";
  const tasks=await api("tasks");el("tasks").replaceChildren(...tasks.map(t=>{const li=document.createElement("li"),a=document.createElement("a");a.href=t.url;a.textContent=t.label;li.append(a);return li;}));
  if(!tasks.length)el("tasks").textContent=me.role==="coach"?"No reports have been shared with you yet.":"No eligible records available yet.";
}
form("login",async f=>{await api("login",Object.fromEntries(f));el("login").reset();if((await api("me")).role==="researcher")location.assign("/");});
form("protocol",async f=>{const r=await api("protocols",{study:f.get("study"),description:f.get("description"),views:f.getAll("views"),fps:f.getAll("fps"),thresholds:{mediapipe:Number(f.get("mediapipe")),movenet:Number(f.get("movenet"))}});el("status").textContent="Saved configuration version "+r.version;});
form("lock",async()=>{await api("protocols/"+el("versions").value+"/lock",{});el("status").textContent="Configuration locked.";});
form("participant",async f=>{await api("participants",Object.fromEntries(f));el("status").textContent="Consent recorded.";});
form("withdraw",async()=>{if(confirm("Withdraw this participant and restrict access to the linked trial records?")){await api("participants/"+el("withdraw-code").value+"/withdraw",{});el("status").textContent="Withdrawal recorded.";}});
form("trial",async f=>{const data=Object.fromEntries(f);data.coach=data.coach||null;await api("trials",data);el("status").textContent="Trial registered.";});
el("summarize").onsubmit=async e=>{e.preventDefault();try{
  const rows=await api("summary?"+new URLSearchParams({study:el("study-filter").value,cohort:el("cohort-filter").value}));const target=el("summary-table");target.replaceChildren();
  if(!rows.length){target.textContent="No eligible evaluation reports for this selection.";return;}
  const fields=["study","cohort","model","view","fps","measure","phase","unit","participants","eligible","measured","coverage_percent","participant_mean_mae","mean_processing_s"];
  const t=document.createElement("table");const head=t.createTHead().insertRow();
  for(const key of fields){const h=document.createElement("th");h.textContent=key.replaceAll("_"," ");head.append(h);}
  for(const row of rows){const tr=t.insertRow();for(const key of fields){const v=row[key];tr.insertCell().textContent=typeof v==="number"?Number(v.toFixed(3)):v??"NA";}}target.append(t);const download=document.createElement("a");download.href="/api/summary.csv?"+new URLSearchParams({study:el("study-filter").value,cohort:el("cohort-filter").value});download.textContent="Download grouped CSV";target.append(download);
}catch(err){el("status").textContent=err.message;}};
el("logout").onclick=async()=>{await api("logout",{});location.reload();};
refresh().catch(err=>(el("workspace").hidden?el("login-status"):el("status")).textContent=err.message);
