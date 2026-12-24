import React, {useEffect, useMemo, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Activity, Flame, GitCompareArrows, ChartNoAxesCombined, BrainCircuit, Database, Play, Pause, RotateCcw, Wind, Thermometer, Droplets, Trees, MapPin, Radio, Shield, Clock3, ChevronDown, Download, AlertTriangle, Crosshair, Layers3, Zap, Menu, ClipboardList, Upload, Trash2} from 'lucide-react';
import {AreaChart, Area, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, LineChart, Line} from 'recharts';
import './style.css';
import './theme.css';
import firelineMark from '../no fire.jpg';
import {CloudLocalUpdates} from './cloudUpdates.jsx';
import {supabase, supabaseConfigured} from './supabase.js';

const N=64;
const nav=[['live','Live simulation',Activity],['compare','Compare',GitCompareArrows],['results','Results',ChartNoAxesCombined],['risk','Risk & model',BrainCircuit],['quality','Data quality',Database],['updates','Local updates',ClipboardList]];
const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(b,v));
const SCEN={'Steady wind':'steady','Wind shift':'wind_shift','High wind':'high_wind','Two ignitions':'two_ignite'};
function useApi(url){const [st,set]=useState({});useEffect(()=>{const c=new AbortController();set({});fetch(url,{signal:c.signal}).then(r=>{if(!r.ok)throw new Error(`API error ${r.status}`);return r.json()}).then(data=>set({data})).catch(e=>{if(e.name!=='AbortError')set({error:e.message})});return()=>c.abort()},[url]);return st}
const toGrid=f=>Array.from({length:N},(_,r)=>Array.from({length:N},(_,c)=>+f[r*N+c]));
const area=f=>{let n=0;for(const v of f)if(v==='1'||v==='2')n++;return n};
const at=(a,i)=>a[Math.min(i,a.length-1)];
const fmt=(n,d=1)=>Number(n).toFixed(d);
function App(){
 const [tab,setTab]=useState('live'),[scenario,setScenario]=useState('Steady wind'),[seed,setSeed]=useState(101),[strategy,setStrategy]=useState('Optimised'),[step,setRawStep]=useState(0),[playing,setPlaying]=useState(false),[riskOverlay,setRiskOverlay]=useState(true),[trails,setTrails]=useState(true),[unitCount,setUnitCount]=useState(5),[speed,setSpeed]=useState(1),[riskLayer,setRiskLayer]=useState('Vulnerability');
 const [dataset,setDataset]=useState(''),[files,setFiles]=useState({}),[upMsg,setUpMsg]=useState('');
 const sim=useApi(`/api/simulate?dataset=${dataset}&scenario=${SCEN[scenario]}&seed=${seed}&units=${unitCount}`),res=useApi('/api/results'),mdl=useApi(`/api/model?dataset=${dataset}`),qual=useApi(`/api/quality?dataset=${dataset}`);
 const upload=async()=>{setUpMsg('Checking files…');try{const r=await fetch('/api/upload',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({terrain:await files.terrain.text(),weather:await files.weather.text()})}),j=await r.json();if(!r.ok)throw new Error(typeof j.detail==='string'?j.detail:'Upload failed');setDataset(j.dataset);setUpMsg('Using your uploaded data')}catch(e){setUpMsg(e.message)}};
 const setStep=setRawStep,d=sim.data,key=strategy.toLowerCase();
 const frames=d?d.runs[key].frames:['0'.repeat(N*N)];
 const STEPS=d?Math.max(d.runs.baseline.frames.length,d.runs.optimised.frames.length):1;
 useEffect(()=>{setRawStep(0);setPlaying(false)},[scenario,seed,unitCount,dataset]);
 useEffect(()=>{if(!playing)return;const id=setInterval(()=>setRawStep(s=>Math.min(s+1,STEPS-1)),Math.max(90,650/speed));return()=>clearInterval(id)},[playing,speed,STEPS]);
 useEffect(()=>{if(step>=STEPS-1)setPlaying(false)},[step,STEPS]);
 const zero=useMemo(()=>toGrid('0'.repeat(N*N)),[]);
 const grid=useMemo(()=>toGrid(at(frames,step)),[frames,step]);
 const data={fuel:d?d.fuel:zero,risk:d?d.risk_prior:zero};
 const burning=grid.flat().filter(v=>v===1).length,hectares=area(at(frames,step));
 const weather=d?at(d.weather,step):null;
 const clock=`${String(Math.floor(step/6)).padStart(2,'0')}:${String((step%6)*10).padStart(2,'0')}`;
 const metrics=d?Array.from({length:STEPS},(_,i)=>({t:i*10,baseline:area(at(d.runs.baseline.frames,i)),optimised:area(at(d.runs.optimised.frames,i))})):[];
 const selectedUnits=d?d.runs[key].paths.map((p,i)=>({id:`UNIT-${i+1}`,r:at(p,step)[0],c:at(p,step)[1],path:p.slice(0,step+1)})):[];
 const layer=riskLayer==='Vulnerability'?data.risk:riskLayer==='Ignition probability'?(mdl.data?.ignition_probability||zero):(d?d.burn_probability:zero);
 const heatValue=(r,c)=>layer[r][c];
 const top=[];layer.flatMap((row,r)=>row.map((p,c)=>[r,c,p])).sort((a,b)=>b[2]-a[2]).forEach(x=>{if(top.length<5&&!top.some(y=>Math.abs(y[0]-x[0])<8&&Math.abs(y[1]-x[1])<8))top.push(x)});
 const stat=(m,st)=>res.data?.summary.find(x=>x.scenario===SCEN[scenario]&&x.metric===m&&x.strategy===st)?.mean;
 const METRICS=[['burned_ha','Burned area','ha',1],['containment_min','Containment time','min',1],['resources','Resource actions','actions',1],['travel_m','Travel distance','km',1000]];
 const bars=METRICS.map(([m,label,unit,div])=>({metric:label,unit,baseline:+(stat(m,'baseline')/div||0).toFixed(1),optimised:+(stat(m,'optimised')/div||0).toFixed(1)}));
 const wil=res.data?.wilcoxon.find(x=>x.scenario===SCEN[scenario]);
 const downloadCSV=()=>{const rows=['scenario,metric,unit,baseline_mean,optimised_mean',...bars.map(b=>[SCEN[scenario],b.metric,b.unit,b.baseline,b.optimised].join(','))];const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));a.download='fireline-results.csv';a.click();URL.revokeObjectURL(a.href)};
 const apiError=sim.error||res.error||mdl.error||qual.error;
 return <div className="app-shell">
  <aside className="sidebar"><div className="brand"><img src={firelineMark} alt="" className="brand-symbol"/><div><div className="brand-name">FIRELINE</div><div className="brand-sub">MISSION CONTROL</div></div></div>
   <div className="side-label">WORKSPACE</div><nav>{nav.map(([id,label,Icon],i)=><button key={id} className={`nav-item ${tab===id?'active':''}`} onClick={()=>setTab(id)}><Icon size={17}/><span>{label}</span>{id==='live'&&<i className="live-dot"/>}</button>)}</nav>
   <div className="side-divider"/><div className="side-label">SIMULATION CONFIG</div>
   <label className="field-label">Scenario</label><div className="select-wrap"><select value={scenario} onChange={e=>{setScenario(e.target.value);setStep(0)}}><option>Steady wind</option><option>Wind shift</option><option>High wind</option><option>Two ignitions</option></select><ChevronDown size={14}/></div>
   <label className="field-label">Random seed</label><div className="seed-row"><button onClick={()=>setSeed(s=>Math.max(1,s-1))}>−</button><span>{seed}</span><button onClick={()=>setSeed(s=>s+1)}>+</button></div>
   <label className="field-label">Strategy</label><div className="segmented"><button className={strategy==='Baseline'?'chosen':''} onClick={()=>setStrategy('Baseline')}>Baseline</button><button className={strategy==='Optimised'?'chosen':''} onClick={()=>setStrategy('Optimised')}>Optimised</button></div>
   <label className="field-label">Upload your data</label>{['terrain','weather'].map(k=><label key={k} style={{display:'block',fontSize:11,marginBottom:6}}>{k}.csv <a href={`/api/template/${k}`} download={`${k}.csv`}>(sample)</a><input type="file" accept=".csv" style={{width:'100%'}} onChange={e=>setFiles(f=>({...f,[k]:e.target.files[0]}))}/></label>)}<button className="outline-btn" disabled={!files.terrain||!files.weather} onClick={upload}>Run with my data</button>{dataset&&<button className="outline-btn" onClick={()=>{setDataset('');setUpMsg('')}}>Use project data</button>}<p role="status" style={{fontSize:11}}>{upMsg}</p>
   <label className="field-label">Firefighting units <b>{unitCount}</b></label><input type="range" min="1" max="5" value={unitCount} onChange={e=>setUnitCount(+e.target.value)}/>
   <label className="field-label">Playback speed</label><div className="select-wrap"><select value={speed} onChange={e=>setSpeed(+e.target.value)}><option value="0.5">0.5×</option><option value="1">1× normal</option><option value="2">2×</option><option value="4">4×</option></select><ChevronDown size={14}/></div>
   <div className="toggle-row"><span>Risk overlay</span><button className={`toggle ${riskOverlay?'on':''}`} onClick={()=>setRiskOverlay(v=>!v)}><i/></button></div><div className="toggle-row"><span>Unit trails</span><button className={`toggle ${trails?'on':''}`} onClick={()=>setTrails(v=>!v)}><i/></button></div>
   <div className="sidebar-foot"><span className="connection-dot"/> PYTHON BACKEND <span className="offline">{sim.error?'ERROR':d?'CONNECTED':'LOADING'}</span></div>
  </aside>
  <main className="main"><header className="topbar"><div className="crumb"><span>FIRELINE</span><b>/</b>{nav.find(x=>x[0]===tab)?.[1]}</div><div className="top-right"><span className="system-state"><i/> {tab==='updates'?(supabaseConfigured?'SHARED REPORTING':'DEVICE-ONLY REPORTING'):(sim.error?'API UNREACHABLE':d?'SIMULATOR READY':'SIMULATING…')}</span><span className="top-date">{new Date().toLocaleDateString('en-GB',{day:'2-digit',month:'short',year:'numeric'}).toUpperCase()}</span><div className="avatar">FD</div></div></header>
  <div className="content"><div className="page-heading"><div><div className="eyebrow">MISSION 01 <span>•</span> FOREST FIELD OPERATIONS</div><h1>{tab==='live'?'Live simulation':tab==='compare'?'Strategy comparison':tab==='results'?'Performance results':tab==='risk'?'Risk & model intelligence':tab==='updates'?'Local field updates':'Data quality'}</h1><p>{tab==='live'?'Monitor fire progression, environmental conditions and response unit deployment.':tab==='updates'?'Record observations from forest officers when the central update point is unavailable.':'Wildfire containment intelligence and simulation analytics.'}</p></div><div className="heading-actions"><span className="pill green"><i/> {tab==='updates'?(supabaseConfigured?'SHARED REPORTING CONFIGURED':'DEVICE-ONLY STORAGE'):'SYSTEM OPERATIONAL'}</span>{tab!=='updates'&&<button className="icon-button" title="Reset simulation" onClick={()=>{setStep(0);setPlaying(false)}}><RotateCcw size={16}/></button>}</div></div>
   {apiError&&tab!=='updates'&&<div className="local-error" role="alert">{apiError}. Check that the Python API is running on port 8000.</div>}
   {tab==='live'&&<>
    <div className="metric-grid"><Metric label="BURNING CELLS" value={burning.toLocaleString()} unit="cells" icon={Flame} tone="orange"/><Metric label="TOTAL BURNT" value={hectares.toLocaleString()} unit="hectares" icon={Trees} tone="red"/><Metric label="ACTIVE UNITS" value={selectedUnits.length} unit="deployed" icon={Shield} tone="blue"/><Metric label="SIMULATION TIME" value={clock} unit={`step ${step+1} / ${STEPS}`} icon={Clock3} tone="green"/></div>
    <div className="live-layout"><section className="panel map-panel"><div className="panel-head"><div><h2>Fire progression map</h2><p>64 × 64 spatial grid <span className="tiny-dot"/> 100 m per cell</p></div><span className="live-tag"><i/> SIMULATION</span></div><div className="map-toolbar"><div className="map-coord"><Crosshair size={13}/> GRID COORDINATES <b>0—63 / 0—63</b></div><div className="map-tools"><span><Layers3 size={13}/> TERRAIN + FIRE</span><span>STEP {String(step).padStart(2,'0')}</span></div></div><div className="grid-wrap"><div className="axis-y">{[0,8,16,24,32,40,48,56,63].map(v=><span key={v}>{v}</span>)}</div><div className="fire-grid" role="img" aria-label="64 by 64 wildfire simulation grid">{grid.map((row,r)=>row.map((v,c)=>{let color=v===1?'#ff642e':v===2?'#343d43':v===3?'#397fba':(data.fuel[r][c]>.65?'#315b42':'#244a38');let risk=data.risk[r][c];return <div key={`${r}-${c}`} title={`Cell ${r},${c} · ${v===0?'Unburnt':v===1?'Burning':v===2?'Burnt':'Suppressed'} · Risk ${Math.round(risk*100)}%`} style={{background:color,opacity:riskOverlay&&v===0?.72+risk*.28:1,boxShadow:riskOverlay&&v===0&&risk>.78?'inset 0 0 0 1px rgba(255,160,40,.7)':undefined}}/>}))}
    {trails&&selectedUnits.flatMap(u=>u.path.map((q,k)=><i key={u.id+'t'+k} style={{position:'absolute',width:3,height:3,borderRadius:3,background:'#f4d36c',opacity:.5,left:`${(q[1]+.5)/64*100}%`,top:`${(q[0]+.5)/64*100}%`}}/>))}{selectedUnits.map((u,i)=><div key={u.id} className="unit-pin" style={{left:`${(u.c+.5)/64*100}%`,top:`${(u.r+.5)/64*100}%`}} title={u.id}><span>+</span></div>)}</div></div><div className="map-legend"><LegendDot color="#315b42" label="Unburnt / fuel"/><LegendDot color="#ff642e" label="Burning"/><LegendDot color="#343d43" label="Burnt"/><LegendDot color="#397fba" label="Suppressed"/><LegendDot color="#f4d36c" label="Response unit"/></div><div className="timeline"><div className="timeline-actions"><button className="play-button" onClick={()=>setPlaying(v=>!v)}>{playing?<Pause size={15}/>:<Play size={15} fill="currentColor"/>}{playing?'Pause':'Play'}</button><span>SIMULATION TIMELINE</span><b>{clock} <small>/ 10 min steps</small></b></div><input type="range" min="0" max={STEPS-1} value={step} onChange={e=>{setStep(+e.target.value);setPlaying(false)}}/><div className="timeline-ticks"><span>00:00</span><span>{Math.floor((STEPS-1)/6)}h {((STEPS-1)%6)*10}m</span></div></div></section>
    <section className="right-stack"><div className="panel weather-panel"><div className="panel-head"><div><h2>Environmental conditions</h2><p>Current simulation inputs</p></div><Wind size={18} className="head-icon"/></div><div className="weather-grid"><Weather icon={Wind} label="WIND SPEED" value={weather?fmt(weather.wind_speed):'–'} unit="m/s"/><Weather icon={Wind} label="WIND FROM" value={weather?fmt(weather.wind_dir,0):'–'} unit="degrees"/><Weather icon={Thermometer} label="TEMPERATURE" value={weather?fmt(weather.temp_c):'–'} unit="°C"/><Weather icon={Droplets} label="HUMIDITY" value={weather?fmt(weather.humidity_pct,0):'–'} unit="%"/></div></div>
    <div className="panel units-panel"><div className="panel-head"><div><h2>Response units</h2><p>Position and deployment status</p></div><span className="count-badge">{selectedUnits.length} ACTIVE</span></div>{selectedUnits.map((u,i)=><div className="unit-row" key={u.id}><div className="unit-icon">F</div><div className="unit-info"><b>{u.id}</b><span>Ground crew · Grid {u.r},{u.c}</span></div><span className="status-chip">DEPLOYED</span></div>)}</div>
    <div className="panel alert-panel"><div className="alert-icon"><AlertTriangle size={16}/></div><div><b>Threat assessment</b><p>{burning>0?`${burning} active burning cells detected. Risk overlay highlights vulnerable fuel zones.`:'No active fire detected in current step.'}</p></div></div></section></div>
   </>}
   {tab==='compare'&&<><div className="compare-banner"><div><b>CONTROLLED SCENARIO COMPARISON</b><p>Same random seed · Same ignition conditions · Different response strategy</p></div><span className="seed-pill">SEED #{seed}</span></div><div className="compare-grid"><CompareMap title="Baseline strategy" subtitle="Nearest-flame response" grid={toGrid(d?at(d.runs.baseline.frames,step):frames[0])} variant="base"/><CompareMap title="Optimised strategy" subtitle="Risk-weighted deployment" grid={toGrid(d?at(d.runs.optimised.frames,step):frames[0])} variant="opt"/></div><div className="panel chart-panel"><div className="panel-head"><div><h2>Burned area over time</h2><p>Baseline vs optimised · this seed · drag the timeline on Live simulation to move the maps</p></div><span className="unit-label">AREA (HECTARES)</span></div><ChartLines data={metrics}/></div></>}
   {tab==='results'&&<>{dataset&&<div className="local-error" role="status">These are the saved project results, not your uploaded data. Use the Compare screen for your data.</div>}<div className="results-top">{bars.map(b=><div className="panel result-highlight" key={b.metric}><span>{b.metric.toUpperCase()} (OPTIMISED)</span><strong>{b.optimised} <small>{b.unit}</small></strong><em>Baseline: {b.baseline} {b.unit}</em></div>)}</div><div className="panel chart-panel"><div className="panel-head"><div><h2>Mean results · {scenario}</h2><p>From results/summary.csv{wil?` · ${wil.n_pairs} paired seeds · burned-area p = ${wil.p_value==null?'n/a':(+wil.p_value).toFixed(3)}`:''}</p></div><button className="outline-btn" onClick={downloadCSV}><Download size={14}/> Export CSV</button></div>{bars.map(b=><div key={b.metric}><p>{b.metric} ({b.unit})</p><ResponsiveContainer width="100%" height={90}><BarChart layout="vertical" data={[b]}><XAxis type="number" hide/><YAxis type="category" dataKey="metric" hide/><Tooltip/><Bar dataKey="baseline" fill="#65737c"/><Bar dataKey="optimised" fill="#e96b36"/></BarChart></ResponsiveContainer></div>)}</div></>}
   {tab==='risk'&&<><div className="risk-tabs">{['Vulnerability','Ignition probability','Burn probability'].map(x=><button className={riskLayer===x?'selected':''} onClick={()=>setRiskLayer(x)} key={x}>{x}</button>)}</div><div className="risk-layout"><div className="panel risk-map-panel"><div className="panel-head"><div><h2>{riskLayer} map</h2><p>64 × 64 predicted spatial distribution</p></div><span className="ai-tag"><BrainCircuit size={13}/> AI OUTPUT</span></div><div className="risk-map"><div className="risk-grid">{Array.from({length:N},(_,r)=>Array.from({length:N},(_,c)=><div key={`${r}-${c}`} style={{background:`hsl(${Math.round(120-heatValue(r,c)*120)}, ${Math.round(52+heatValue(r,c)*20)}%, ${Math.round(25+heatValue(r,c)*14)}%)`}} title={`Cell ${r}, ${c}: ${Math.round(heatValue(r,c)*100)}%`}/>))}</div></div><div className="risk-scale"><span>LOW 0%</span><div/><span>HIGH 100%</span></div><div className="risk-stats"><div><span>HIGH-RISK CELLS</span><b>{data.risk.flat().filter(v=>v>.75).length.toLocaleString()}</b></div><div><span>MEAN RISK SCORE</span><b>{fmt(data.risk.flat().reduce((a,b)=>a+b,0)/4096*100,1)}%</b></div><div><span>GRID RESOLUTION</span><b>100 m</b></div></div></div><div className="risk-side"><div className="panel"><div className="panel-head"><div><h2>Priority regions</h2><p>Highest predicted vulnerability</p></div></div>{top.map(([r,c,p],i)=><div className="priority-row" key={i}><span className="priority-rank">0{i+1}</span><div><b>Region {String.fromCharCode(65+i)}</b><small>Grid {r}, {c}</small></div><strong>{Math.round(p*100)}%</strong></div>)}</div><div className="panel feature-panel"><div className="panel-head"><div><h2>Feature importance</h2><p>Random forest trained on synthetic labels</p></div></div>{(mdl.data?.importance||[]).map(([name,val])=><div className="feature-row" key={name}><div><span>{name}</span><b>{val}%</b></div><div className="bar-track"><i style={{width:`${val}%`}}/></div></div>)}</div></div></div><div className="panel model-note"><BrainCircuit size={18}/><div><b>Model status</b><p>Burn probability is a Monte Carlo forecast from the fire simulator. The ignition classifier is trained on synthetic data, not observed wildfires.</p></div></div></>}
   {tab==='quality'&&qual.data&&<><div className="quality-summary"><Metric label="GRID CELLS" value="4,096" unit="64 × 64" icon={Layers3} tone="blue"/><Metric label="GRID VARIABLES" value={qual.data.grid.length} unit="arrays" icon={Database} tone="green"/><Metric label="WEATHER RECORDS" value={qual.data.weather_rows} unit="10-min intervals" icon={Wind} tone="orange"/><Metric label="DATA SOURCE" value={qual.data.source.toUpperCase()} unit="processed files" icon={Radio} tone="blue"/></div>{[['Environmental grid data',qual.data.grid],['Weather data',qual.data.weather]].map(([title,rows])=><div className="panel quality-table" key={title}><div className="panel-head"><div><h2>{title}</h2></div></div><table><thead><tr><th>FIELD</th><th>MIN</th><th>MAX</th><th>MISSING</th></tr></thead><tbody>{rows.map(x=><tr key={x.name}><td><b>{x.name}</b></td><td>{fmt(x.min,2)}</td><td>{fmt(x.max,2)}</td><td>{x.missing}</td></tr>)}</tbody></table></div>)}</>}
   {tab==='updates'&&<LocalUpdates/>}
   <footer><span>FIRELINE</span><span>64 × 64 GRID <b>·</b> 10-MINUTE TIME STEP <b>·</b> LOCAL MODE</span></footer>
   </div>
  </main>
 </div>
}
const LOCAL_UPDATES_KEY='fireline.local-updates.v1';
function isStoredReport(item){
 return item&&typeof item.id==='string'&&typeof item.officer==='string'&&typeof item.location==='string'&&typeof item.type==='string'&&typeof item.status==='string'&&typeof item.priority==='string'&&typeof item.details==='string'&&typeof item.createdAt==='string'&&!Number.isNaN(Date.parse(item.createdAt));
}
function LocalUpdates(){
 return supabaseConfigured?<CloudLocalUpdates client={supabase}/>:<DeviceLocalUpdates/>;
}
function DeviceLocalUpdates(){
 const [updates,setUpdates]=useState([]),[loaded,setLoaded]=useState(false),[storageError,setStorageError]=useState(''),[formError,setFormError]=useState(''),[transferError,setTransferError]=useState(''),[savedNotice,setSavedNotice]=useState('');
 const [form,setForm]=useState({officer:'',location:'',type:'Fire activity',status:'Active fire',priority:'Routine',details:''});
 useEffect(()=>{
  try{
   const saved=window.localStorage.getItem(LOCAL_UPDATES_KEY);
   if(saved){
    const parsed=JSON.parse(saved);
    if(!Array.isArray(parsed)||parsed.some(item=>!isStoredReport(item)))throw new Error('Stored report data is invalid.');
    setUpdates(parsed);
   }
  }catch(error){
   console.error('Unable to load local field reports.',error);
   setStorageError('Saved reports could not be read from this device. Browser storage may be unavailable or the saved data may be damaged.');
  }finally{setLoaded(true);}
 },[]);
 const persistUpdates=next=>{
  try{
   window.localStorage.setItem(LOCAL_UPDATES_KEY,JSON.stringify(next));
   setUpdates(next);
   setStorageError('');
   return true;
  }catch(error){
   console.error('Unable to save local field report.',error);
   setStorageError('This browser could not save the report. Check that local storage is available and try again.');
   return false;
  }
 };
 const updateField=event=>setForm(current=>({...current,[event.target.name]:event.target.value}));
 const submitReport=event=>{
  event.preventDefault();
  const officer=form.officer.trim(),location=form.location.trim(),details=form.details.trim();
  if(!officer||!location||!details){setFormError('Add the officer name, location and a short situation report.');return;}
  setFormError('');
  const report={id:`${Date.now()}-${Math.random().toString(36).slice(2,8)}`,officer,location,type:form.type,status:form.status,priority:form.priority,details,createdAt:new Date().toISOString()};
  if(persistUpdates([report,...updates])){
   setForm(current=>({...current,details:''}));
   setSavedNotice('Report saved on this device.');
   setTransferError('');
  }
 };
 const deleteReport=id=>{
  if(!window.confirm('Delete this report from this device?'))return;
  if(persistUpdates(updates.filter(report=>report.id!==id)))setSavedNotice('Report removed from this device.');
 };
 const exportReports=()=>{
  const payload={format:'fireline-local-updates-v1',exportedAt:new Date().toISOString(),reports:updates};
  const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));
  const link=document.createElement('a');
  link.href=url;
  link.download=`fireline-local-updates-${new Date().toISOString().slice(0,10)}.json`;
  link.click();
  window.setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
 const importReports=async event=>{
  const input=event.currentTarget,file=input.files&&input.files[0];
  if(!file)return;
  try{
   const payload=JSON.parse(await file.text());
   if(!payload||payload.format!=='fireline-local-updates-v1'||!Array.isArray(payload.reports)||payload.reports.some(report=>!isStoredReport(report)))throw new Error('The selected file is not a valid Fireline local-update export.');
   const mergedById=new Map(updates.map(report=>[report.id,report]));
   let added=0;
   payload.reports.forEach(report=>{if(!mergedById.has(report.id))added+=1;mergedById.set(report.id,report);});
   const merged=[...mergedById.values()].sort((first,second)=>Date.parse(second.createdAt)-Date.parse(first.createdAt));
   if(persistUpdates(merged)){
    setTransferError('');
    setSavedNotice(`${added} new ${added===1?'report':'reports'} imported; matching report IDs were merged.`);
   }
  }catch(error){
   console.error('Unable to import local field reports.',error);
   setTransferError('Could not import that file. Choose a valid Fireline local-updates JSON export.');
  }finally{input.value='';}
 };
 return <section className="local-updates">
  <div className="local-update-notice"><div className="local-update-notice-icon"><Upload size={18}/></div><div><b>Capture local reports during a control-centre outage</b><p>Reports are saved only in this browser and are not sent automatically. Import or export JSON to transfer them manually. To share reports across officers and devices, configure Supabase by following the setup steps in README.md.</p></div><span className="local-only-badge">DEVICE ONLY</span></div>
  {storageError&&<div className="local-error" role="alert">{storageError}</div>}
  {transferError&&<div className="local-error" role="alert">{transferError}</div>}
  {savedNotice&&!storageError&&<div className="local-success" role="status">{savedNotice}</div>}
  <div className="local-update-layout">
   <form className="panel local-update-form" onSubmit={submitReport}>
    <div><h2>Submit a field update</h2><p>Record what officers are seeing at the incident location.</p></div>
    <div className="local-form-grid">
     <label>Officer name<input name="officer" value={form.officer} onChange={updateField} placeholder="Name of reporting officer" required disabled={!loaded||!!storageError}/></label>
     <label>Location<input name="location" value={form.location} onChange={updateField} placeholder="Forest range, beat or nearby landmark" required disabled={!loaded||!!storageError}/></label>
     <label>Update type<select name="type" value={form.type} onChange={updateField} disabled={!loaded||!!storageError}>{['Fire activity','Smoke sighting','Access or hazard','Resource request','Patrol observation','Other'].map(option=><option key={option}>{option}</option>)}</select></label>
     <label>Situation<select name="status" value={form.status} onChange={updateField} disabled={!loaded||!!storageError}>{['Active fire','Smoke observed','Contained','No active fire','Needs assessment'].map(option=><option key={option}>{option}</option>)}</select></label>
     <label>Priority<select name="priority" value={form.priority} onChange={updateField} disabled={!loaded||!!storageError}>{['Routine','Priority','Urgent'].map(option=><option key={option}>{option}</option>)}</select></label>
     <label className="local-details">Situation details<textarea name="details" value={form.details} onChange={updateField} placeholder="Describe the current conditions, direction of spread, nearby risks or assistance needed." rows="4" required disabled={!loaded||!!storageError}/></label>
    </div>
    {formError&&<div className="local-error" role="alert">{formError}</div>}
    <div className="local-form-actions"><span>Time is recorded automatically when submitted.</span><button className="local-submit" type="submit" disabled={!loaded||!!storageError}><ClipboardList size={16}/> Save field report</button></div>
   </form>
   <section className="panel local-report-panel">
    <div className="local-report-header"><div><h2>Reports on this device</h2><p>{updates.length} {updates.length===1?'report':'reports'} saved locally</p></div><div className="local-transfer-actions"><label className="local-import"><Upload size={14}/> Import<input type="file" accept=".json,application/json" onChange={importReports} disabled={!loaded||!!storageError}/></label><button className="local-export" type="button" onClick={exportReports} disabled={!updates.length}><Download size={15}/> Export</button></div></div>
    {!loaded?<p className="local-empty">Loading reports from this device…</p>:updates.length===0?<div className="local-empty"><ClipboardList size={24}/><b>No field reports saved yet</b><span>Submitted reports will appear here and remain on this device.</span></div>:<div className="local-report-list">{updates.map(report=><article className="local-report" key={report.id}><div className="local-report-header"><div><h3>{report.location}</h3><p>{report.type} · {new Date(report.createdAt).toLocaleString()}</p></div><span className={`local-priority ${report.priority.toLowerCase()}`}>{report.priority}</span></div><div className="local-report-meta"><span>{report.officer}</span><b>{report.status}</b></div><p className="local-report-details">{report.details}</p><button className="local-delete" type="button" onClick={()=>deleteReport(report.id)}><Trash2 size={13}/> Remove from device</button></article>)}</div>}
   </section>
  </div>
 </section>;
}
function Metric({label,value,unit,icon:Icon,tone}){return <div className="metric-card"><div className={`metric-icon ${tone}`}><Icon size={17}/></div><div><span>{label}</span><strong>{value}</strong><small>{unit}</small></div></div>}
function LegendDot({color,label}){return <span className="legend-item"><i style={{background:color}}/>{label}</span>}
function Weather({icon:Icon,label,value,unit}){return <div className="weather-item"><div><Icon size={15}/><span>{label}</span></div><b>{value}<small> {unit}</small></b></div>}
function CompareMap({title,subtitle,grid,variant}){return <div className="panel compare-map"><div className="panel-head"><div><h2>{title}</h2><p>{subtitle}</p></div><span className={variant==='base'?'base-tag':'opt-tag'}>{variant==='base'?'BASELINE':'OPTIMISED'}</span></div><div className="mini-grid">{grid.map((row,r)=>row.map((v,c)=><i key={`${r}-${c}`} style={{background:v===1?'#ff642e':v===2?'#343d43':'#315b42'}}/>))}</div><div className="mini-foot"><span>UNBURNT <b>GREEN</b></span><span>ACTIVE FIRE <b>ORANGE</b></span></div></div>}
function ChartLines({data}){return <ResponsiveContainer width="100%" height={250}><AreaChart data={data} margin={{top:12,right:18,left:0,bottom:4}}><defs><linearGradient id="baseFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#89969e" stopOpacity={.22}/><stop offset="100%" stopColor="#89969e" stopOpacity={0}/></linearGradient><linearGradient id="optFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#ed773f" stopOpacity={.2}/><stop offset="100%" stopColor="#ed773f" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#26333d" strokeDasharray="3 3"/><XAxis dataKey="t" stroke="#87939b" tick={{fontSize:11}} label={{value:'Time (minutes)',position:'insideBottom',offset:-2,fill:'#87939b',fontSize:11}}/><YAxis stroke="#87939b" tick={{fontSize:11}}/><Tooltip contentStyle={{background:'#121c24',border:'1px solid #2b3943',borderRadius:8}}/><Legend/><Area type="monotone" dataKey="baseline" name="Baseline" stroke="#87949c" fill="url(#baseFill)" strokeWidth={2}/><Area type="monotone" dataKey="optimised" name="Optimised" stroke="#ed773f" fill="url(#optFill)" strokeWidth={2}/></AreaChart></ResponsiveContainer>}

createRoot(document.getElementById('root')).render(<App/>);
