import React, {useEffect, useState} from 'react';
import {BellRing, Check, ClipboardList, Download, LogIn, LogOut, MapPin, Radio, Shield} from 'lucide-react';

const updateTypes=['Fire activity','Smoke sighting','Access or hazard','Resource request','Patrol observation','Other'];
const situations=['Active fire','Smoke observed','Contained','No active fire','Needs assessment'];
const priorities=['Routine','Priority','Urgent'];

export function CloudLocalUpdates({client}){
 const [session,setSession]=useState(null);
 const [profile,setProfile]=useState(null);
 const [authLoading,setAuthLoading]=useState(true);
 const [dataLoading,setDataLoading]=useState(false);
 const [busy,setBusy]=useState(false);
 const [error,setError]=useState('');
 const [notice,setNotice]=useState('');
 const [authMode,setAuthMode]=useState('signin');
 const [connection,setConnection]=useState('CONNECTING');
 const [form,setForm]=useState({fullName:'',email:'',password:''});
 const [report,setReport]=useState({type:updateTypes[0],status:situations[0],priority:priorities[0],details:''});
 const [location,setLocation]=useState('');
 const [profiles,setProfiles]=useState([]);
 const [accessRows,setAccessRows]=useState([]);
 const [reports,setReports]=useState([]);
 const [assignments,setAssignments]=useState({});

 useEffect(()=>{
  let active=true;
  const {data:{subscription}}=client.auth.onAuthStateChange((_event,nextSession)=>{
   setSession(nextSession);
   setAuthLoading(false);
   setError('');
  });
  client.auth.getSession().then(({data,error:sessionError})=>{
   if(!active)return;
   if(sessionError)setError(sessionError.message);
   setSession(data.session);
   setAuthLoading(false);
  }).catch(sessionError=>{
   if(active){setError(sessionError.message||'Unable to check the current sign-in session.');setAuthLoading(false);}
  });
  return ()=>{active=false;subscription.unsubscribe();};
 },[client]);

 useEffect(()=>{
  let active=true;
  if(!session){setProfile(null);setProfiles([]);setAccessRows([]);setReports([]);return ()=>{active=false;};}
  setProfile(null);
  client.from('profiles').select('id,full_name,email,role,assigned_location').eq('id',session.user.id).single().then(({data,error:profileError})=>{
   if(!active)return;
   if(profileError){setError(profileError.message);return;}
   if(!data){setError('No user profile is available. Ask a dashboard administrator to check your account setup.');return;}
   setProfile(data);
   setError('');
  }).catch(profileError=>{
   if(active)setError(profileError.message||'Unable to load your officer profile.');
  });
  return ()=>{active=false;};
 },[client,session]);

 useEffect(()=>{
  if(!session)return;
  const channel=client.channel(`profile-updates-${session.user.id}`)
   .on('postgres_changes',{event:'UPDATE',schema:'public',table:'profiles',filter:`id=eq.${session.user.id}`},async()=>{
    try{
     const {data,error:profileError}=await client.from('profiles').select('id,full_name,email,role,assigned_location').eq('id',session.user.id).single();
     if(profileError)setError(profileError.message);
     else setProfile(data);
    }catch(profileError){setError(profileError.message||'Unable to refresh your location assignment.');}
   })
   .subscribe();
  return ()=>{client.removeChannel(channel);};
 },[client,session]);

 useEffect(()=>{
  let active=true,refreshing=false;
  if(!session||!profile)return ()=>{active=false;};
  const refresh=async(showLoading)=>{
   if(refreshing)return;
   refreshing=true;
   if(showLoading)setDataLoading(true);
   try{
    const [accessResult,reportResult]=await Promise.all([
     client.from('local_update_access').select('location,enabled,enabled_by,enabled_at,disabled_at').order('location'),
     client.from('field_reports').select('id,officer_id,officer_name,location,update_type,status,priority,details,created_at').order('created_at',{ascending:false}).limit(1000)
    ]);
    if(!active)return;
    const queryError=accessResult.error||reportResult.error;
    if(queryError)setError(queryError.message);
    else{
     setAccessRows(accessResult.data||[]);
     setReports(reportResult.data||[]);
     setError('');
    }
    if(profile.role==='admin'){
     const {data:staff,error:staffError}=await client.from('profiles').select('id,full_name,email,role,assigned_location').order('full_name');
     if(active){
      if(staffError)setError(staffError.message);
      else{
       setProfiles(staff||[]);
       setAssignments(Object.fromEntries((staff||[]).map(user=>[user.id,user.assigned_location||''])));
      }
     }
    }
   }catch(loadError){
    if(active)setError(loadError.message||'Unable to refresh shared reports and location access.');
   }finally{
    refreshing=false;
    if(active&&showLoading)setDataLoading(false);
   }
  };
  refresh(true);
  const channel=client.channel(`field-updates-${session.user.id}`)
   .on('postgres_changes',{event:'*',schema:'public',table:'local_update_access'},()=>refresh(false))
   .on('postgres_changes',{event:'*',schema:'public',table:'field_reports'},()=>refresh(false))
   .subscribe(status=>setConnection(status));
  const poll=window.setInterval(()=>refresh(false),30000);
  return ()=>{
   active=false;
   window.clearInterval(poll);
   client.removeChannel(channel);
  };
 },[client,session,profile]);

 const updateAuthField=event=>setForm(current=>({...current,[event.target.name]:event.target.value}));
 const authenticate=async event=>{
  event.preventDefault();
  setBusy(true);setError('');setNotice('');
  try{
   const email=form.email.trim();
   const result=authMode==='signup'
    ?await client.auth.signUp({email,password:form.password,options:{data:{full_name:form.fullName.trim()}}})
    :await client.auth.signInWithPassword({email,password:form.password});
   if(result.error)throw result.error;
   if(authMode==='signup'&&!result.data.session)setNotice('Account created. Check your email to confirm the address, then sign in.');
   else setNotice(authMode==='signup'?'Account created and signed in.':'Signed in successfully.');
  }catch(authError){setError(authError.message||'Sign-in failed. Check your details and try again.');}
  finally{setBusy(false);}
 };
 const signOut=async()=>{
  setBusy(true);setError('');setNotice('');
  try{
   const {error:signOutError}=await client.auth.signOut();
   if(signOutError)setError(signOutError.message);
   else setNotice('You have signed out.');
  }catch(signOutError){setError(signOutError.message||'Unable to sign out.');}
  finally{setBusy(false);}
 };
 const saveAssignment=async userId=>{
  setBusy(true);setError('');setNotice('');
  const assignedLocation=(assignments[userId]||'').trim()||null;
  try{
   const {error:saveError}=await client.from('profiles').update({assigned_location:assignedLocation}).eq('id',userId);
   if(saveError)setError(saveError.message);
   else{
    setProfiles(current=>current.map(user=>user.id===userId?{...user,assigned_location:assignedLocation}:user));
    setNotice(`Location assignment saved${assignedLocation?` for ${assignedLocation}`:''}.`);
   }
  }catch(saveError){setError(saveError.message||'Unable to save the officer location assignment.');}
  finally{setBusy(false);}
 };
 const setAccess=async(enabled,selectedLocation)=>{
  const cleanLocation=(selectedLocation||'').trim();
  if(!cleanLocation){setError('Enter the forest range, beat or incident location first.');return;}
  setBusy(true);setError('');setNotice('');
  const now=new Date().toISOString();
  try{
   const {error:accessError}=await client.from('local_update_access').upsert({
    location:cleanLocation,enabled,enabled_by:session.user.id,
    enabled_at:enabled?now:null,disabled_at:enabled?null:now
   },{onConflict:'location'});
   if(accessError)setError(accessError.message);
   else{
    setLocation('');
    setNotice(enabled
     ?`Local reporting is enabled for ${cleanLocation}. Assigned officers will see an in-app notification while signed in.`
     :`Local reporting is disabled for ${cleanLocation}.`);
    await refreshCurrentData();
   }
  }catch(accessError){setError(accessError.message||'Unable to change local reporting access.');}
  finally{setBusy(false);}
 };
 const refreshCurrentData=async()=>{
  try{
   const [accessResult,reportResult]=await Promise.all([
    client.from('local_update_access').select('location,enabled,enabled_by,enabled_at,disabled_at').order('location'),
    client.from('field_reports').select('id,officer_id,officer_name,location,update_type,status,priority,details,created_at').order('created_at',{ascending:false}).limit(1000)
   ]);
   if(accessResult.error||reportResult.error)setError((accessResult.error||reportResult.error).message);
   else{setAccessRows(accessResult.data||[]);setReports(reportResult.data||[]);}
  }catch(loadError){setError(loadError.message||'Unable to refresh shared field reports.');}
 };
 const submitReport=async event=>{
  event.preventDefault();
  if(!activeAccess){setError('Local reporting is not enabled for your assigned location.');return;}
  const details=report.details.trim();
  if(!details){setError('Add a short situation report before submitting.');return;}
  setBusy(true);setError('');setNotice('');
  try{
   const {error:reportError}=await client.from('field_reports').insert({
    officer_id:session.user.id,location:activeAccess.location,update_type:report.type,
    status:report.status,priority:report.priority,details
   });
   if(reportError)setError(reportError.message);
   else{setReport(current=>({...current,details:''}));setNotice('Field report sent to the shared control-centre queue.');await refreshCurrentData();}
  }catch(reportError){setError(reportError.message||'Unable to submit this field report.');}
  finally{setBusy(false);}
 };
 const exportReports=()=>{
  const payload={format:'fireline-shared-field-reports-v1',exportedAt:new Date().toISOString(),reports};
  downloadFile(JSON.stringify(payload,null,2),`fireline-field-reports-${new Date().toISOString().slice(0,10)}.json`,'application/json');
 };
 const exportCSV=()=>{
  const fields=['created_at','location','officer_name','update_type','status','priority','details'];
  const csv=[fields.join(','),...reports.map(item=>fields.map(field=>csvCell(item[field])).join(','))].join('\r\n');
  downloadFile(csv,`fireline-field-reports-${new Date().toISOString().slice(0,10)}.csv`,'text/csv;charset=utf-8');
 };
 const activeAccess=profile&&profile.role==='officer'
  ?accessRows.find(item=>item.enabled&&item.location===profile.assigned_location)
  :null;

 if(authLoading)return <section className="local-updates"><div className="local-empty">Connecting to shared reporting…</div></section>;
 if(!session)return <section className="local-updates">
  <div className="local-update-notice"><div className="local-update-notice-icon"><Shield size={18}/></div><div><b>Shared field reporting · individual officer accounts</b><p>Sign in to receive location-specific assignments and submit reports directly to the shared control-centre queue.</p></div><span className="local-only-badge">SECURE ACCESS</span></div>
  {error&&<div className="local-error" role="alert">{error}</div>}
  {notice&&<div className="local-success" role="status">{notice}</div>}
  <form className="panel cloud-auth-card" onSubmit={authenticate}>
   <div><h2>{authMode==='signup'?'Create officer account':'Sign in to Fireline'}</h2><p>{authMode==='signup'?'Create an individual account. An administrator must assign your location before reports are available.':'Use your individual officer or control-centre account.'}</p></div>
   {authMode==='signup'&&<label>Full name<input name="fullName" autoComplete="name" value={form.fullName} onChange={updateAuthField} required/></label>}
   <label>Email<input name="email" type="email" autoComplete="email" value={form.email} onChange={updateAuthField} required/></label>
   <label>Password<input name="password" type="password" autoComplete={authMode==='signup'?'new-password':'current-password'} minLength="8" value={form.password} onChange={updateAuthField} required/></label>
   <div className="cloud-auth-actions"><button className="local-submit" type="submit" disabled={busy}><LogIn size={15}/>{busy?'Please wait…':authMode==='signup'?'Create account':'Sign in'}</button><button className="cloud-text-button" type="button" onClick={()=>{setAuthMode(authMode==='signup'?'signin':'signup');setError('');setNotice('');}}>{authMode==='signup'?'Already have an account? Sign in':'New officer? Create account'}</button></div>
  </form>
 </section>;

 if(!profile)return <section className="local-updates"><div className="local-update-notice"><div className="local-update-notice-icon"><Shield size={18}/></div><div><b>Account profile is not ready</b><p>An administrator may need to finish setting up this account. Sign out and contact the Fireline administrator if this continues.</p></div><button className="local-export" onClick={signOut} disabled={busy}><LogOut size={14}/> Sign out</button></div>{error&&<div className="local-error" role="alert">{error}</div>}</section>;

 return <section className="local-updates">
  <div className="local-update-notice"><div className="local-update-notice-icon"><Radio size={18}/></div><div><b>{profile.role==='admin'?'Control-centre access':'Officer field access'} · {profile.full_name||session.user.email}</b><p>{profile.role==='admin'?'Enable or disable reporting per location. While enabled, control-centre updates for that location are read-only; reports remain available for review and export.':'Your reports sync to the control centre when connected. Keep this dashboard open to receive live in-app access notifications.'}</p></div><div className="cloud-session-actions"><span className="local-only-badge">{connection==='SUBSCRIBED'?'LIVE SYNC':'SYNC '+connection}</span><button className="local-export" onClick={signOut} disabled={busy}><LogOut size={14}/> Sign out</button></div></div>
  {error&&<div className="local-error" role="alert">{error}</div>}
  {notice&&<div className="local-success" role="status">{notice}</div>}
  {profile.role==='admin'?<AdminView
   accessRows={accessRows} profiles={profiles} assignments={assignments} reports={reports}
   location={location} onLocationChange={setLocation} onToggleAccess={setAccess}
   onAssignmentChange={(id,value)=>setAssignments(current=>({...current,[id]:value}))}
   onSaveAssignment={saveAssignment} onExport={exportReports} onExportCSV={exportCSV}
   loading={dataLoading} busy={busy}
  />:<OfficerView
   profile={profile} activeAccess={activeAccess} accessRows={accessRows}
   reports={reports} report={report} setReport={setReport}
   onSubmit={submitReport} loading={dataLoading} busy={busy}
  />}
 </section>;
}

function AdminView({accessRows,profiles,assignments,reports,location,onLocationChange,onToggleAccess,onAssignmentChange,onSaveAssignment,onExport,onExportCSV,loading,busy}){
 return <div className="cloud-layout">
  <div className="panel cloud-admin-controls">
   <div><h2>Enable local reporting</h2><p>Choose the location covered by the outage. Only officers assigned to this exact location can submit updates.</p></div>
   <form className="cloud-location-form" onSubmit={event=>{event.preventDefault();onToggleAccess(true,location);}}>
    <label>Incident location<input value={location} onChange={event=>onLocationChange(event.target.value)} placeholder="Forest range or beat name" required/></label>
    <button className="local-submit" type="submit" disabled={busy}><BellRing size={15}/> Notify assigned officers</button>
   </form>
   <div className="cloud-access-list"><h3>Location access status</h3>{accessRows.length===0?<p className="local-empty">No locations configured yet.</p>:accessRows.map(item=><div className="cloud-access-row" key={item.location}><div><b><MapPin size={14}/>{item.location}</b><span>{item.enabled?'Officer reporting enabled':'Reporting disabled'}{item.enabled_at?` · ${new Date(item.enabled_at).toLocaleString()}`:''}</span></div><span className={`cloud-state ${item.enabled?'enabled':''}`}>{item.enabled?'ENABLED':'DISABLED'}</span><button className="local-export" disabled={busy||!item.enabled} onClick={()=>onToggleAccess(false,item.location)}>{item.enabled?'Disable':'Disabled'}</button></div>)}</div>
  </div>
  <div className="panel cloud-admin-controls">
   <div><h2>Officer location assignments</h2><p>Accounts are created as officers. Assign each account to one exact forest range or beat before enabling local reporting.</p></div>
   {profiles.length===0?<p className="local-empty">No accounts found.</p>:<div className="cloud-staff-list">{profiles.filter(user=>user.role!=='admin').map(user=><div className="cloud-staff-row" key={user.id}><div><b>{user.full_name||'Officer account'}</b><span>{user.email||user.id}</span></div><input aria-label={`Assigned location for ${user.full_name||user.id}`} value={assignments[user.id]??user.assigned_location??''} onChange={event=>onAssignmentChange(user.id,event.target.value)} placeholder="Unassigned"/><button className="local-export" disabled={busy||loading} onClick={()=>onSaveAssignment(user.id)}><Check size={14}/> Save</button></div>)}</div>}
  </div>
  <div className="panel local-report-panel">
   <div className="local-report-header"><div><h2>Shared field reports</h2><p>{reports.length} reports available to the control centre</p></div><div className="local-transfer-actions"><button className="local-export" type="button" onClick={onExport} disabled={!reports.length}><Download size={15}/> JSON</button><button className="local-export" type="button" onClick={onExportCSV} disabled={!reports.length}><Download size={15}/> CSV</button></div></div>
   <ReportList reports={reports} loading={loading}/>
  </div>
 </div>;
}

function OfficerView({profile,activeAccess,accessRows,reports,report,setReport,onSubmit,loading,busy}){
 const locationState=profile.assigned_location
  ?(activeAccess?'Reporting enabled':accessRows.some(item=>item.location===profile.assigned_location)?'Reporting disabled':'Waiting for control-centre access')
  :'No location assigned';
 const ownReports=reports.filter(item=>item.officer_id===profile.id);
 return <div className="cloud-layout">
  <div className={`local-update-notice ${activeAccess?'cloud-enabled-notice':''}`}><div className="local-update-notice-icon"><BellRing size={18}/></div><div><b>{activeAccess?'Local reporting is enabled for your location':locationState}</b><p>{activeAccess?`The control centre has opened ${activeAccess.location} for field updates. You can now submit reports; the centre will receive them in its shared queue.`:profile.assigned_location?`Assigned location: ${profile.assigned_location}. Keep the dashboard open; access notifications update automatically.`:'Contact the control-centre administrator to have your account assigned to a forest range or beat.'}</p></div>{activeAccess&&<span className="local-only-badge">ACCESS OPEN</span>}</div>
  {activeAccess&&<form className="panel local-update-form" onSubmit={onSubmit}>
   <div><h2>Submit a field update</h2><p>Reporting location: <b>{activeAccess.location}</b> · Your account name is recorded automatically.</p></div>
   <div className="local-form-grid">
    <label>Update type<select value={report.type} onChange={event=>setReport(current=>({...current,type:event.target.value}))} disabled={busy}>{updateTypes.map(option=><option key={option}>{option}</option>)}</select></label>
    <label>Situation<select value={report.status} onChange={event=>setReport(current=>({...current,status:event.target.value}))} disabled={busy}>{situations.map(option=><option key={option}>{option}</option>)}</select></label>
    <label>Priority<select value={report.priority} onChange={event=>setReport(current=>({...current,priority:event.target.value}))} disabled={busy}>{priorities.map(option=><option key={option}>{option}</option>)}</select></label>
    <label className="local-details">Situation details<textarea value={report.details} onChange={event=>setReport(current=>({...current,details:event.target.value}))} placeholder="Describe conditions, direction of spread, nearby risks or assistance needed." rows="4" maxLength="4000" required disabled={busy}/></label>
   </div>
   <div className="local-form-actions"><span>Reports are shared immediately when you are online.</span><button className="local-submit" type="submit" disabled={busy}><ClipboardList size={16}/>{busy?'Sending…':'Send shared report'}</button></div>
  </form>}
  <div className="panel local-report-panel"><div className="local-report-header"><div><h2>My field reports</h2><p>{ownReports.length} reports submitted by your account</p></div></div><ReportList reports={ownReports} loading={loading}/></div>
 </div>;
}

function ReportList({reports,loading}){
 if(loading)return <p className="local-empty">Loading shared reports…</p>;
 if(!reports.length)return <div className="local-empty"><ClipboardList size={24}/><b>No shared field reports yet</b><span>Submitted reports will appear here after they sync.</span></div>;
 return <div className="local-report-list">{reports.map(item=><article className="local-report" key={item.id}><div className="local-report-header"><div><h3>{item.location}</h3><p>{item.update_type} · {new Date(item.created_at).toLocaleString()}</p></div><span className={`local-priority ${item.priority.toLowerCase()}`}>{item.priority}</span></div><div className="local-report-meta"><span>{item.officer_name}</span><b>{item.status}</b></div><p className="local-report-details">{item.details}</p></article>)}</div>;
}

function csvCell(value){
 const raw=String(value??'');
 const text=/^[\t\r ]*[=+\-@]/.test(raw)?`'${raw}`:raw;
 return `"${text.replace(/"/g,'""')}"`;
}

function downloadFile(contents,filename,type){
 const url=URL.createObjectURL(new Blob([contents],{type}));
 const link=document.createElement('a');
 link.href=url;link.download=filename;link.click();
 window.setTimeout(()=>URL.revokeObjectURL(url),1000);
}
