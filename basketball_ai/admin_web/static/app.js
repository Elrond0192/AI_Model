const App={user:null,page:'overview',overview:null,trainingTimer:null,bbRatingTimer:null,futurePerformanceTimer:null,bbRatingPredictionTimer:null,dataOnboardingTimer:null,controllers:new Set()};
const $=(s,r=document)=>r.querySelector(s);const $$=(s,r=document)=>[...r.querySelectorAll(s)];
const root=$('#page-root');

// The browser-native POST fallback redirects invalid credentials to a clean URL.
if(new URLSearchParams(window.location.search).get('login')==='failed'){
  const loginRedirectError=$('#login-error');
  if(loginRedirectError)loginRedirectError.textContent='Credenziali non valide';
  window.history.replaceState(null,'',window.location.pathname);
}

function esc(v){return String(v??'').replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
function runtimeStatusMeta(value,diagnosticsAvailable){
  if(diagnosticsAvailable!==true)return {label:'Unavailable',markup:'<span class="dot yellow"></span>diagnostics unavailable'};
  if(value===true)return {label:'Loaded',markup:'<span class="dot green"></span>Loaded'};
  if(value===false)return {label:'Not loaded',markup:'<span class="dot red"></span>Not loaded'};
  return {label:'Unknown',markup:'<span class="dot yellow"></span>status unknown'};
}
function cookie(name){const p=document.cookie.split('; ').find(x=>x.startsWith(name+'='));return p?decodeURIComponent(p.split('=').slice(1).join('=')):'';}
function fmt(v,d=3){if(v===null||v===undefined||v===''||Number.isNaN(Number(v)))return '—';return Number(v).toFixed(d);}
function fmtInt(v){if(v===null||v===undefined)return '—';return new Intl.NumberFormat('it-IT',{notation:Number(v)>=1000000?'compact':'standard',maximumFractionDigits:1}).format(Number(v));}
function pct(v){if(v===null||v===undefined||Number.isNaN(Number(v)))return '—';return `${(Number(v)*100).toFixed(1)}%`;}

function progressMarkup(job){
  const status=String(job?.status||'idle').toLowerCase();
  if(!status||status==='idle')return '';
  const raw=job?.progress;
  const numeric=raw===null||raw===undefined||raw===''?NaN:Number(raw);
  const progress=Number.isFinite(numeric)?Math.round(Math.max(0,Math.min(100,numeric))):null;
  const active=status==='running'||status==='queued';
  const indeterminate=active&&(status==='queued'||progress===null||progress===0);
  const label=status==='queued'?'In coda':status==='running'?'Avanzamento':status==='complete'?'Completato':status==='failed'?'Esecuzione terminata con errore':status==='cancelled'?'Annullato':'Stato avanzamento';
  const displayed=progress===null?'—':`${progress}%`;
  const width=indeterminate?38:(progress??0);
  const valueAttribute=progress===null?'':` aria-valuenow="${progress}"`;
  const valueText=status==='queued'?' aria-valuetext="In coda"':'';
  return `<div class="job-progress ${active?'is-active':''} ${status==='queued'?'is-queued':''}">
    <div class="job-progress-meta"><span>${esc(label)}</span><strong>${displayed}</strong></div>
    <div class="progress-track" role="progressbar" aria-label="Avanzamento del job" aria-valuemin="0" aria-valuemax="100"${valueAttribute}${valueText}>
      <div class="progress-bar ${indeterminate?'is-indeterminate':''}" style="width:${width}%"></div>
    </div>
  </div>`;
}
function shortId(v){const s=String(v||'');return s.length>18?`${s.slice(0,12)}…${s.slice(-5)}`:(s||'Not promoted');}
function toast(message,type='success'){const el=$('#toast');el.textContent=message;el.className=`toast show ${type}`;clearTimeout(el._timer);el._timer=setTimeout(()=>el.className='toast',3600);}
function loading(){root.innerHTML='<div class="loading"><div><div class="spinner"></div>Caricamento…</div></div>';}
function empty(icon,title,copy,button='',page=''){return `<div class="empty-state"><div class="empty-icon">${icon}</div><strong>${esc(title)}</strong><p>${esc(copy)}</p>${button?`<button class="btn btn-primary btn-small jump" data-page="${esc(page)}">${esc(button)}</button>`:''}</div>`;}
function summaryRows(rows){return `<div class="summary-list">${rows.map(([a,b])=>`<div class="summary-row"><span>${esc(a)}</span><strong>${esc(b)}</strong></div>`).join('')}</div>`;}

async function api(path,options={}){
  const {keepAlive=false,...requestOptions}=options;
  const headers={'Accept':'application/json',...(requestOptions.headers||{})};
  if(requestOptions.body!==undefined){headers['Content-Type']='application/json';requestOptions.body=JSON.stringify(requestOptions.body);}
  if((requestOptions.method||'GET').toUpperCase()!=='GET'){const token=cookie('hm_ai_admin_csrf');if(token)headers['X-CSRF-Token']=token;}
  const controller=new AbortController();
  if(!keepAlive)App.controllers.add(controller);
  const fetchOptions={credentials:'same-origin',...requestOptions,headers};
  if(!requestOptions.signal&&!keepAlive)fetchOptions.signal=controller.signal;
  try{
    const res=await fetch(path,fetchOptions);
    let data={};try{data=await res.json();}catch(_){data={};}
    if(res.status===401){showLogin();throw new Error('Sessione scaduta');}
    if(!res.ok)throw new Error(data.detail||data.message||`HTTP ${res.status}`);
    return data;
  }finally{
    App.controllers.delete(controller);
  }
}

function showLogin(){App.controllers.forEach(controller=>controller.abort());App.controllers.clear();App.user=null;$('#app-shell').classList.add('hidden');$('#login-screen').classList.remove('hidden');}
function showApp(user){App.user=user;$('#login-screen').classList.add('hidden');$('#app-shell').classList.remove('hidden');$('#user-name').textContent=user.username;$('#user-role').textContent=user.role==='admin'?'Administrator':user.role;$('#user-avatar').textContent=(user.username||'A')[0].toUpperCase();$$('.admin-only').forEach(el=>el.classList.toggle('hidden',user.role!=='admin'));}

async function enterBackOffice(user){
  showApp(user);
  // Finish the first render before auto-load starts: this avoids two concurrent
  // overview renders racing over the same DOM after login/session restoration.
  await navigate('overview');
  let result=null,error=null;
  try{result=await api('/admin-api/auto-load',{method:'POST',body:{},keepAlive:true});}
  catch(e){error=e.message;}
  // Auto-load updates the backend state/snapshot. Refresh only if the same
  // authenticated session is still active and the operator stayed on overview.
  if(App.user===user&&App.page==='overview')await navigate('overview');
  if(result?.loaded)toast(`Dati aggiornati da ${result.profile}: ${fmtInt(result.summary?.player_rows)} righe giocatore`);
  else if(result?.message)toast(result.message,'error');
  else if(error)toast('Caricamento automatico dal DB non riuscito: '+error,'error');
}
function updateClock(){const d=new Date();$('#top-utc').textContent=d.toISOString().replace('T',' ').slice(0,19);}
setInterval(updateClock,1000);updateClock();

function activateNav(page){$$('.nav-item').forEach(b=>b.classList.toggle('active',b.dataset.page===page));}
function scrollPageToTop(){
  const containers=[document.scrollingElement,document.documentElement,document.body,$('.main-area'),root];
  containers.forEach(element=>{
    if(element){element.scrollTop=0;element.scrollLeft=0;}
  });
  if(typeof window.scrollTo==='function')window.scrollTo(0,0);
}
function mountTemplate(page){const t=$(`#page-${page}`);if(!t){root.innerHTML='<div class="loading">Pagina non disponibile</div>';return;}root.replaceChildren(t.content.cloneNode(true));$$('.admin-only',root).forEach(el=>el.classList.toggle('hidden',App.user?.role!=='admin'));$$('.jump',root).forEach(b=>b.addEventListener('click',()=>navigate(b.dataset.page)));}
async function navigate(page){
  if(['training','backtests','registry'].includes(page))page='model-releases';
  if(!document.getElementById('page-'+page))page='overview';
  App.controllers.forEach(controller=>controller.abort());
  App.controllers.clear();
  clearTimeout(App.trainingTimer);
  clearTimeout(App.bbRatingTimer);
  clearTimeout(App.futurePerformanceTimer);
  clearTimeout(App.bbRatingPredictionTimer);
  clearTimeout(App.causalModelTimer);
  clearTimeout(App.dataOnboardingTimer);
  clearTimeout(App.scoutingTimer);
  App.dataOnboardingTimer=null;
  App.page=page;
  activateNav(page);
  mountTemplate(page);
  scrollPageToTop();
  try{
    if(page==='overview')await renderOverview();
    if(page==='data')await renderData();
    if(page==='ai-jobs')await renderAiJobs();
    if(page==='bb-rating')await renderBBRating();
    if(page==='future-performance')await renderFuturePerformancePage();
    if(page==='scenarios')await renderScenarios();
    if(page==='model-releases')await renderModelReleases();
    if(page==='health')await renderHealth();
    if(page==='diagnostics')await renderDiagnostics();
    if(page==='audit')await renderAudit();
    if(page==='scouting')await renderScouting();
    if(page==='settings')await renderSettings();
  }catch(e){if(e?.name!=='AbortError')toast(e.message,'error');}
}
function kpi(icon,label,value,sub='',tone=''){return `<div class="kpi-card"><div class="kpi-icon ${tone}">${icon}</div><div class="kpi-label">${esc(label)}</div><div class="kpi-value ${tone==='green'?'online':''}">${esc(value)}</div><div class="kpi-sub">${sub}</div></div>`;}
function updateTop(o){$('#top-db').textContent=o.database||'not selected';$('#top-model').textContent=o.bb_rating_prediction?.loaded?shortId(o.bb_rating_prediction?.version||'BB Prediction'): 'BB Prediction pending';const bb=o.bb_rating||{};$('#top-bb-rating').textContent=bb.bb_rating_version?'v'+esc(bb.bb_rating_version):'—';$('#top-api').textContent=o.api?.online?'● V2':'● OFFLINE';$('#top-api').className=o.api?.online?'meta-ok':'';}

async function renderOverview(){
  const [overviewResult, healthResult, predictionResult, bbRatingResult, futureResult] = await Promise.all([
    api('/admin-api/overview'),
    api('/admin-api/api-health').catch(()=>({})),
    api('/admin-api/bb-rating-prediction').catch(()=>({})),
    api('/admin-api/bb-rating').catch(()=>({})),
    api('/admin-api/future-performance').catch(()=>({}))
  ]);
  const o=overviewResult;
  const health=healthResult||{};
  const prediction=predictionResult||{};
  const bbStatus=bbRatingResult||{};
  const futureStatus=futureResult||{};
  o.bb_rating_prediction=health.bb_rating_prediction||{};
  App.overview=o;
  updateTop(o);

  const bb=o.bb_rating||{};
  const fp=o.future_performance||{};
  const modelPrediction=o.bb_rating_prediction||{};
  const predictionRelease=prediction.release||{};
  const predictionJob=prediction.job||{};
  const bbJob=bbStatus.job||{};
  const futureJob=futureStatus.job||{};
  const readyCount=[!!bb.ready,!!fp.ready,!!modelPrediction.loaded].filter(Boolean).length;
  const allReady=!!(o.api?.online&&o.data_loaded&&bb.ready&&modelPrediction.loaded&&fp.ready);
  const status=$('#overview-system-status');
  if(status)status.textContent=allReady?'TUTTI I SISTEMI OPERATIVI':'ATTENZIONE: VERIFICA RICHIESTA';
  const detail=$('#overview-system-detail');
  if(detail)detail.textContent=allReady
    ?'API pronta · Dati disponibili · BB-Rating e BB Prediction Model caricati'
    :(!o.api?.online?'Inference API non raggiungibile':(!o.data_loaded?'Seleziona e carica un profilo dati':'Verifica release e stato dei modelli'));
  const meta=$('#overview-system-meta');
  if(meta)meta.textContent=o.database||'Profilo non selezionato';
  const systemIcon=$('#overview-system-icon');
  if(systemIcon)systemIcon.className=allReady?'ph ph-check-circle':'ph ph-warning-circle';
  const systemDot=$('#system-dot'),systemLabel=$('#system-label');
  if(systemDot)systemDot.className='system-dot '+(allReady?'online':'warning');
  if(systemLabel)systemLabel.textContent=allReady?'SYSTEM OPERATIONAL':'SYSTEM ATTENTION';

  const s=o.summary||{};
  $('#overview-kpis').innerHTML=[
    kpi('⬡','Modelli pronti',readyCount+' / 3','<span>release caricate e disponibili</span>',readyCount===3?'green':'orange'),
    kpi('▥','Osservazioni giocatore',fmtInt(s.player_rows),'<span>righe giocatore / competizione</span>','green'),
    kpi('◉','Competizioni',String((s.competitions||[]).length||'—'),'<span>presenti nello snapshot caricato</span>','violet'),
    kpi('⌘','API inference',o.api?.online?'READY':'OFFLINE',o.api?.online?'<span class="dot green"></span>API raggiungibile':'<span class="dot red"></span>Verifica connessione',o.api?.online?'green':'orange')
  ].join('');

  const jobRecords=[
    {name:'BB Prediction Model',page:'model-releases',job:predictionJob},
    {name:'BB-Rating',page:'bb-rating',job:bbJob},
    {name:'Future Performance',page:'future-performance',job:futureJob}
  ].filter(item=>item.job&&item.job.status&&item.job.status!=='idle');
  const activeJobs=jobRecords.filter(item=>['running','queued'].includes(item.job.status));
  const sortByTime=(a,b)=>{
    const ta=Date.parse(a.job.started_at||a.job.finished_at||'')||0;
    const tb=Date.parse(b.job.started_at||b.job.finished_at||'')||0;
    return tb-ta;
  };
  const currentRecord=(activeJobs.length?activeJobs.slice().sort(sortByTime):jobRecords.slice().sort((a,b)=>(Date.parse(b.job.finished_at||b.job.started_at||'')||0)-(Date.parse(a.job.finished_at||a.job.started_at||'')||0)))[0];
  const jobPanel=$('#overview-job-panel');
  const jobState=$('#overview-job-state');
  if(currentRecord){
    const job=currentRecord.job;
    const active=['running','queued'].includes(job.status);
    const statusLabels={queued:'IN CODA',running:'IN ESECUZIONE',complete:'COMPLETATO',failed:'ERRORE',cancelled:'ANNULLATO'};
    const className=job.status==='failed'?'is-failed':job.status==='complete'?'is-complete':job.status==='cancelled'?'is-cancelled':active?'is-active':'is-idle';
    if(jobState){jobState.className='dashboard-state-pill '+className;jobState.textContent=statusLabels[job.status]||String(job.status).toUpperCase();}
    const message=job.error||job.message||'Nessun dettaglio aggiuntivo.';
    const progress=['failed','cancelled'].includes(job.status)?'':progressMarkup(job);
    jobPanel.innerHTML='<div class="dashboard-job-top"><div class="dashboard-job-identity"><span class="dashboard-model-icon"><i class="ph ph-activity"></i></span><div><strong>'+esc(currentRecord.name)+'</strong><span>'+esc(job.stage||'Preparazione')+'</span></div></div><button class="btn btn-secondary btn-small" id="overview-job-open">Apri dettagli <i class="ph ph-arrow-up-right"></i></button></div>'+
      '<div class="dashboard-job-message">'+esc(message)+'</div>'+
      progress+
      '<div class="dashboard-job-foot"><span><i class="ph ph-git-branch"></i> Fase: '+esc(job.stage||'—')+'</span><span>'+esc(job.run_id?'Run ID: '+job.run_id:(job.candidate_id?'Candidate: '+job.candidate_id:'Produzione invariata durante il training'))+'</span></div>';
    const openJob=$('#overview-job-open');
    if(openJob)openJob.onclick=()=>navigate(currentRecord.page);
  }else{
    if(jobState){jobState.className='dashboard-state-pill is-idle';jobState.textContent='NESSUN JOB ATTIVO';}
    jobPanel.innerHTML='<div class="dashboard-empty"><span class="dashboard-empty-icon"><i class="ph ph-check-circle"></i></span><div><strong>Nessun job in esecuzione</strong><span>Avvia una calibrazione o un training dalle rispettive pagine. Quando un job partirà, qui appariranno fase e avanzamento effettivo.</span></div></div><div class="dashboard-empty-actions"><button class="btn btn-secondary btn-small" id="overview-open-models">Apri modelli <i class="ph ph-arrow-up-right"></i></button><button class="btn btn-ghost btn-small" id="overview-open-bb-rating">BB-Rating <i class="ph ph-arrow-up-right"></i></button></div>';
    $('#overview-open-models').onclick=()=>navigate('model-releases');
    $('#overview-open-bb-rating').onclick=()=>navigate('bb-rating');
  }

  const readiness=o.readiness||[];
  $('#readiness-body').innerHTML=readiness.map(r=>{
    const page=r.action==='data'?'data':r.action;
    const icon=r.component==='PostgreSQL source'?'ph-database':r.component==='Competition context'?'ph-chart-bar':r.component==='BB Prediction Model'?'ph-trend-up':r.component==='Player Future Performance'?'ph-crystal-ball':'ph-star';
    const stateClass=r.status==='ok'?'is-ok':r.status==='danger'?'is-danger':'is-warning';
    return '<div class="dashboard-health-row"><span class="dashboard-health-icon"><i class="ph '+icon+'"></i></span><div class="dashboard-health-copy"><strong>'+esc(r.component)+'</strong><span>'+esc(r.detail)+'</span></div><span class="dashboard-health-status '+stateClass+'">'+esc(r.label)+'</span><button class="dashboard-health-open readiness-action" data-page="'+esc(page)+'" aria-label="Apri '+esc(r.component)+'"><i class="ph ph-arrow-up-right"></i></button></div>';
  }).join('');
  $$('.readiness-action').forEach(b=>b.addEventListener('click',()=>navigate(b.dataset.page)));

  const versionOrDash=(v)=>v?'v'+v:'—';
  const predProd=predictionRelease.production||{};
  const predCandidate=predictionRelease.candidate||{};
  const rows=[
    {name:'BB-Rating',description:'Scoring osservato · scala ufficiale 1–100',state:bb.ready?'READY':(['running','queued'].includes(bbJob.status)?'IN TRAINING':'DA VERIFICARE'),version:versionOrDash(bb.bb_rating_version),validation:bb.ready?'Calibrazione disponibile':'Artifact da verificare',page:'bb-rating'},
    {name:'BB Prediction Model',description:'Forecast futuro del BB-Rating · scala 1–100',state:modelPrediction.loaded?'READY':(['running','queued'].includes(predictionJob.status)?'IN TRAINING':(predCandidate.valid?'CANDIDATE':'DA VERIFICARE')),version:versionOrDash(predProd.version||predCandidate.version),validation:predCandidate.valid?'Candidate validata':(['running','queued'].includes(predictionJob.status)?'Walk-forward in corso':'Gate di validazione da verificare'),page:'model-releases'},
    {name:'Future Performance',description:'Previsione statistica della stagione successiva',state:fp.ready?'READY':(['running','queued'].includes(futureJob.status)?'IN TRAINING':'DA VERIFICARE'),version:versionOrDash(futureStatus.future_performance_version||fp.future_performance_version),validation:fp.ready?'Artifact disponibile':'Artifact da verificare',page:'future-performance'}
  ];
  $('#overview-model-table').innerHTML=rows.map(row=>{
    const klass=row.state==='READY'?'is-ok':row.state==='IN TRAINING'?'is-running':row.state==='CANDIDATE'?'is-candidate':'is-warning';
    return '<tr><td><div class="dashboard-table-model"><span class="dashboard-table-model-icon"><i class="ph '+(row.name==='BB-Rating'?'ph-star':row.name==='BB Prediction Model'?'ph-trend-up':'ph-crystal-ball')+'"></i></span><div><strong>'+esc(row.name)+'</strong><small>'+esc(row.description)+'</small></div></div></td><td><span class="dashboard-health-status '+klass+'">'+esc(row.state)+'</span></td><td class="dashboard-version">'+esc(row.version)+'</td><td>'+esc(row.validation)+'</td><td class="right"><button class="dashboard-table-open" data-page="'+esc(row.page)+'">Apri <i class="ph ph-arrow-up-right"></i></button></td></tr>';
  }).join('');
  $$('.dashboard-table-open').forEach(b=>b.onclick=()=>navigate(b.dataset.page));

  $('#overview-registry').innerHTML=summaryRows([
    ['Stato runtime',modelPrediction.loaded?'Caricato':(predCandidate.valid?'Candidate valida':'Da validare/promuovere')],
    ['Versione produzione',predProd.version||'—'],
    ['Scala target','BB-Rating ufficiale 1–100']
  ]);
  $('#overview-backtest').innerHTML=summaryRows([
    ['Stato',fp.ready?'Disponibile':'Da verificare'],
    ['Versione',futureStatus.future_performance_version||fp.future_performance_version||'—'],
    ['Obiettivo','Statistiche della stagione successiva']
  ]);
  $('#candidate-quality').innerHTML='<div class="quality-card"><span>Validazione</span><strong>Walk-forward per scenario</strong></div><div class="quality-card"><span>Promozione</span><strong>Solo se batte il baseline</strong></div><div class="quality-card"><span>Scala target</span><strong>BB-Rating ufficiale 1–100</strong></div>';

  clearTimeout(App.overviewTimer);
  if(activeJobs.length&&App.page==='overview')App.overviewTimer=setTimeout(()=>renderOverview().catch(e=>{if(e?.name!=='AbortError')toast(e.message,'error')}),2500);
  const refresh=$('#overview-refresh');
  if(refresh)refresh.onclick=()=>renderOverview().catch(e=>toast(e.message,'error'));
}
async function renderData(){
  async function loadSnapshots(){const data=await api('/admin-api/snapshots'),active=data.active?.snapshot_id,items=data.snapshots||[];$('#snapshots-list').innerHTML=items.length?items.map(s=>`<div class="profile-card ${active===s.snapshot_id?'active':''}"><div class="profile-top"><div class="profile-name">${esc(s.snapshot_id)}</div>${active===s.snapshot_id?'<span class="registry-badge">attivo</span>':''}</div><div class="profile-meta"><span>${esc(s.profile||'—')}</span><span>${esc((s.seasons||[]).length?`${s.seasons[0]}–${s.seasons.at(-1)}`:'—')}</span><span>${fmtInt(s.player_rows)} righe giocatore</span><span>SHA ${esc(String(s.sha256||'').slice(0,12))}</span></div><div class="button-row"><button class="btn btn-primary btn-small snapshot-activate" data-id="${esc(s.snapshot_id)}" ${active===s.snapshot_id?'disabled':''}>Usa per il training</button></div></div>`).join(''):empty('◫','Nessuno storico pronto','Apri il BO per il caricamento automatico oppure usa “Ricarica da PostgreSQL” per aggiornare i dati.');$$('.snapshot-activate').forEach(b=>b.addEventListener('click',async()=>{b.disabled=true;try{const result=await api(`/admin-api/snapshots/${encodeURIComponent(b.dataset.id)}/activate`,{method:'POST',body:{}});toast(`Storico ${result.snapshot?.snapshot_id||b.dataset.id} attivato`);await loadSnapshots();}catch(e){toast(e.message,'error');b.disabled=false;}}));}
  async function loadProfiles(){
    const data=await api('/admin-api/profiles');$('#top-db').textContent=data.active||'not selected';
    const entries=Object.entries(data.profiles||{});$('#profiles-list').innerHTML=entries.length?entries.map(([name,p])=>`<div class="profile-card ${data.active===name?'active':''}"><div class="profile-top"><div class="profile-name">${esc(name)}</div>${data.active===name?'<span class="registry-badge">attivo</span>':''}</div><div class="profile-meta"><span>${esc(p.host||'—')}:${esc(p.port||5432)}</span><span>${esc(p.database||'—')}</span><span>${esc(p.user||'—')}</span><span>${esc(p.source_schema||'AI_Source')} → ${esc(p.ai_schema||'AI')}</span></div><p class="microcopy">All’apertura del BO i dati vengono caricati automaticamente. Il secondo pulsante ricarica il profilo e aggiorna lo snapshot core: non esegue training e non legge PBP/lineup.</p><div class="button-row"><button class="btn btn-secondary btn-small profile-test" data-name="${esc(name)}">1. Verifica database</button><button class="btn btn-primary btn-small profile-load" data-name="${esc(name)}">2. Ricarica da PostgreSQL</button></div></div>`).join(''):empty('▤','Nessun profilo configurato','Crea il profilo PostgreSQL production nel pannello a destra.');
    $$('.profile-test').forEach(b=>b.addEventListener('click',async()=>{b.disabled=true;try{const r=await api(`/admin-api/profiles/${encodeURIComponent(b.dataset.name)}/test`,{method:'POST',body:{}});toast(r.message);}catch(e){toast(e.message,'error');}finally{b.disabled=false;}}));
    $$('.profile-load').forEach(b=>b.addEventListener('click',async()=>{b.disabled=true;b.textContent='Preparazione storico…';try{const r=await api(`/admin-api/profiles/${encodeURIComponent(b.dataset.name)}/load`,{method:'POST',body:{}});toast(`Storico pronto: ${fmtInt(r.summary.player_rows)} righe core`);await Promise.all([loadProfiles(),loadSnapshots()]);}catch(e){toast(e.message,'error');}finally{b.disabled=false;b.textContent='2. Ricarica da PostgreSQL';}}));
  }
  async function loadLifecycle(){const data=await api('/admin-api/season-lifecycle'),items=data.seasons||[],labels={unclassified:'Da classificare',in_progress:'In corso',complete:'Completa',locked:'Bloccata'};$('#season-lifecycle-list').innerHTML=items.length?items.map(item=>`<div class="profile-card"><div class="profile-top"><div class="profile-name">Stagione ${esc(item.season)}</div><span class="registry-badge ${item.status==='complete'?'':'candidate'}">${esc(labels[item.status]||item.status)}</span></div><div class="button-row"><select class="season-status" data-season="${esc(item.season)}"><option value="in_progress" ${item.status==='in_progress'?'selected':''}>In corso</option><option value="complete" ${item.status==='complete'?'selected':''}>Completa</option><option value="locked" ${item.status==='locked'?'selected':''}>Bloccata</option></select><button class="btn btn-secondary btn-small season-status-save" data-season="${esc(item.season)}">Salva stato</button></div></div>`).join(''):empty('◫','Prepara prima uno snapshot','Le stagioni disponibili appariranno dopo la preparazione dello storico.');$$('.season-status-save').forEach(b=>b.addEventListener('click',async()=>{b.disabled=true;try{const status=$(`.season-status[data-season="${b.dataset.season}"]`).value;await api('/admin-api/season-lifecycle',{method:'POST',body:{season:Number(b.dataset.season),status}});toast(`Stagione ${b.dataset.season}: stato salvato`);await loadLifecycle();}catch(e){toast(e.message,'error');b.disabled=false;}}));}
  $('#refresh-profiles').addEventListener('click',loadProfiles);$('#refresh-snapshots').addEventListener('click',loadSnapshots);$('#refresh-lifecycle').addEventListener('click',loadLifecycle);$('#profile-form').addEventListener('submit',async ev=>{ev.preventDefault();const form=new FormData(ev.currentTarget),body=Object.fromEntries(form.entries());body.port=Number(body.port);const btn=$('button[type="submit"]',ev.currentTarget);btn.disabled=true;try{await api('/admin-api/profiles',{method:'POST',body});toast('Profilo salvato');ev.currentTarget.querySelector('[name=password]').value='';await loadProfiles();}catch(e){toast(e.message,'error');}finally{btn.disabled=false;}});await Promise.all([loadProfiles(),loadSnapshots(),loadLifecycle()]);
}

async function renderBBRating(){
  const data=await api('/admin-api/bb-rating');
  const health=await api('/admin-api/api-health');
  const u=data.uncertainty||{},ds=data.dataset||{},v=data.validation||{},f=data.files||{},j=data.job||{},apiBB=health.bb_rating||{};
  const apiEngineStatus=runtimeStatusMeta(apiBB.loaded,apiBB.diagnostics_available);
  const apiUncertaintyStatus=runtimeStatusMeta(apiBB.uncertainty_loaded,apiBB.diagnostics_available);
  $('#top-bb-rating').textContent=data.bb_rating_version?'v'+esc(data.bb_rating_version):'—';

  $('#bb-rating-kpis').innerHTML=[
    kpi('◆','BB-Rating',data.bb_rating_version?'v'+data.bb_rating_version:'—',data.ready?'<span class="dot green"></span>Ready':'<span class="dot yellow"></span>Artifact da verificare','violet'),
    kpi('◎','Calibration',data.calibration_version?'v'+data.calibration_version:'—',data.ready?'<span class="dot green"></span>Report disponibile':'<span class="dot yellow"></span>Non disponibile','orange'),
    kpi('▥','Dataset',fmtInt(ds.rows),ds.players!=null?'<span>'+fmtInt(ds.players)+' giocatori</span>':'<span>righe calibration</span>','green'),
    kpi('◌','Uncertainty',u.status||'—',apiUncertaintyStatus.markup,'orange')
  ].join('');

  const readyClass=data.ready?'ok':'warning';
  $('#bb-rating-status').innerHTML='<div class="model-state '+readyClass+'"><div class="model-state-mark">'+(data.ready?'✓':'△')+'</div><div><strong>'+
    (data.ready?'BB-Rating serving ready':'BB-Rating artifact da verificare')+
    '</strong><p>'+(data.ready?'Report di calibrazione e serving artifact presenti e coerenti.':'Il Control Center non trova una coppia completa report + serving artifact.')+
    '</p></div></div>';

  const runtimeCal=apiBB.runtime_calibration_version||'—';
  const runtimeBb=apiBB.runtime_bb_rating_version||'—';
  $('#bb-rating-runtime').innerHTML=summaryRows([
    ['BB-Rating version',data.bb_rating_version||'—'],
    ['Calibration version',data.calibration_version||'—'],
    ['API engine',apiEngineStatus.label],
    ['API uncertainty',apiUncertaintyStatus.label],
    ['Runtime BB-Rating',runtimeBb],
    ['Runtime calibration',runtimeCal],
    ['Source contract',ds.source_contract||'—'],
    ['Active DB profile',data.active_profile||'—']
  ]);

  $('#bb-rating-dataset').innerHTML=summaryRows([
    ['Rows',fmtInt(ds.rows)],
    ['Players',fmtInt(ds.players)],
    ['Seasons',ds.season_min!=null&&ds.season_max!=null?ds.season_min+'–'+ds.season_max:'—'],
    ['Competitions',(ds.competitions||[]).join(', ')||'—'],
    ['Leagues',String((ds.leagues||[]).length||'—')],
    ['Score available',pct(v.score_available_rate)],
    ['Primary context',pct(v.primary_context_share)],
    ['Explainable metrics',v.explainable_metric_count??'—']
  ]);

  const support=u.support||{},selected=u.selected_structure||{},oos=u.oos_models||[];
  $('#bb-rating-uncertainty').innerHTML=summaryRows([
    ['Status',u.status||'—'],
    ['Training target seasons',(u.training_target_seasons||[]).join(', ')||'—'],
    ['Excluded target seasons',(u.excluded_target_seasons||[]).join(', ')||'—'],
    ['Training rows',fmtInt(u.training_rows)],
    ['Exact league+exposure cells',support.available_exact_cells??'—'],
    ['Primary exact share',pct(support.primary_exact_share)],
    ['Mean P90 interval width',fmt(selected.mean_interval_width_p90,2)],
    ['Fallback order',(u.fallback_order||[]).join(' → ')]
  ])+'<div class="bb-rating-oos-table table-shell"><table><thead><tr><th>Model</th><th>OOS N</th><th>P50</th><th>P75</th><th>P90</th></tr></thead><tbody>'+
  (oos.length?oos.map(m=>'<tr><td><strong>'+esc(m.model||'—')+'</strong></td><td>'+esc(m.n_oos??'—')+'</td><td>'+pct(m.coverage?.p50)+'</td><td>'+pct(m.coverage?.p75)+'</td><td>'+pct(m.coverage?.p90)+'</td></tr>').join(''):'<tr><td colspan="5" class="muted-inline">Nessun modello OOS disponibile.</td></tr>')+
  '</tbody></table></div>';

  $('#bb-rating-files').innerHTML=summaryRows([
    ['Calibration report',f.report||'—'],
    ['Serving artifact',f.uncertainty||'—'],
    ['Report updated',f.report_modified_at||'—'],
    ['Artifact updated',f.uncertainty_modified_at||'—']
  ]);

  const warnings=[];
  if(data.status!=='ready')warnings.push(['Artifact','Verifica report e serving artifact']);
  if(apiBB.diagnostics_available!==true){
    warnings.push(['API diagnostics','Diagnostica interna non disponibile: verifica API_KEY nel container Admin e nel servizio inference.']);
  }else{
    if(apiBB.loaded===false)warnings.push(['API engine','BB-Rating engine non caricato nel servizio inference']);
    else if(apiBB.loaded!==true)warnings.push(['API engine','La risposta diagnostica non contiene lo stato atteso del motore BB-Rating.']);
    if(apiBB.uncertainty_loaded===false)warnings.push(['API uncertainty','Artifact uncertainty non caricato nel servizio inference']);
    else if(apiBB.uncertainty_loaded!==true)warnings.push(['API uncertainty','La risposta diagnostica non contiene lo stato atteso dell’artifact uncertainty.']);
  }
  if(data.calibration_version&&apiBB.runtime_calibration_version&&data.calibration_version!==apiBB.runtime_calibration_version)
    warnings.push(['Serving version','Artifact calibration '+data.calibration_version+' presente; API runtime '+apiBB.runtime_calibration_version+'. verifica il riavvio automatico e la readiness dell’API.']);
  $('#bb-rating-warnings').innerHTML=warnings.length?warnings.map(x=>'<div class="health-item"><div class="health-copy"><strong>'+esc(x[0])+'</strong><span>'+esc(x[1])+'</span></div><span class="status warning">△ Verifica</span></div>').join(''):'<div class="empty-state compact"><strong>Nessuna anomalia</strong><p>Artifact e serving risultano disponibili.</p></div>';

  const refresh=$('#bb-rating-refresh');
  refresh.onclick=()=>renderBBRating().catch(e=>toast(e.message,'error'));
  const calibrate=$('#bb-rating-calibrate');
  const calibrationBusy=['running','queued'].includes(j.status);
  calibrate.disabled=calibrationBusy||!data.active_profile;
  calibrate.textContent=calibrationBusy?(j.status==='queued'?'Calibrazione in coda…':'Calibrazione in corso…'):'Ricalibra BB-Rating';
  calibrate.onclick=async()=>{
    calibrate.disabled=true;
    try{
      await api('/admin-api/bb-rating/calibrate',{method:'POST',body:{}});
      toast('Calibrazione BB-Rating avviata');
      await renderBBRating();
    }catch(e){toast(e.message,'error');calibrate.disabled=false;}
  };

  $('#bb-rating-job').innerHTML=j.status&&j.status!=='idle'?'<div class="job-head"><div><div class="job-status">'+esc(j.stage||'Calibration')+'</div><div class="job-message">'+esc(j.error||j.message||'')+'</div></div><span class="registry-badge '+((j.status==='running'||j.status==='queued')?'candidate':'')+'">'+esc(j.status)+'</span></div>'+progressMarkup(j):'<div class="job-message">Nessuna calibrazione eseguita dal Control Center in questa sessione.</div>';
  if(['running','queued'].includes(j.status)) {
    $('#bb-rating-job').insertAdjacentHTML('beforeend','<div class="button-row"><button id="bb-rating-cancel" class="btn btn-danger btn-small" '+(j.cancel_requested?'disabled':'')+'>'+(j.cancel_requested?'Interruzione richiesta…':'Interrompi calibrazione')+'</button></div>');
    const cancel=$('#bb-rating-cancel');
    cancel.onclick=async()=>{cancel.disabled=true;try{await api('/admin-api/jobs/bb-rating/cancel',{method:'POST',body:{}});toast('Interruzione BB-Rating richiesta');await renderBBRating();}catch(e){toast(e.message,'error');cancel.disabled=false;}};
  }
  if((j.status==='running'||j.status==='queued')&&App.page==='bb-rating')App.bbRatingTimer=setTimeout(()=>renderBBRating().catch(e=>toast(e.message,'error')),2200);
}

async function renderModelReleases(){
  const onboardingStartButton=$('#data-onboarding-start');
  if(onboardingStartButton){
    onboardingStartButton.type='button';
    onboardingStartButton.onclick=async()=>{
      const onboardingSeasonsField=$('#data-onboarding-seasons');
      const onboardingRebuildField=$('#data-onboarding-rebuild-contract');
      const raw=String(onboardingSeasonsField?.value||'').trim();
      const tokens=raw.split(',').map(value=>value.trim()).filter(Boolean);
      const seasons=tokens.map(value=>Number(value));
      if(!seasons.length||seasons.some(value=>!Number.isInteger(value)||value<2000||value>2100)||new Set(seasons).size!==seasons.length||seasons.length>20){
        toast('Inserisci da 1 a 20 stagioni valide, separate da virgola e senza duplicati.','error');
        return;
      }
      const rebuild=!!onboardingRebuildField?.checked;
      const message=rebuild
        ?'La procedura applicherà ai_source_full.sql e ai_scenario_serving.sql, aggiornando il contratto canonico e i serving (non importa dati assenti dall’ETL). Poi aggiornerà le stagioni '+seasons.join(', ')+' e creerà candidate per tutti i modelli previsti. Nessuna release verrà promossa.'
        :'La procedura aggiornerà le stagioni '+seasons.join(', ')+', ricostruirà le coorti causali e creerà candidate per i modelli previsti. Nessuna release verrà promossa.';
      if(!confirm(message))return;
      onboardingStartButton.disabled=true;
      try{
        await api('/admin-api/data-onboarding/start',{method:'POST',body:{seasons,rebuild_source_contract:rebuild}});
        toast('Aggiornamento completo avviato');
        await renderModelReleases();
      }catch(e){
        toast(e.message,'error');
        onboardingStartButton.disabled=false;
      }
    };
  }
  const data=await api('/admin-api/model-releases');
  const prediction=await api('/admin-api/bb-rating-prediction');
  const onboarding=await api('/admin-api/data-onboarding');
  const onboardingJob=onboarding.job||onboarding;
  const onboardingActive=['queued','running'].includes(onboardingJob.status);
  let health={};
  try{health=await api('/admin-api/api-health');}catch(_){health={};}
  const models=data.models||{};
  const causalModelJob=data.causal_model_job||{};
  const job=prediction.job||{};
  const release=prediction.release||{};
  const fmtRelease=(m)=>{
    const prod=m.production||{},cand=m.candidate||m.latest_invalid_candidate||{},prev=m.previous||{};
    return '<div class="summary-list">'+
      '<div class="summary-row"><span>Production</span><strong>'+esc(prod.valid?'Validata':'Non valida / assente')+'</strong></div>'+
      '<div class="summary-row"><span>Versione produzione</span><strong>'+esc(prod.version||'—')+'</strong></div>'+
      '<div class="summary-row"><span>Candidate</span><strong>'+esc(cand.id||'Nessuna')+'</strong></div>'+
      '<div class="summary-row"><span>Validazione candidate</span><strong>'+esc(cand.valid?'OK':(cand.reason||'Non disponibile'))+'</strong></div>'+
      '<div class="summary-row"><span>Versione candidate</span><strong>'+esc(cand.version||'—')+'</strong></div>'+
      '<div class="summary-row"><span>OOF samples</span><strong>'+esc(cand.oof_samples??'—')+'</strong></div>'+
      '<div class="summary-row"><span>MAE walk-forward</span><strong>'+esc(fmt(cand.oof_mae_after_calibration??cand.validation?.oof_mae_after_calibration??cand.mae))+'</strong></div>'+
      '<div class="summary-row"><span>Precedente disponibile</span><strong>'+esc(prev.valid?'Sì':'No')+'</strong></div>'+
      '</div>';
  };
  const servingRows=[
    ['Inference API live',health.live?.ok?'Online':'Offline'],
    ['Inference API ready',health.ready?.ok?'Ready':'Not ready'],
    ['BB-Rating loaded',runtimeStatusMeta(health.bb_rating?.loaded,health.diagnostics_available).label],
    ['BB-Rating uncertainty loaded',runtimeStatusMeta(health.bb_rating?.uncertainty_loaded,health.diagnostics_available).label],
    ['BB Prediction Model loaded',runtimeStatusMeta(health.bb_rating_prediction?.loaded,health.diagnostics_available).label],
    ['BB Prediction Model version',health.bb_rating_prediction?.version||'—'],
    ['Future Performance loaded',runtimeStatusMeta(health.future_performance?.loaded,health.diagnostics_available).label],
    ['Automatic API restart',data.automatic_api_restart_configured?'Configured (restart + readiness check)':'Not configured (API_KEY missing)'],
  ];
  $('#model-release-serving').innerHTML=summaryRows(servingRows);
  const onboardingNode=$('#data-onboarding-job');
  const onboardingStart=$('#data-onboarding-start');
  const onboardingCancel=$('#data-onboarding-cancel');
  const onboardingSeasons=$('#data-onboarding-seasons');
  const onboardingRebuild=$('#data-onboarding-rebuild-contract');
  const renderOnboardingJob=current=>{
    if(!onboardingNode||!current)return;
    const onboardingStatusLabels={queued:'IN CODA',running:'IN ESECUZIONE',complete:'COMPLETATO',partial:'COMPLETATO CON AVVISI',failed:'ERRORE',cancelled:'ANNULLATO'};
    const statusLabel=onboardingStatusLabels[current.status]||(current.status?String(current.status).toUpperCase():'INATTIVO');
    const active=['queued','running'].includes(current.status);
    const rows=(current.results||[]).map(step=>{
      const detail=step.details||{};
      const suffix=detail.error||detail.candidate_id||(detail.contexts!==undefined?'contesti: '+detail.contexts:'');
      return '<div class="summary-row"><span>'+esc(step.step||'Passaggio')+'<small>'+esc(step.message||'')+'</small></span><strong>'+esc((step.status||'—')+(suffix?' · '+suffix:''))+'</strong></div>';
    }).join('');
    onboardingNode.innerHTML=
      '<div class="job-head"><div><div class="job-status">'+esc(current.stage||'Aggiornamento non avviato')+'</div><div class="job-message">'+esc(current.error||current.message||'Nessuna operazione eseguita.')+'</div></div><span class="registry-badge '+(active?'candidate':'')+'">'+esc(statusLabel)+'</span></div>'+
      progressMarkup(current)+
      (rows?'<div class="data-onboarding-results">'+rows+'</div>':'')+
      ((current.warnings||[]).length?'<div class="job-message">Avvisi: '+esc(current.warnings.join(' · '))+'</div>':'')+
      ((current.training_failures||[]).length?'<div class="job-message">Modelli da verificare: '+esc(current.training_failures.join(' · '))+'</div>':'');
    if(onboardingStart){
      onboardingStart.disabled=active;
      onboardingStart.textContent=active?'Aggiornamento in corso…':'Avvia aggiornamento completo';
    }
    if(onboardingCancel){
      onboardingCancel.classList.toggle('hidden',!active);
      onboardingCancel.disabled=!active||!!current.cancel_requested;
      onboardingCancel.textContent=current.cancel_requested?'Interruzione richiesta…':'Interrompi sequenza';
    }
    if(onboardingSeasons&&Array.isArray(current.seasons)&&current.seasons.length&&!onboardingSeasons.value){
      onboardingSeasons.value=current.seasons.join(', ');
    }
    if(onboardingSeasons)onboardingSeasons.disabled=active;
    if(onboardingRebuild)onboardingRebuild.disabled=active;
  };
  if(onboardingCancel)onboardingCancel.onclick=async()=>{
    onboardingCancel.disabled=true;
    try{
      const result=await api('/admin-api/data-onboarding/cancel',{method:'POST',body:{}});
      renderOnboardingJob(result.job||{});
      toast('Interruzione richiesta; il passaggio attivo verrà concluso in sicurezza.');
    }catch(e){toast(e.message,'error');onboardingCancel.disabled=false;}
  };
  // Attach controls before rendering current state so a display regression cannot disable the start action.
  renderOnboardingJob(onboardingJob);
  $('#release-bb-rating').innerHTML=fmtRelease(models['bb-rating']||{});
  $('#release-future-performance').innerHTML=fmtRelease(models['future-performance']||{});
  $('#bb-rating-prediction-release').innerHTML=fmtRelease(release);
  $('#release-causal-attribution').innerHTML=fmtRelease(models['causal-attribution']||{});
  const support=job.output?.oof_support||{};
  const outputRows=job.output?[
    ['Righe OOF valutate',job.output.oof_samples??'—'],
    ['Giocatori distinti OOF',support.unique_players??'—'],
    ['Transizioni giocatore-stagione',support.unique_player_season_transitions??'—'],
    ['Contesti target unici',support.unique_target_contexts??'—'],
    ['MAE modello calibrato',fmt(job.output.mae_calibrated_model??job.output.mae)],
    ['MAE policy finale (dopo fallback)',fmt(job.output.mae_after_scenario_fallback??job.output.mae)],
    ['MAE baseline',fmt(job.output.baseline_mae)],
    ['RMSE',fmt(job.output.rmse)],
    ['Coppie target duplicate',job.output.duplicate_target_context_pairs??'—'],
    ['Righe con identità team irrisolta',job.output.unresolved_team_identity_rows??'—'],
    ['Stagioni OOF',(job.output.walk_forward_target_seasons||job.output.target_seasons||[]).join(', ')||'—'],
    ['Gate qualità',job.status==='complete'?'SUPERATO':job.output.promotion_gate_passed===false?'NON SUPERATO':'—'],
    ['Gruppi oltre soglia',job.output.segment_regression_count??'—'],
    ['Scenari valutati',Object.keys(job.output.scenario_metrics||{}).length]
  ]:'';
  const outputMarkup=job.output
    ?'<div class="summary-list">'+outputRows.map(([a,b])=>'<div class="summary-row"><span>'+esc(a)+'</span><strong>'+esc(b??'—')+'</strong></div>').join('')+'</div>'+
      ((job.output.gate_failures||[]).length?'<div class="job-message"><strong>Cause del rifiuto:</strong> '+esc(job.output.gate_failures.join(' · '))+'</div>':'')+
      ((job.output.segment_regressions||[]).length?'<div class="summary-list"><div class="summary-row"><span>Segmenti con regressione (dettaglio)</span><strong>'+esc(job.output.segment_regression_count||job.output.segment_regressions.length)+'</strong></div>'+job.output.segment_regressions.map(s=>'<div class="summary-row"><span>'+esc((s.dimension||'segmento')+' · '+(s.group||'—')+' (righe='+String(s.rows_evaluated??s.n??'—')+', giocatori='+String(s.unique_players??'—')+')')+'</span><strong>MAE '+esc(fmt(s.mae))+' / baseline '+esc(fmt(s.baseline_mae))+'</strong></div>').join('')+'</div>':'')
    :'';
  $('#bb-rating-prediction-job').innerHTML='<div class="job-head"><div><div class="job-status">'+esc(job.stage||'Ready')+'</div><div class="job-message">'+esc(job.error||job.message||'Nessun training eseguito.')+'</div></div><span class="registry-badge '+(['running','queued'].includes(job.status)?'candidate':'')+'">'+esc(job.status||'idle')+'</span></div>'+
    outputMarkup+
    progressMarkup(job);
  if(['running','queued'].includes(job.status)&&!onboardingActive) {
    $('#bb-rating-prediction-job').insertAdjacentHTML('beforeend','<div class="button-row"><button id="bb-rating-prediction-cancel" class="btn btn-danger btn-small" '+(job.cancel_requested?'disabled':'')+'>'+(job.cancel_requested?'Interruzione richiesta…':'Interrompi training')+'</button></div>');
    const cancel=$('#bb-rating-prediction-cancel');
    cancel.onclick=async()=>{cancel.disabled=true;try{await api('/admin-api/jobs/bb-rating-prediction/cancel',{method:'POST',body:{}});toast('Interruzione training richiesta');await renderModelReleases();}catch(e){toast(e.message,'error');cancel.disabled=false;}};
  }
  const start=$('#bb-rating-prediction-start');
  start.disabled=onboardingActive||['running','queued'].includes(job.status);
  start.textContent=['running','queued'].includes(job.status)?'Training in corso…':'Allena candidate';
  start.onclick=async()=>{
    start.disabled=true;
    try{await api('/admin-api/bb-rating-prediction/train',{method:'POST',body:{}});toast('Training BB Prediction Model avviato');await renderModelReleases();}
    catch(e){toast(e.message,'error');start.disabled=false;}
  };
  $('#model-releases-refresh').onclick=()=>renderModelReleases().catch(e=>toast(e.message,'error'));

  const causalModelJobNode=$('#causal-model-job');
  const causalModelTrainButton=$('#causal-model-train');
  const causalModelCancelButton=$('#causal-model-cancel');
  const diagnosticReasons=(label,counts)=>{
    const entries=Object.entries(counts||{});
    if(!entries.length)return '';
    return '<div class="job-message"><strong>Diagnostica '+esc(label)+':</strong> '+
      esc(entries.map(([reason,count])=>reason+' ('+count+')').join(' · '))+'</div>';
  };
  const renderCausalModelJob=jobValue=>{
    const current=jobValue||{};
    const active=['running','queued'].includes(current.status);
    const statusLabel=current.status==='validation_failed'?'VALIDAZIONE NON SUPERATA':(current.status||'idle');
    const output=current.output||{};
    const validation=output.validation||{};
    const teammate=validation.teammate_exposure||{};
    const contextDecline=validation.team_context_decline||{};
    const teammateExit=validation.teammate_exit_exposure||{};
    const panelRefresh=output.panel_refresh||{};
    const panelStatus=kind=>{const item=panelRefresh[kind]||{};return item.contexts_refreshed===undefined?'—':(item.contexts_refreshed+' aggiornati · '+(item.contexts_without_cohort||0)+' senza coorte · '+(item.contexts_failed||0)+' errori · '+(item.rows_written||0)+' righe');};
    const gateStatus=(value,status)=>value===true?'SUPERATA':status==='not_evaluable'?'NON VALUTABILE':value===false?'NON SUPERATA':'—';
    const rows=[
      ['Stato',statusLabel],
      ['Candidate creata',output.candidate_created===false?'NO':output.candidate_created===true?'SÌ':'—'],
      ['Versione candidate',output.model_version||'—'],
      ['Coorti cambio squadra',panelStatus('team_switch')],
      ['Coorti nuovi compagni',panelStatus('teammate_exposure')],
      ['Roster sperimentale',panelStatus('roster_context_experimental')],
      ['TEAM · stagioni temporali valutate',validation.temporal_folds??'—'],
      ['TEAM · coorti validate',validation.validated_context_season_cohorts??'—'],
      ['TEAM · stagioni con gate superati',validation.passed_folds??'—'],
      ['TEAM · sensibilità modello',gateStatus(validation.propensity_specification_sensitivity_passed,validation.propensity_specification_sensitivity_status)],
      ['COMPAGNI · stagioni temporali valutate',teammate.temporal_folds??'—'],
      ['COMPAGNI · coorti nuovo-compagno validate',teammate.validated_context_teammate_cohorts??'—'],
      ['COMPAGNI · stagioni con gate superati',teammate.passed_folds??'—'],
      ['COMPAGNI · sensibilità modello',gateStatus(teammate.propensity_specification_sensitivity_passed,teammate.propensity_specification_sensitivity_status)],
      ['CONTESTO SQUADRA · fold valutati',contextDecline.temporal_folds??'—'],
      ['CONTESTO SQUADRA · coorti validate',contextDecline.validated_context_decline_cohorts??'—'],
      ['CONTESTO SQUADRA · fold superati',contextDecline.passed_folds??'—'],
      ['CONTESTO SQUADRA · sensibilità',gateStatus(contextDecline.propensity_specification_sensitivity_passed,contextDecline.propensity_specification_sensitivity_status)],
      ['USCITA COMPAGNI · fold valutati',teammateExit.temporal_folds??'—'],
      ['USCITA COMPAGNI · coorti validate',teammateExit.validated_context_exit_cohorts??'—'],
      ['USCITA COMPAGNI · fold superati',teammateExit.passed_folds??'—'],
      ['USCITA COMPAGNI · sensibilità',gateStatus(teammateExit.propensity_specification_sensitivity_passed,teammateExit.propensity_specification_sensitivity_status)],
      ['Promozione consentita (meccanismi principali)',output.promotion_gate_passed===true?'SÌ':output.promotion_gate_passed===false?'NO':'—']
    ];
    if(causalModelJobNode){
      causalModelJobNode.innerHTML='<div class="job-head"><div><div class="job-status">'+esc(current.stage||'Nessun training eseguito')+'</div><div class="job-message">'+esc(current.error||current.message||'Avvia la validazione temporale per generare un candidate.')+'</div></div><span class="registry-badge '+(active?'candidate':'')+'">'+esc(current.status||'idle')+'</span></div>'+
        (current.progress!==undefined?progressMarkup(current):'')+
        (current.output?'<div class="summary-list">'+rows.map(([label,value])=>'<div class="summary-row"><span>'+esc(label)+'</span><strong>'+esc(value??'—')+'</strong></div>').join('')+'</div>':'')+
        ((validation.gate_failures||[]).length?'<div class="job-message"><strong>Gate bloccanti:</strong> '+esc(validation.gate_failures.join(' · '))+'</div>':'')+
        diagnosticReasons('Team switch',validation.diagnostic_reason_counts)+
        diagnosticReasons('Nuovi compagni',teammate.diagnostic_reason_counts)+
        diagnosticReasons('Contesto squadra',contextDecline.diagnostic_reason_counts)+
        diagnosticReasons('Uscita compagni',teammateExit.diagnostic_reason_counts)+
        diagnosticReasons('Builder uscite',teammateExit.builder_diagnostic_totals&&Object.fromEntries(Object.entries(teammateExit.builder_diagnostic_totals).map(([k,v])=>[k,typeof v==='object'?JSON.stringify(v):v])))+
        doseResponseMarkup(validation.roster_dose_response)+
        dataFunnelMarkup(validation.data_funnel);
    }
    if(causalModelTrainButton){
      causalModelTrainButton.disabled=active||onboardingActive;
      causalModelTrainButton.textContent=active?(String(current.stage||'').toLowerCase().includes('coort')?'Aggiornamento coorti…':'Validazione in corso…'):'Valida / crea candidate';
    }
    if(causalModelCancelButton){
      causalModelCancelButton.classList.toggle('hidden',!active||onboardingActive);
      causalModelCancelButton.disabled=onboardingActive||!active||!!current.cancel_requested;
      causalModelCancelButton.textContent=current.cancel_requested?'Interruzione richiesta…':'Interrompi sequenza';
    }
  };
  renderCausalModelJob(causalModelJob);
  if(causalModelTrainButton)causalModelTrainButton.onclick=async()=>{
    causalModelTrainButton.disabled=true;
    try{
      const started=await api('/admin-api/causal-model/train',{method:'POST',body:{}});
      renderCausalModelJob(started.job||{});
      toast('Aggiornamento coorti e validazione del Causal Attribution Model avviati');
      await renderModelReleases();
    }catch(e){toast(e.message,'error');causalModelTrainButton.disabled=false;}
  };
  if(causalModelCancelButton)causalModelCancelButton.onclick=async()=>{
    causalModelCancelButton.disabled=true;
    try{
      const result=await api('/admin-api/causal-model/cancel',{method:'POST',body:{}});
      renderCausalModelJob(result.job||{});
      toast('Interruzione del training causale richiesta');
    }catch(e){toast(e.message,'error');causalModelCancelButton.disabled=false;}
  };

  $$('.release-promote').forEach(button=>{
    const model=button.dataset.model;
    const item=models[model]||{};
    button.disabled=onboardingActive||!(item.candidate&&item.candidate.valid);
    button.onclick=async()=>{
      if(!confirm('Promuovere il candidate '+model+'? Il sistema riavvierà automaticamente l’API e verificherà la readiness.'))return;
      button.disabled=true;
      try{const result=await api('/admin-api/model-releases/'+encodeURIComponent(model)+'/promote',{method:'POST',body:{confirm:true,candidate_id:item.candidate?.id}});const restart=result.api_restart||{};$('#model-release-result').textContent=(result.message||'Promozione completata')+' Versione: '+(result.version||'—')+(restart.ok?' · API riavviata e pronta.':' · ATTENZIONE: riavvio non confermato: '+(restart.error||'verifica necessaria'));toast(restart.ok?'Candidate promosso; API pronta':'Promozione eseguita ma API non confermata pronta',restart.ok?'success':'error');await renderModelReleases();}
      catch(e){toast(e.message,'error');button.disabled=false;}
    };
  });
  $$('.release-rollback').forEach(button=>{
    const model=button.dataset.model;
    const item=models[model]||{};
    button.disabled=onboardingActive||!(item.previous&&item.previous.valid);
    button.onclick=async()=>{
      if(!confirm('Ripristinare la release precedente di '+model+'? Il sistema riavvierà automaticamente l’API e verificherà la readiness.'))return;
      button.disabled=true;
      try{const result=await api('/admin-api/model-releases/'+encodeURIComponent(model)+'/rollback',{method:'POST',body:{confirm:true}});const restart=result.api_restart||{};$('#model-release-result').textContent=(result.message||'Rollback completato')+' Versione: '+(result.version||'—')+(restart.ok?' · API riavviata e pronta.':' · ATTENZIONE: riavvio non confermato: '+(restart.error||'verifica necessaria'));toast(restart.ok?'Rollback completato; API pronta':'Rollback eseguito ma API non confermata pronta',restart.ok?'success':'error');await renderModelReleases();}
      catch(e){toast(e.message,'error');button.disabled=false;}
    };
  });
  if(['running','queued'].includes(job.status)&&App.page==='model-releases')App.bbRatingPredictionTimer=setTimeout(()=>renderModelReleases().catch(e=>toast(e.message,'error')),2500);
  if(['running','queued'].includes(causalModelJob.status)&&App.page==='model-releases')App.causalModelTimer=setTimeout(()=>renderModelReleases().catch(e=>toast(e.message,'error')),2500);
  if(onboardingActive&&App.page==='model-releases'){
    if(App.dataOnboardingTimer)clearTimeout(App.dataOnboardingTimer);
    App.dataOnboardingTimer=setTimeout(()=>{
      App.dataOnboardingTimer=null;
      if(App.page==='model-releases')renderModelReleases().catch(e=>toast(e.message,'error'));
    },2000);
  }else if(App.dataOnboardingTimer){
    clearTimeout(App.dataOnboardingTimer);
    App.dataOnboardingTimer=null;
  }
}

function csvValues(value){return String(value||'').split(',').map(v=>v.trim()).filter(Boolean);}
const scenarioSelections={player:[],team:[]};

function renderScenarioChips(picker){
  const entity=picker.dataset.entity;
  const chips=picker.querySelector('[data-chips]');
  chips.innerHTML=scenarioSelections[entity].map(item=>
    `<span class="entity-chip"><span class="entity-chip-copy"><span class="entity-chip-name">${esc(item.name)}</span><span class="entity-chip-subtitle">${esc(item.subtitle||'')}</span></span><button type="button" class="entity-chip-remove" data-selection-id="${esc(item.selection_id)}" aria-label="Rimuovi">×</button></span>`
  ).join('');
  chips.querySelectorAll('.entity-chip-remove').forEach(button=>button.addEventListener('click',()=>{
    scenarioSelections[entity]=scenarioSelections[entity].filter(item=>item.selection_id!==button.dataset.selectionId);
    renderScenarioChips(picker);
  }));
}

async function searchScenarioEntities(picker){
  const entity=picker.dataset.entity;
  const input=picker.querySelector('[data-search]');
  const menu=picker.querySelector('[data-results]');
  const q=input.value.trim();
  menu.classList.remove('hidden');
  menu.innerHTML='<div class="entity-picker-empty">Ricerca…</div>';
  try{
    const data=await api(`/admin-api/scenario-entities?entity=${encodeURIComponent(entity)}&q=${encodeURIComponent(q)}&limit=12`);
    const selected=new Set(scenarioSelections[entity].map(item=>item.selection_id));
    const items=(data.items||[]).filter(item=>!selected.has(item.selection_id));
    menu.innerHTML=items.length?items.map(item=>
      `<button type="button" class="entity-result" data-selection-id="${esc(item.selection_id)}"><span class="entity-result-copy"><span class="entity-result-name">${esc(item.name)}</span><span class="entity-result-subtitle">${esc(item.subtitle||'')}</span></span><span class="entity-result-status ${item.identity_status==='canonical'?'':'fallback'}">${esc(item.identity_status||'canonical')}</span></button>`
    ).join(''):'<div class="entity-picker-empty">Nessun risultato.</div>';
    menu.querySelectorAll('.entity-result').forEach(button=>button.addEventListener('click',()=>{
      const item=items.find(value=>value.selection_id===button.dataset.selectionId);
      if(!item)return;
      scenarioSelections[entity].push(item);
      input.value='';
      renderScenarioChips(picker);
      menu.classList.add('hidden');
      input.focus();
    }));
  }catch(e){menu.innerHTML=`<div class="entity-picker-empty">${esc(e.message)}</div>`;}
}

function setupScenarioEntityPicker(picker){
  const input=picker.querySelector('[data-search]');
  const menu=picker.querySelector('[data-results]');
  let timer=null;
  input.addEventListener('input',()=>{
    clearTimeout(timer);
    timer=setTimeout(()=>searchScenarioEntities(picker),220);
  });
  input.addEventListener('focus',()=>{
    if(!menu.children.length)searchScenarioEntities(picker);
    else menu.classList.remove('hidden');
  });
  document.addEventListener('click',event=>{
    if(!picker.contains(event.target))menu.classList.add('hidden');
  },{once:false});
  renderScenarioChips(picker);
}

async function renderScenarios(){
  const form=$('#scenario-form'),result=$('#scenario-result'),submit=$('#scenario-submit');
  scenarioSelections.player=[];scenarioSelections.team=[];
  $$('.entity-picker',form).forEach(setupScenarioEntityPicker);
  const overview=App.overview||await api('/admin-api/overview');
  form.season.value=overview.summary?.season_max||new Date().getFullYear();
  form.addEventListener('submit',async ev=>{
    ev.preventDefault();
    let parameters={};
    try{const raw=form.parameters.value.trim();parameters=raw?JSON.parse(raw):{};}
    catch(_){toast('Parameters JSON non valido','error');return;}
    const payload={
      scenario:form.scenario.value,
      player_selection_ids:scenarioSelections.player.map(item=>item.selection_id),
      team_selection_ids:scenarioSelections.team.map(item=>item.selection_id),
      source_league:form.source_league.value.trim()||null,
      target_league:form.target_league.value.trim()||null,
      season:Number(form.season.value),
      competition:form.competition.value.trim()||'RS',
      top_n:Number(form.top_n.value||5),
      parameters:{...parameters,simulations:Number(form.simulations.value||5000)}
    };
    submit.disabled=true;submit.textContent='Valutazione…';result.textContent='Il motore scenari sta elaborando la richiesta…';
    try{const data=await api('/admin-api/scenarios/evaluate',{method:'POST',body:payload});result.textContent=JSON.stringify(data,null,2);}
    catch(e){result.textContent='';toast(e.message,'error');}
    finally{submit.disabled=false;submit.textContent='Valuta scenario';}
  });
}

async function renderDiagnostics(){
  const results=$('#diagnostics-results'), summary=$('#diagnostics-summary');
  let running=0, passed=0, failed=0;
  const playerContexts=new Map();
  let teamSelectionManual=false;
  function escJson(v){try{return esc(JSON.stringify(v,null,2));}catch(_){return esc(String(v));}}
  function renderResult(data){
    const ok=data.overall_ok;
    if(ok)passed++;else failed++;
    const checks=(data.checks||[]).map(c=>'<div class="diagnostic-check '+(c.ok?'ok':'fail')+'"><span>'+(c.ok?'✓':'×')+'</span>'+esc(c.label)+'</div>').join('');
    const r=data.result||{};
    return '<article class="diagnostic-card '+(ok?'ok':'fail')+'"><div class="diagnostic-card-head"><div><strong>'+esc(data.model||'Health')+'</strong><span>'+esc(data.endpoint||'')+'</span></div><div class="diagnostic-badges"><span class="status '+(ok?'ok':'danger')+'">'+(ok?'PASS':'FAIL')+'</span><span class="diagnostic-latency">'+esc(r.latency_ms??'—')+' ms</span></div></div><div class="diagnostic-checks">'+checks+'</div><details><summary>Request / response</summary><div class="diagnostic-json"><div><small>Request</small><pre>'+escJson(data.request||{})+'</pre></div><div><small>Response</small><pre>'+escJson(r.body||r)+'</pre></div></div></details></article>';
  }
  async function run(model){
    const player=$('#diag-player').value;
    if(!player){toast('Seleziona prima un giocatore','error');return null;}
    running++; $$('.diag-run').forEach(b=>b.disabled=true); $('#diagnostics-all').disabled=true;
    try{
      const body={model,player_global_id:player,team_global_id:$('#diag-team').value,league:$('#diag-league').value.trim(),season:Number($('#diag-season').value),competition:$('#diag-competition').value,metrics:$('#diag-metrics').value.split(',').map(x=>x.trim()).filter(Boolean)};
      const data=await api('/admin-api/diagnostics/test',{method:'POST',body});
      results.insertAdjacentHTML('afterbegin',renderResult(data));
      summary.textContent='Ultimi test: '+passed+' PASS · '+failed+' FAIL';
      return data;
    }catch(e){toast(e.message,'error');return null;}
    finally{running--;if(!running){$$('.diag-run').forEach(b=>b.disabled=false);$('#diagnostics-all').disabled=false;}}
  }
  async function searchDiagnosticEntities(entity, inputSelector, selectSelector, placeholder){
    const q=$(inputSelector).value.trim();
    if(q.length<2)return;
    try{
      const data=await api('/admin-api/scenario-entities?entity='+encodeURIComponent(entity)+'&q='+encodeURIComponent(q)+'&limit=12');
      if(entity==='player'){
        (data.items||[]).forEach(item=>playerContexts.set(String(item.global_id||item.selection_id),item.contexts||[]));
      }
      $(selectSelector).innerHTML='<option value="">'+esc(placeholder)+'</option>'+(data.items||[]).map(item=>{
        const leagues=(item.league_keys||[]).join(' / ');
        const label=[item.name||item.global_id||item.selection_id,leagues].filter(Boolean).join(' · ');
        return '<option value="'+esc(item.global_id||'')+'" data-league="'+esc(item.league_key||'')+'" data-leagues="'+esc(leagues)+'" data-current-team="'+esc(item.current_team_global_id||'')+'" data-current-team-name="'+esc(item.current_team_name||'')+'">'+esc(label)+'</option>';
      }).join('');
    }catch(e){toast(e.message,'error');}
  }
  function applyPlayerContext(leagueOverride){
    const selected=$('#diag-player').selectedOptions[0];
    const playerId=$('#diag-player').value;
    if(!selected||!playerId)return;
    const contexts=playerContexts.get(playerId)||[];
    const league=String(leagueOverride||$('#diag-league').value||selected.dataset.league||'').trim().toUpperCase();
    if(league)$('#diag-league').value=league;
    const context=contexts.find(item=>String(item.league_key||'').toUpperCase()===league)
      ||contexts.find(item=>String(item.league_key||'').toUpperCase()===String(selected.dataset.league||'').toUpperCase())
      ||contexts[0];
    if(!context?.team_global_id)return;
    const teamSelect=$('#diag-team');
    const existing=[...teamSelect.options].find(option=>option.value===context.team_global_id);
    if(existing){
      teamSelect.value=context.team_global_id;
      if(context.league_key)teamSelect.dataset.contextLeague=String(context.league_key).toUpperCase();
      return;
    }
    const option=document.createElement('option');
    option.value=context.team_global_id;
    option.textContent=context.team_name||'Squadra del contesto selezionato';
    option.dataset.league=String(context.league_key||league).toUpperCase();
    teamSelect.appendChild(option);
    teamSelect.value=context.team_global_id;
  }
  let searchTimer;
  $('#diag-player-search').addEventListener('input',()=>{
    clearTimeout(searchTimer);
    searchTimer=setTimeout(()=>searchDiagnosticEntities('player','#diag-player-search','#diag-player','Seleziona giocatore'),300);
  });
  $('#diag-player').addEventListener('change',event=>{
    teamSelectionManual=false;
    const selected=event.target.selectedOptions[0];
    const league=selected?.dataset?.league||'';
    if(league)$('#diag-league').value=league;
    applyPlayerContext(league);
  });
  $('#diag-league').addEventListener('change',()=>{
    if(!teamSelectionManual)applyPlayerContext($('#diag-league').value);
  });
  let teamSearchTimer;
  $('#diag-team-search').addEventListener('input',()=>{
    clearTimeout(teamSearchTimer);
    teamSearchTimer=setTimeout(()=>searchDiagnosticEntities('team','#diag-team-search','#diag-team','Seleziona squadra'),300);
  });
  $('#diag-team').addEventListener('change',()=>{teamSelectionManual=!!$('#diag-team').value;});
  $$('.diag-run').forEach(b=>b.addEventListener('click',()=>run(b.dataset.model)));
  $('#diagnostics-all').addEventListener('click',async()=>{
    results.innerHTML='';
    const models=['prediction','bb_rating','future_performance','metric_rating'];
    for(const model of models)await run(model);
  });
  $('#diagnostics-health').addEventListener('click',async()=>{
    try{
      const data=await api('/admin-api/diagnostics/health-check',{method:'POST',body:{}});
      data.checks.forEach(item=>results.insertAdjacentHTML('afterbegin',renderResult({model:'Health',endpoint:item.endpoint,result:item.result,checks:[{label:item.label,ok:item.overall_ok}],overall_ok:item.overall_ok})));
      summary.textContent='Health Check: '+(data.overall_ok?'PASS':'FAIL');
    }catch(e){toast(e.message,'error');}
  });
}

async function renderHealth(){
  async function refresh(){
    const d=await api('/admin-api/api-health');
    const live=!!d.live?.ok,ready=!!d.ready?.ok,bb=d.bb_rating||{};
    const bbStatus=runtimeStatusMeta(bb.loaded,d.diagnostics_available);
    const uncertaintyStatus=runtimeStatusMeta(bb.uncertainty_loaded,d.diagnostics_available);
    $('#top-api').textContent=live?'● V2':'● OFFLINE';
    $('#top-api').className=live?'meta-ok':'';
    $('#health-kpis').innerHTML=[
      kpi('⌘','API process',live?'Online':'Offline',`<span class="dot ${live?'green':'red'}"></span>/health/live`,'green'),
      kpi('✓','Inference ready',ready?'Ready':'Not ready',`<span class="dot ${ready?'green':'yellow'}"></span>/health/ready`),
      kpi('◆','BB-Rating',bbStatus.label,uncertaintyStatus.markup,'violet'),
      kpi('↗','Internal base',d.base_url||'—','<span>Docker network</span>','violet'),
      kpi('⬡','API contract','V2','<span>server-to-server</span>','orange')
    ].join('');
    $('#health-checks').innerHTML=[['Live endpoint',d.live],['Readiness endpoint',d.ready]].map(([name,x])=>`<div class="health-item"><div class="health-copy"><strong>${esc(name)}</strong><span>${esc(x?.error||JSON.stringify(x?.body||{}).slice(0,160))}</span></div><span class="status ${x?.ok?'ok':'danger'}">${x?.ok?'✓ OK':'× KO'}</span></div>`).join('');
    $('#health-endpoints').innerHTML=(d.endpoints||[]).map(e=>`<div class="endpoint-item"><code>${esc(e)}</code><span class="registry-badge">V2</span></div>`).join('');
  }
  $('#refresh-health').addEventListener('click',()=>refresh().catch(e=>toast(e.message,'error')));
  await refresh();
}

async function renderAudit(){async function refresh(){const d=await api('/admin-api/audit?limit=200');const rows=d.entries||[];$('#audit-body').innerHTML=rows.length?rows.map(r=>`<tr><td>${esc(r.ts||'—')}</td><td><strong>${esc(r.action||'—')}</strong></td><td>${esc(r.actor||'—')}</td><td>${esc(r.target||'—')}</td><td>${esc(r.details||'')}</td></tr>`).join(''):'<tr><td colspan="5" class="muted-inline">Nessun evento audit disponibile.</td></tr>';}$('#refresh-audit').addEventListener('click',()=>refresh().catch(e=>toast(e.message,'error')));await refresh();}

async function renderSettings(){const d=await api('/admin-api/settings');$('#runtime-settings').innerHTML=Object.entries(d.runtime||{}).map(([k,v])=>`<div class="settings-row"><span>${esc(k.replaceAll('_',' '))}</span><strong>${esc(v??'—')}</strong></div>`).join('');$('#promotion-settings').innerHTML=Object.entries(d.promotion_gates||{}).map(([k,v])=>`<div class="settings-row"><span>${esc(k.replaceAll('_',' '))}</span><strong>${esc(v)}</strong></div>`).join('');$('#password-form').addEventListener('submit',async ev=>{ev.preventDefault();const body=Object.fromEntries(new FormData(ev.currentTarget).entries());const btn=$('button',ev.currentTarget);btn.disabled=true;try{await api('/admin-api/settings/password',{method:'POST',body});toast('Password aggiornata. Effettua nuovamente il login.');showLogin();}catch(e){toast(e.message,'error');btn.disabled=false;}});}

$('#login-form').addEventListener('submit',async ev=>{ev.preventDefault();const error=$('#login-error'),button=$('button',ev.currentTarget);error.textContent='';button.disabled=true;try{const d=await api('/admin-api/login',{method:'POST',body:{username:$('#login-username').value,password:$('#login-password').value}});await enterBackOffice(d.user);}catch(e){error.textContent=e.message;}finally{button.disabled=false;}});
$('#logout-btn').addEventListener('click',async()=>{try{await api('/admin-api/logout',{method:'POST',body:{}});}catch(_){}showLogin();});
$$('.nav-item').forEach(b=>b.addEventListener('click',()=>navigate(b.dataset.page)));

(async function boot(){try{const s=await api('/admin-api/session');await enterBackOffice(s.user);}catch(_){showLogin();}})();


async function renderAiJobs(){
  const errorNode=$('#ai-jobs-error');
  const scheduleForm=$('#ai-jobs-schedule-form');
  const intervalField=$('#ai-schedule-interval-field');
  const intervalInput=scheduleForm?.interval_hours;
  const dailyTimeField=$('#ai-schedule-daily-time-field');
  const dailyTimeInput=scheduleForm?.daily_time;
  const leagueField=$('#ai-schedule-league-field');
  const leaguePicker=$('#ai-schedule-league-picker');
  const leagueToggle=$('#ai-schedule-league-toggle');
  const leagueSummary=$('#ai-schedule-league-summary');
  const leagueOptions=$('#ai-schedule-league-options');

  const setLeagueDropdownOpen=open=>{
    if(!leagueOptions||!leagueToggle)return;
    leagueOptions.classList.toggle('hidden',!open);
    leagueToggle.setAttribute('aria-expanded',String(open));
  };
  leagueToggle?.addEventListener('click',()=>{
    setLeagueDropdownOpen(leagueOptions.classList.contains('hidden'));
  });
  leaguePicker?.addEventListener('keydown',event=>{
    if(event.key==='Escape'){
      setLeagueDropdownOpen(false);
      leagueToggle?.focus();
    }
  });
  // Bind one delegated outside-click handler for all future mounts of this template.
  if(!window.__aiScheduleLeagueOutsideClickBound){
    document.addEventListener('click',event=>{
      const picker=document.querySelector('#ai-schedule-league-picker');
      const options=document.querySelector('#ai-schedule-league-options');
      const toggle=document.querySelector('#ai-schedule-league-toggle');
      if(picker&&!picker.contains(event.target)){
        options?.classList.add('hidden');
        toggle?.setAttribute('aria-expanded','false');
      }
    });
    window.__aiScheduleLeagueOutsideClickBound=true;
  }

  const selectedLeagues=()=>{
    const allBox=$('#ai-schedule-all-leagues');
    if(allBox?.checked)return ['ALL'];
    return $$('input[name="schedule_league"]:checked',leagueOptions).map(input=>input.value);
  };
  const syncLeagueSelection=()=>{
    const allBox=$('#ai-schedule-all-leagues');
    const boxes=$$('input[name="schedule_league"]',leagueOptions);
    if(!allBox)return;
    boxes.forEach(input=>{input.disabled=allBox.checked;});
    const selected=boxes.filter(input=>input.checked).map(input=>input.value);
    if(leagueSummary){
      leagueSummary.textContent=allBox.checked?'Tutte':selected.length===1?selected[0]:selected.length+' leghe selezionate';
      if(!allBox.checked&&!selected.length)leagueSummary.textContent='Seleziona leghe';
    }
  };
  const loadScheduleOptions=async(preserveSelection=false)=>{
    const previousSelection=preserveSelection?selectedLeagues():['ALL'];
    const data=await api('/admin-api/scheduler/options');
    const leagues=[...new Set((data.leagues||[]).map(value=>String(value).trim().toUpperCase()).filter(Boolean))].sort();
    if(!leagueOptions)return;
    const allSelected=previousSelection.includes('ALL')||previousSelection.length===0;
    leagueOptions.innerHTML=
      '<label class="schedule-league-option schedule-league-all"><input id="ai-schedule-all-leagues" type="checkbox" '+(allSelected?'checked':'')+'> <span><strong>Tutte</strong><small>Tutte le leghe attualmente presenti</small></span></label>'+
      leagues.map(league=>'<label class="schedule-league-option"><input type="checkbox" name="schedule_league" value="'+esc(league)+'" '+(!allSelected&&previousSelection.includes(league)?'checked':'')+'> <span><strong>'+esc(league)+'</strong></span></label>').join('');
    $('#ai-schedule-all-leagues')?.addEventListener('change',()=>{
      if($('#ai-schedule-all-leagues')?.checked){
        $$('input[name="schedule_league"]',leagueOptions).forEach(input=>{input.checked=false;});
      }
      syncLeagueSelection();
    });
    $$('input[name="schedule_league"]',leagueOptions).forEach(input=>input.addEventListener('change',()=>{
      if(input.checked&&$('#ai-schedule-all-leagues'))$('#ai-schedule-all-leagues').checked=false;
      syncLeagueSelection();
    }));
    syncLeagueSelection();
  };
  const syncScheduleFields=()=>{
    const task=scheduleForm?.task_key.value||'';
    const needsLeague=['refresh_simulation_sources','refresh_scenario_serving','refresh_training_serving'].includes(task);
    if(leagueField)leagueField.classList.toggle('hidden',!needsLeague);
    if(!needsLeague)setLeagueDropdownOpen(false);
    const daily=scheduleForm?.schedule_mode.value==='daily';
    if(intervalField)intervalField.classList.toggle('hidden',daily);
    if(intervalInput)intervalInput.required=!daily;
    if(dailyTimeField)dailyTimeField.classList.toggle('hidden',!daily);
    if(dailyTimeInput)dailyTimeInput.required=daily;
  };
  const taskFields=()=>{
    const task=scheduleForm.task_key.value;
    const params={};
    if(['refresh_context_seasonal','refresh_simulation_sources','refresh_scenario_serving','refresh_training_serving'].includes(task)){
      params.season=Number(scheduleForm.season.value);
    }
    if(['refresh_simulation_sources','refresh_scenario_serving','refresh_training_serving'].includes(task)){
      params.leagues=selectedLeagues();
    }
    return params;
  };
  const refreshSchedules=async()=>{
    const data=await api('/admin-api/scheduler/jobs');
    $('#ai-jobs-schedule-list').innerHTML=(data.jobs||[]).map(job=>{
      const parameters=job.parameters&&typeof job.parameters==='object'?job.parameters:{};
      const leagueSummary=Array.isArray(parameters.leagues)?(parameters.leagues.includes('ALL')?'Tutte le leghe':parameters.leagues.join(', ')):(parameters.league||'');
      const compSummary=parameters.competition?' · legacy '+esc(parameters.competition):' · tutte le competizioni presenti';
      const paramsSummary=leagueSummary?' · '+esc(leagueSummary)+compSummary:'';
      const status=job.last_status||'programmato';
      const error=job.last_error?' · '+esc(job.last_error):'';
      const cadence=job.schedule_mode==='daily'
        ?'ogni giorno alle '+esc(String(job.daily_time||'—').slice(0,5))+' (Europe/Rome)'
        :'ogni '+esc(Math.round(job.interval_minutes/60))+' h';
      const dateFrom=job.start_date?' · dal '+esc(new Date(String(job.start_date).slice(0,10)+'T00:00:00').toLocaleDateString('it-IT')):'';
      const dateTo=job.end_date?' · fino al '+esc(new Date(String(job.end_date).slice(0,10)+'T00:00:00').toLocaleDateString('it-IT')):'';
      const next=job.next_run_at?new Date(job.next_run_at).toLocaleString('it-IT',{timeZone:'Europe/Rome'}):'—';
      return '<div class="summary-row schedule-job-row"><span><strong>'+esc(job.name)+'</strong><br><small>'+esc(job.task_key)+' · '+cadence+dateFrom+dateTo+paramsSummary+' · prossimo: '+esc(next)+error+'</small></span><span class="schedule-job-actions"><strong>'+esc(status)+'</strong> <label class="schedule-switch" title="'+(job.enabled?'Disattiva pianificazione':'Attiva pianificazione')+'"><input type="checkbox" data-toggle-schedule="'+job.job_id+'" '+(job.enabled?'checked':'')+' aria-label="'+(job.enabled?'Disattiva':'Attiva')+' '+esc(job.name)+'"><span class="schedule-switch-track" aria-hidden="true"></span></label> <button class="btn btn-danger btn-small" data-delete-schedule="'+job.job_id+'">Elimina</button></span></div>';
    }).join('')||'<p class="microcopy">Nessuna pianificazione configurata.</p>';
    $('#ai-jobs-run-history').innerHTML=(data.runs||[]).map(run=>{
      const details=run.result&&typeof run.result==='object'?run.result:{};
      const count=details.contexts_total!==undefined?' · '+(details.contexts_completed||0)+'/'+details.contexts_total+' contesti':'';
      return '<div class="summary-row"><span>'+esc(run.task_key)+' · '+esc(run.started_at||'—')+count+'</span><strong>'+esc(run.status)+(run.error?' · '+esc(run.error):'')+'</strong></div>';
    }).join('')||'<p class="microcopy">Nessuna esecuzione registrata.</p>';
    $$('[data-toggle-schedule]').forEach(toggle=>toggle.addEventListener('change',async()=>{
      const requested=toggle.checked;
      toggle.disabled=true;
      try{
        await api('/admin-api/scheduler/jobs/'+toggle.dataset.toggleSchedule+'/toggle',{method:'POST',body:{}});
        await refreshSchedules();
      }catch(e){
        toggle.checked=!requested;
        toggle.disabled=false;
        toast(e.message,'error');
      }
    }));
    $$('[data-delete-schedule]').forEach(button=>button.addEventListener('click',async()=>{
      if(!confirm('Eliminare questa pianificazione?'))return;
      button.disabled=true;
      try{await api('/admin-api/scheduler/jobs/'+button.dataset.deleteSchedule,{method:'DELETE'});await refreshSchedules();}
      catch(e){toast(e.message,'error');button.disabled=false;}
    }));
  };
  $('#ai-jobs-schedule-refresh')?.addEventListener('click',()=>refreshSchedules().catch(e=>toast(e.message,'error')));
  $('#ai-jobs-refresh')?.addEventListener('click',()=>Promise.all([refreshSchedules(),loadScheduleOptions(true)]).catch(e=>toast(e.message,'error')));
  scheduleForm?.task_key.addEventListener('change',syncScheduleFields);
  scheduleForm?.schedule_mode.addEventListener('change',syncScheduleFields);
  scheduleForm?.addEventListener('submit',async event=>{
    event.preventDefault();
    const task=scheduleForm.task_key.value;
    const parameters=taskFields();
    const scheduleMode=scheduleForm.schedule_mode.value;
    const startDate=scheduleForm.start_date.value||null;
    const endDate=scheduleForm.end_date.value||null;
    if(scheduleMode==='daily'&&!scheduleForm.daily_time.value){toast('Seleziona l’orario giornaliero','error');return;}
    if(startDate&&endDate&&endDate<startDate){toast('La data fine deve essere uguale o successiva alla data inizio','error');return;}
    const intervalHours=Number(scheduleForm.interval_hours.value);
    if(['refresh_context_seasonal','refresh_simulation_sources','refresh_scenario_serving','refresh_training_serving'].includes(task)){
      if(!Number.isInteger(parameters.season)||parameters.season<2000||parameters.season>2100){toast('Seleziona una stagione valida','error');return;}
    }
    if(['refresh_simulation_sources','refresh_scenario_serving','refresh_training_serving'].includes(task)&&!parameters.leagues?.length){
      toast('Seleziona Tutte le leghe oppure almeno una lega','error');return;
    }
    const button=$('button[type="submit"]',scheduleForm);
    button.disabled=true;
    try{
      await api('/admin-api/scheduler/jobs',{method:'POST',body:{
        name:scheduleForm.elements.namedItem('name').value.trim(),task_key:task,
        interval_minutes:scheduleMode==='daily'?1440:intervalHours*60,
        schedule_mode:scheduleMode,
        daily_time:scheduleMode==='daily'?scheduleForm.daily_time.value:null,
        start_date:startDate,end_date:endDate,
        enabled:scheduleForm.enabled.checked,
        parameters
      }});
      toast('Pianificazione salvata');
      scheduleForm.reset();
      scheduleForm.interval_hours.value='24';
      await loadScheduleOptions();
      syncScheduleFields();
      await refreshSchedules();
    }catch(e){toast('Salvataggio pianificazione non riuscito: '+e.message,'error');}
    finally{button.disabled=false;}
  });
  try{
    await loadScheduleOptions();
    syncScheduleFields();
    await refreshSchedules();
  }catch(e){
    if(errorNode)errorNode.textContent='Scheduler non disponibile: verifica la connessione PostgreSQL e i permessi sulle tabelle canoniche. '+e.message;
  }
}



// ---------------------------------------------------------------- Scouting configuration (admin)
const SC={ov:null,draft:null,scope:'global',report:null,previewRows:null};
const scClone=v=>JSON.parse(JSON.stringify(v));
const scDirty=()=>JSON.stringify(SC.draft)!==JSON.stringify({global:SC.ov.config.global,overrides:SC.ov.config.overrides});
const scSpec=k=>SC.ov.specs.find(s=>s.key===k);
function scEffective(key){
  const d=scSpec(key).default;
  const g=SC.draft.global[key]??d;
  if(SC.scope==='global')return {value:g,inherited:false,base:g};
  const o=(SC.draft.overrides[SC.scope]||{})[key];
  return {value:o??g,inherited:o===undefined,base:g};
}
function scSetValue(key,raw){
  const spec=scSpec(key);const num=raw===''?NaN:Number(raw);
  if(Number.isNaN(num))return;
  if(SC.scope==='global'){if(num===spec.default)delete SC.draft.global[key];else SC.draft.global[key]=num;}
  else{(SC.draft.overrides[SC.scope]=SC.draft.overrides[SC.scope]||{})[key]=num;}
}
function scScopeLabel(s){return s==='global'?'Globale (tutte le leghe)':s.replace(':',' · ');}
function scLeagueOptions(withAll){
  const leagues=SC.ov.catalog.leagues||[];
  return (withAll?'<option value="">Tutte le leghe</option>':'')+leagues.map(l=>`<option value="${esc(l.league_key)}">${esc(l.name)} (${esc(l.league_key)})</option>`).join('');
}
function scCompetitionOptions(){
  const list=(SC.ov.catalog.competitions||[]).length?SC.ov.catalog.competitions:['RS','PO'];
  return list.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join('');
}
function scDrawMeta(){
  const c=SC.ov.config;
  $('#sc-meta').innerHTML=
    kpi('<i class="ph ph-git-branch"></i>','Versione attiva',c.version?('v'+c.version):'Default',esc(SC.ov.status==='invalid_file_using_defaults'?'file non valido: usati i default':(c.updated_at?('aggiornata '+c.updated_at.slice(0,16).replace('T',' ')+' da '+(c.updated_by||'—')):'nessuna versione salvata')))+
    kpi('<i class="ph ph-globe"></i>','Valori globali personalizzati',Object.keys(SC.draft.global).length,'rispetto ai default')+
    kpi('<i class="ph ph-map-pin"></i>','Ambiti lega/competizione',Object.keys(SC.draft.overrides).length,'override attivi')+
    kpi('<i class="ph ph-pencil-simple"></i>','Modifiche',scDirty()?'Non salvate':'Nessuna',scDirty()?'salva per applicarle':'allineato al server',scDirty()?'orange':'green');
}
function scDrawScope(){
  const scopes=['global',...Object.keys(SC.draft.overrides)];
  const catalog=SC.ov.catalog;
  const leagueInput=catalog.data_loaded&&catalog.leagues.length
    ?`<select id="sc-new-league">${scLeagueOptions(false)}</select>`
    :'<input id="sc-new-league" placeholder="LEGA, es. LBA">';
  const compInput=catalog.data_loaded?`<select id="sc-new-comp">${scCompetitionOptions()}</select>`:'<input id="sc-new-comp" placeholder="RS" value="RS">';
  $('#sc-scope').innerHTML=
    `<label>Ambito in modifica<select id="sc-scope-select">${scopes.map(s=>`<option value="${esc(s)}" ${s===SC.scope?'selected':''}>${esc(scScopeLabel(s))}</option>`).join('')}</select></label>
     <div class="button-row" style="align-items:flex-end">
       <button id="sc-reset-scope" class="btn btn-secondary btn-small">${SC.scope==='global'?'Ripristina tutti i default':'Elimina questo ambito'}</button>
     </div>
     <label>Nuovo ambito: lega${leagueInput}</label>
     <label>Competizione<span style="display:flex;gap:8px">${compInput}<button id="sc-add-scope" class="btn btn-secondary btn-small">Aggiungi</button></span></label>`;
  $('#sc-scope-select').addEventListener('change',e=>{SC.scope=e.target.value;scDrawScope();scDrawParams();});
  $('#sc-reset-scope').addEventListener('click',()=>{
    if(SC.scope==='global')SC.draft.global={};else{delete SC.draft.overrides[SC.scope];SC.scope='global';}
    scDrawAll();
  });
  $('#sc-add-scope').addEventListener('click',()=>{
    const league=($('#sc-new-league').value||'').trim().toUpperCase(),comp=($('#sc-new-comp').value||'').trim().toUpperCase();
    if(!league||!comp){toast('Indica lega e competizione','error');return;}
    const key=`${league}:${comp}`;SC.draft.overrides[key]=SC.draft.overrides[key]||{};SC.scope=key;scDrawAll();
  });
}
function scDrawParams(){
  const groups=[...new Set(SC.ov.specs.map(s=>s.group))];
  const isScope=SC.scope!=='global';
  $('#sc-params').innerHTML=(isScope?'<p class="microcopy">Spunta «personalizza» per un parametro: gli altri restano uguali al valore globale.</p>':'')+groups.map(g=>
    `<div class="sc-group">${esc(g)}</div><div class="sc-params">`+SC.ov.specs.filter(s=>s.group===g).map(spec=>{
      const e=scEffective(spec.key);
      const custom=isScope&&!e.inherited;
      return `<div class="sc-field ${isScope&&e.inherited?'inherited':''}">
        <label>${esc(spec.label)}<input type="number" data-key="${esc(spec.key)}" value="${esc(e.value)}" min="${esc(spec.min)}" max="${esc(spec.max)}" step="${esc(spec.step)}" ${isScope&&e.inherited?'disabled':''}></label>
        ${isScope?`<label class="sc-inherit"><input type="checkbox" data-custom="${esc(spec.key)}" ${custom?'checked':''}> personalizza (globale: ${esc(e.base)})</label>`:`<small>default ${esc(spec.default)}</small>`}
        <small>${esc(spec.help)}</small></div>`;}).join('')+'</div>').join('');
  $$('#sc-params input[data-key]').forEach(input=>input.addEventListener('change',e=>{scSetValue(e.target.dataset.key,e.target.value);scDrawMeta();}));
  $$('#sc-params input[data-custom]').forEach(box=>box.addEventListener('change',e=>{
    const key=e.target.dataset.custom;
    if(e.target.checked){SC.draft.overrides[SC.scope][key]=scEffective(key).base;}
    else{delete SC.draft.overrides[SC.scope][key];}
    scDrawMeta();scDrawParams();
  }));
}
function scDrawHistory(){
  const rows=SC.ov.history||[];
  $('#sc-history').innerHTML=rows.length?`<table><thead><tr><th>Versione</th><th>Data</th><th>Autore</th><th>Ambiti</th><th>Nota</th><th></th></tr></thead><tbody>`+rows.map(r=>
    `<tr><td>v${esc(r.version)}</td><td>${esc((r.updated_at||'').slice(0,16).replace('T',' '))}</td><td>${esc(r.updated_by||'—')}</td><td>${esc((r.scopes||[]).join(', ')||'globale')}</td><td>${esc(r.note||'')}</td><td>${r.version===SC.ov.config.version?'<span class="muted-inline">attiva</span>':`<button class="btn btn-secondary btn-small" data-rollback="${esc(r.version)}">Ripristina</button>`}</td></tr>`).join('')+'</tbody></table>'
    :'<div class="empty-state"><strong>Nessuna versione salvata</strong><p>Si usano i valori di default.</p></div>';
  $$('#sc-history [data-rollback]').forEach(b=>b.addEventListener('click',async()=>{
    if(scDirty()){toast('Salva o scarta prima le modifiche in corso','error');return;}
    try{SC.ov=await api('/admin-api/scouting/config/rollback',{method:'POST',body:{version:Number(b.dataset.rollback)}});scReset();toast('Versione ripristinata come nuova versione');}catch(e){toast(e.message,'error');}
  }));
}
function scDrawCalibForm(){
  const c=SC.ov.catalog;const year=new Date().getFullYear();
  $('#sc-calib-form').innerHTML=
    `<label>Lega<select id="sc-cal-league">${c.data_loaded?scLeagueOptions(true):'<option value="">Carica prima i dati</option>'}</select></label>
     <label>Competizione<select id="sc-cal-comp">${scCompetitionOptions()}</select></label>
     <label>Prima stagione di partenza<input id="sc-cal-min" type="number" min="2000" max="2100" value="${year-5}"></label>
     <label>Ultima stagione di partenza<input id="sc-cal-max" type="number" min="2000" max="2100" value="${year-1}"></label>
     <button id="sc-cal-start" class="btn btn-primary span-2" ${c.data_loaded?'':'disabled'}>Calibra da storico</button>`;
  $('#sc-cal-start').addEventListener('click',async()=>{
    try{
      SC.ov=await api('/admin-api/scouting/calibrate',{method:'POST',body:{league_key:$('#sc-cal-league').value||null,competition:$('#sc-cal-comp').value,min_season:Number($('#sc-cal-min').value),max_season:Number($('#sc-cal-max').value)}});
      scDrawCalib();scPollCalibration();
    }catch(e){toast(e.message,'error');}
  });
}
function scPct(v){return v===null||v===undefined?'—':Number(v).toFixed(2);}
function scDrawCalib(){
  const job=SC.ov.job||{};
  $('#sc-calib-job').innerHTML=job.status&&job.status!=='idle'?`<div class="job-panel"><div class="job-head"><div><div class="job-status">${esc(job.stage||job.status)}</div><div class="job-message">${esc(job.error||job.message||'')}</div></div></div>${progressMarkup(job)}</div>`:'';
  const r=job.status==='completed'?SC.ov.report:null;
  if(!r){$('#sc-calib-report').innerHTML='';return;}
  const sg=r.suggested||{};
  const scope=(r.league_key?`${r.league_key}:${r.competition}`:'global');
  const scopes=[...new Set([scope,'global',...Object.keys(SC.ov.config.overrides)])];
  $('#sc-calib-report').innerHTML=
    `<div class="config-grid">
      <div class="config-item"><span>Campioni</span><strong>${esc(r.samples)}</strong></div>
      <div class="config-item"><span>Spearman BB osservato</span><strong>${scPct(r.component_spearman?.observed_bb_vs_next_bb_rating)}</strong></div>
      <div class="config-item"><span>Spearman blend</span><strong>${scPct(r.component_spearman?.blend_vs_next_bb_rating)}</strong></div></div>
     ${Object.keys(sg).length?`<div class="sc-group">Valori proposti</div>${summaryRows(Object.entries(sg).map(([k,v])=>[scSpec(k)?.label||k,v]))}`:'<p class="microcopy">Campioni insufficienti: nessun valore proposto, restano quelli attuali.</p>'}
     ${(r.tier_precision||[]).length?`<div class="sc-group">Precisione per tier</div><table><thead><tr><th>Tier</th><th>Giocatori</th><th>Restano nel top 35% l'anno dopo</th><th>BB-Rating medio S+1</th></tr></thead><tbody>${r.tier_precision.map(t=>`<tr><td>${esc(t.tier)}</td><td>${esc(t.players)}</td><td>${(t.hit_rate_top_35pct_next_season*100).toFixed(0)}%</td><td>${esc(t.mean_next_season_bb_rating)}</td></tr>`).join('')}</tbody></table>`:''}
     ${Object.keys(sg).length?`<div class="form-grid" style="margin-top:14px"><label>Applica a<select id="sc-apply-scope">${scopes.map(s=>`<option value="${esc(s)}">${esc(scScopeLabel(s))}</option>`).join('')}</select></label><button id="sc-apply" class="btn btn-primary" style="align-self:end">Applica la proposta</button></div>`:''}`;
  const apply=$('#sc-apply');
  if(apply)apply.addEventListener('click',async()=>{
    if(scDirty()){toast('Salva o scarta prima le modifiche in corso','error');return;}
    try{SC.ov=await api('/admin-api/scouting/calibrate/apply',{method:'POST',body:{scope:$('#sc-apply-scope').value,base_version:SC.ov.config.version}});scReset();toast('Calibrazione applicata come nuova versione');}catch(e){toast(e.message,'error');}
  });
}
function scPollCalibration(){
  clearTimeout(App.scoutingTimer);
  const status=(SC.ov.job||{}).status;
  if(!['queued','running'].includes(status))return;
  App.scoutingTimer=setTimeout(async()=>{
    try{
      const job=await api('/admin-api/scouting/calibrate');
      SC.ov.job={...job,report:undefined};SC.ov.report=job.report;
      scDrawCalib();
      if(['queued','running'].includes(job.status))scPollCalibration();
    }catch(e){if(e?.name!=='AbortError')toast(e.message,'error');}
  },2000);
}
function scDrawPreviewForm(){
  const c=SC.ov.catalog;
  $('#sc-preview-form').innerHTML=
    `<label>Lega<select id="sc-pv-league">${c.data_loaded?scLeagueOptions(true):'<option value="">Carica prima i dati</option>'}</select></label>
     <label>Competizione<select id="sc-pv-comp">${scCompetitionOptions()}</select></label>
     <label>Stagione<input id="sc-pv-season" type="number" min="2000" max="2100" value="${new Date().getFullYear()-1}"></label>
     <label>Archetipo<input id="sc-pv-arch" placeholder="playmaker"></label>
     <label>Nazionalità<input id="sc-pv-nat" placeholder="ITA"></label>
     <label>Età massima<input id="sc-pv-age" type="number" min="15" max="50" placeholder="30"></label>
     <button id="sc-pv-run" class="btn btn-primary span-2" ${c.data_loaded?'':'disabled'}>Esegui anteprima</button>`;
  $('#sc-pv-run').addEventListener('click',scRunPreview);
}
async function scRunPreview(){
  const btn=$('#sc-pv-run');btn.disabled=true;
  const val=id=>($(id).value||'').trim();
  try{
    const body={league_key:val('#sc-pv-league')||null,competition:val('#sc-pv-comp'),season:Number(val('#sc-pv-season')),archetype:val('#sc-pv-arch')||null,nationality:val('#sc-pv-nat')||null,max_age:val('#sc-pv-age')?Number(val('#sc-pv-age')):null,global:SC.draft.global,overrides:SC.draft.overrides};
    const d=await api('/admin-api/scouting/preview',{method:'POST',body});
    const cfg=d.support?.scouting_config||{};
    $('#sc-preview-result').innerHTML=(d.candidates||[]).length?
      `<p class="microcopy">Configurazione usata: ${esc(cfg.source||'—')} (anteprima, non salvata).</p><table><thead><tr><th>Giocatore</th><th>Lega</th><th>Età</th><th>Ruolo</th><th>Ranking</th><th>BB-Rating</th><th>Tier</th><th>Simili</th></tr></thead><tbody>`+d.candidates.map(c=>`<tr><td>${esc(c.player)}</td><td>${esc(c.league)}</td><td>${esc(c.age??'—')}</td><td>${esc(c.position||'—')}</td><td>${esc(c.ranking_score??'—')}</td><td>${esc(c.bb_rating??'—')}</td><td>${esc(c.tier)}</td><td>${esc((c.comparables||[]).join(', ')||'—')}</td></tr>`).join('')+'</tbody></table>'
      :'<div class="empty-state"><strong>Nessun candidato</strong><p>Allarga i filtri.</p></div>';
  }catch(e){toast(e.message,'error');}finally{btn.disabled=false;}
}
function scDrawAll(){scDrawMeta();scDrawScope();scDrawParams();scDrawHistory();scDrawCalibForm();scDrawCalib();scDrawPreviewForm();}
function scReset(){SC.draft={global:scClone(SC.ov.config.global),overrides:scClone(SC.ov.config.overrides)};if(SC.scope!=='global'&&!SC.draft.overrides[SC.scope])SC.scope='global';scDrawAll();scPollCalibration();}
function doseResponseMarkup(report){
  if(!report||!Array.isArray(report.contexts)||!report.contexts.length)return '';
  const fmt=(v)=>v===null||v===undefined?'—':String(v);
  const cell=(e)=>{
    if(!e)return '—';
    if(!e.available)return '<span class="microcopy">'+esc(e.reason||'non disponibile')+'</span>';
    const ci=e.confidence_interval_95||[];
    return esc(fmt(e.effect_per_0_10_dose_bb_rating_points))+' ['+esc(fmt(ci[0]))+'; '+esc(fmt(ci[1]))+']'+(e.ci_excludes_zero?' ●':'')+(e.linearity_flag?' ⚠':'');
  };
  const sum=(label,s)=>s&&s.available?'<div class="summary-row"><span>'+esc(label)+'</span><strong>'+esc(fmt(s.effect_per_0_10_dose_bb_rating_points))+' ['+esc(fmt((s.confidence_interval_95||[])[0]))+'; '+esc(fmt((s.confidence_interval_95||[])[1]))+'] · '+esc(String(s.contexts))+' contesti · I² '+esc(fmt(s.heterogeneity_i2))+'</strong></div>':'<div class="summary-row"><span>'+esc(label)+'</span><strong>non disponibile</strong></div>';
  return '<div class="job-message"><strong>Dose-risposta (informativa, non blocca la promozione)</strong>: effetto sul cambio di BB-Rating per +0.10 di dose; ● = IC95% esclude lo zero, ⚠ = relazione non lineare.</div><div class="summary-list">'+sum('Uscite (sintesi)',report.summary_exit)+sum('Arrivi (sintesi)',report.summary_arrival)+'</div><div class="table-shell"><table><thead><tr><th>Lega · competizione</th><th>Uscite</th><th>Arrivi</th><th>Righe / squadre</th></tr></thead><tbody>'+report.contexts.map(c=>'<tr><td>'+esc((c.league_key||'')+' · '+(c.competition||''))+'</td><td>'+cell(c.exit_dose)+'</td><td>'+cell(c.arrival_dose)+'</td><td>'+esc(fmt(c.exit_dose&&c.exit_dose.rows)+' / '+fmt(c.exit_dose&&c.exit_dose.team_clusters))+'</td></tr>').join('')+'</tbody></table></div>';
}
function dataFunnelMarkup(funnels){
  if(!Array.isArray(funnels)||!funnels.length)return '';
  const cols=[['player_season_rows','Righe giocatore-stagione'],['with_canonical_identity','Con identità'],['with_at_least_10_games','≥10 partite'],['with_usable_bb_rating','Con BB-Rating'],['rated_in_two_consecutive_seasons','2 stagioni consecutive'],['rated_in_three_consecutive_seasons','3 consecutive'],['rated_in_four_consecutive_seasons','4 consecutive'],['team_switch_transitions','Cambi squadra'],['stable_team_transitions','Squadra stabile']];
  const value=(f,key)=>{const st=(f.stages||[]).find(x=>x.stage===key);return st?(st.rows??'—'):'—';};
  return '<div class="job-message"><strong>Imbuto dati per lega e competizione</strong> (dove si perdono le righe prima dei gate)</div><div class="table-shell"><table><thead><tr><th>Lega · competizione</th>'+cols.map(c=>'<th>'+esc(c[1])+'</th>').join('')+'<th>Squadre di partenza/arrivo (cambi)</th></tr></thead><tbody>'+funnels.map(f=>'<tr><td>'+esc((f.league_key||'')+' · '+(f.competition||''))+'</td>'+cols.map(c=>'<td>'+esc(value(f,c[0]))+'</td>').join('')+'<td>'+esc((f.switch_distinct_source_teams??'—')+' / '+(f.switch_distinct_destination_teams??'—'))+'</td></tr>').join('')+'</tbody></table></div>';
}
async function renderScouting(){
  SC.ov=await api('/admin-api/scouting/config');SC.scope='global';
  SC.ov.report=SC.ov.report||null;
  scReset();
  $('#sc-save').addEventListener('click',async()=>{
    const btn=$('#sc-save');btn.disabled=true;
    try{
      SC.ov=await api('/admin-api/scouting/config',{method:'PUT',body:{global:SC.draft.global,overrides:SC.draft.overrides,note:$('#sc-note').value,base_version:SC.ov.config.version}});
      $('#sc-note').value='';scReset();toast('Configurazione salvata: attiva dalla prossima richiesta');
    }catch(e){toast(e.message,'error');}finally{btn.disabled=false;}
  });
  $('#sc-discard').addEventListener('click',()=>{scReset();toast('Modifiche scartate');});
}
