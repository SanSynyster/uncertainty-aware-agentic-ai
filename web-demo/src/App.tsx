import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { Activity, ArrowRight, BookOpen, ChevronRight, CircleHelp, Database, FlaskConical, GitCompareArrows, Layers3, Menu, ArrowUpRight, Sparkles, Waypoints, X } from 'lucide-react'
import { eventsFor, getInvestigation, citations, candidateCitationAliases, evidenceForDisplay, titleForScenario, uncertainty } from './utilities/data'
import { strategyLabels, viewLabels } from './types/records'
import type { Strategy, View } from './types/records'
import { ViewErrorBoundary } from './components/ViewErrorBoundary'

const Overview=lazy(()=>import('./views/Overview').then(m=>({default:m.Overview})))
const Investigate=lazy(()=>import('./views/Investigation').then(m=>({default:m.Investigate})))
const Evidence=lazy(()=>import('./views/Investigation').then(m=>({default:m.Evidence})))
const Trace=lazy(()=>import('./views/Investigation').then(m=>({default:m.Trace})))
const Compare=lazy(()=>import('./views/Analysis').then(m=>({default:m.Compare})))
const Uncertainty=lazy(()=>import('./views/Analysis').then(m=>({default:m.Uncertainty})))
const Research=lazy(()=>import('./views/Analysis').then(m=>({default:m.Research})))

const nav: {id: View; icon: typeof Activity}[] = [{id:'overview',icon:Layers3},{id:'investigate',icon:Sparkles},{id:'evidence',icon:Database},{id:'trace',icon:Activity},{id:'compare',icon:GitCompareArrows},{id:'uncertainty',icon:FlaskConical},{id:'research',icon:BookOpen}]

export default function App() {
  const [view,setView]=useState<View>(() => (location.hash.replace('#/','') as View) || 'overview')
  const [scenario,setScenario]=useState<'veyra'|'w3'>('veyra')
  const [strategy,setStrategy]=useState<Strategy>('entity_conditioned')
  const [mobileOpen,setMobileOpen]=useState(false)
  const [eventIndex,setEventIndex]=useState(0)
  const [playing,setPlaying]=useState(false)
  const [evidenceQuery,setEvidenceQuery]=useState('')
  const [roundFilter,setRoundFilter]=useState('all')
  const [citationFilter,setCitationFilter]=useState('all')
  const [evidenceTarget,setEvidenceTarget]=useState<'investigation'|'diagnostic'>('investigation')
  const [traceTarget,setTraceTarget]=useState<'investigation'|'diagnostic'>('investigation')
  useEffect(()=>{const fn=()=>setView((window.location.hash.replace('#/','') as View)||'overview');window.addEventListener('hashchange',fn);window.addEventListener('popstate',fn);return()=>{window.removeEventListener('hashchange',fn);window.removeEventListener('popstate',fn)}},[])
  const active=useMemo(()=>getInvestigation(scenario,strategy),[scenario,strategy])
  useEffect(()=>{if(playing){const id=window.setInterval(()=>setEventIndex(i=>{const events=eventsFor(active.result);if(i+1>=events.length){setPlaying(false);return i}return i+1}),720);return()=>window.clearInterval(id)}},[playing,active.result])
  const navigateTo=(page:View)=>{window.history.pushState(null,'',`#/${page}`);setView(page);setMobileOpen(false)}
  const resetEvidenceFilters=()=>{setEvidenceQuery('');setRoundFilter('all');setCitationFilter('all')}
  const setPage=(page:View)=>{if(page==='evidence'&&evidenceTarget!=='investigation'){setEvidenceTarget('investigation');resetEvidenceFilters()}if(page==='trace')setTraceTarget('investigation');navigateTo(page)}
  const selectScenario=(value:'veyra'|'w3')=>{if(value!==scenario){resetEvidenceFilters();setEvidenceTarget('investigation')}setScenario(value);if(value==='w3')setStrategy('initial_only');setEventIndex(0);setPlaying(false)}
  const events=eventsFor(active.result)
  const evidenceResult=evidenceTarget==='diagnostic'?uncertainty.result:active.result
  const cited=citations(evidenceResult)
  const candidateAliases=candidateCitationAliases(evidenceResult)
  const evidence=evidenceForDisplay(evidenceResult)
  const filteredEvidence=evidence.filter(item=>{
    const q=String(evidenceQuery??'').toLocaleLowerCase(); const text=[item.citation_alias,item.source_title,item.canonical_passage_id,item.evidence_id,item.record?.text].filter(value=>typeof value==='string'||typeof value==='number').join(' ').toLocaleLowerCase()
    return (!q||text.includes(q))&&(roundFilter==='all'||String(item.acquired_in_round)===roundFilter)&&(citationFilter==='all'||(citationFilter==='accepted'?cited.includes(item.citation_alias??''):citationFilter==='candidate'?candidateAliases.includes(item.citation_alias??''):citationFilter==='uncited'?(!cited.includes(item.citation_alias??'')&&!candidateAliases.includes(item.citation_alias??'')):true))
  })
  const openEvidence=(id:string)=>{setEvidenceTarget('investigation');resetEvidenceFilters();setEvidenceQuery(id);navigateTo('evidence')}
  const openDiagnosticEvidence=(id:string)=>{setEvidenceTarget('diagnostic');resetEvidenceFilters();setEvidenceQuery(id);navigateTo('evidence')}
  const openTrace=()=>{setTraceTarget('investigation');navigateTo('trace')}
  const openDiagnosticTrace=()=>{setTraceTarget('diagnostic');navigateTo('trace')}
  const setStrategyFor=(s:Strategy)=>{if(scenario!=='veyra'||strategy!==s){resetEvidenceFilters();setEvidenceTarget('investigation')}setStrategy(s);setScenario('veyra');setEventIndex(0);setPlaying(false)}
  const openInvestigation=(s:Strategy)=>{setStrategyFor(s);setPage('investigate')}
  return <div className="app-shell">
    <aside className={`sidebar ${mobileOpen?'sidebar-open':''}`}>
      <div className="brand"><div className="brand-mark"><Waypoints size={20}/></div><div><strong>UA·AI</strong><span>INVESTIGATION STUDIO</span></div><button className="mobile-close icon-button" aria-label="Close menu" onClick={()=>setMobileOpen(false)}><X size={18}/></button></div>
      <div className="project-chip"><span className="project-dot"/><span>UNCERTAINTY-AWARE AGENTIC AI</span><b>v0.1.0</b></div>
      <div className="nav-caption">WORKSPACE</div>
      <nav aria-label="Main navigation">{nav.map(({id,icon:Icon})=><button key={id} aria-current={view===id?'page':undefined} className={`nav-link ${view===id?'active':''}`} onClick={()=>setPage(id)}><Icon size={17}/><span>{viewLabels[id]}</span>{id==='investigate'&&<span className="nav-live">REC</span>}</button>)}</nav>
      <div className="sidebar-spacer"/>
      <div className="scenario-mini"><div className="mini-label">ACTIVE RECORD</div><div className="scenario-mini-title"><span className="mini-indicator"/>{titleForScenario(scenario)}</div><div className="scenario-mini-sub">{strategyLabels[strategy]} · Qwen3:8b</div><button onClick={()=>setPage('investigate')}>Open replay <ArrowRight size={14}/></button></div>
      <a className="docs-link" href="https://github.com/SanSynyster/uncertainty-aware-agentic-ai" target="_blank" rel="noreferrer"><BookOpen size={16}/><span>Project documentation</span><ArrowUpRight size={14}/></a>
      <div className="sidebar-foot"><span className="foot-led"/> Static replay environment <span>·</span> v0.1.0</div>
    </aside>
    {mobileOpen&&<button className="scrim" aria-label="Close navigation" onClick={()=>setMobileOpen(false)}/>}
    <main className="main-column">
      <header className="topbar"><button className="icon-button mobile-menu" aria-label="Open menu" onClick={()=>setMobileOpen(true)}><Menu size={19}/></button><div className="breadcrumbs"><span>UA·AI</span><ChevronRight size={13}/><strong>{viewLabels[view]}</strong></div><div className="topbar-right"><span className="recorded-pill"><span/> RECORDED DEMO</span><span className="top-sep"/><span className="model-tag">MODEL <b>Qwen3:8b</b></span><button className="icon-button help" aria-label="About this recorded demo" title="This is a static recorded demo"><CircleHelp size={17}/></button></div></header>
      <div className="workspace"><ViewErrorBoundary onRecover={()=>setPage('overview')}><Suspense fallback={<div className="empty-state">Loading local recorded view…</div>}>
        {view==='overview'&&<Overview navigate={setPage} setStrategy={setStrategyFor}/>}
        {view==='investigate'&&<Investigate scenario={scenario} strategy={strategy} active={active} events={events} eventIndex={eventIndex} playing={playing} setScenario={selectScenario} setStrategy={setStrategyFor} setEventIndex={setEventIndex} setPlaying={setPlaying} openEvidence={openEvidence} openTrace={openTrace}/>}
        {view==='evidence'&&<Evidence source={evidenceTarget} scenario={scenario} strategy={strategy} evidence={filteredEvidence} total={evidence.length} query={evidenceQuery} setQuery={setEvidenceQuery} roundFilter={roundFilter} setRoundFilter={setRoundFilter} citationFilter={citationFilter} setCitationFilter={setCitationFilter} setScenario={selectScenario} setStrategy={setStrategyFor}/>}
        {view==='trace'&&<Trace recordSource={traceTarget==='diagnostic'?'Requirement diagnostic export':'Investigation comparison export'} scenarioLabel={traceTarget==='diagnostic'?'Veyra route · Requirement diagnostic':titleForScenario(scenario)} strategyLabel={traceTarget==='diagnostic'?'Requirement-guided diagnostic':strategyLabels[strategy]} result={traceTarget==='diagnostic'?uncertainty.result:active.result} events={eventsFor(traceTarget==='diagnostic'?uncertainty.result:active.result)} openEvidence={traceTarget==='diagnostic'?openDiagnosticEvidence:openEvidence}/>}
        {view==='compare'&&<Compare openEvidence={openEvidence} setStrategy={openInvestigation} openTrace={openTrace}/>}
        {view==='uncertainty'&&<Uncertainty openEvidence={openDiagnosticEvidence} openTrace={openDiagnosticTrace}/>}
        {view==='research'&&<Research/>}
      </Suspense></ViewErrorBoundary></div>
      <footer className="statusbar"><span><span className="status-led"/> LOCAL FIXTURE SET LOADED</span><span>NO LIVE INFERENCE <i/> RECORDED MEASUREMENTS <i/> STATIC BUILD</span></footer>
    </main>
  </div>
}


