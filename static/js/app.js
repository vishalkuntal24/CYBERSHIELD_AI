const $=(s,r=document)=>r.querySelector(s);
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
const CSRF=()=>(document.querySelector('meta[name=csrf-token]')||{}).content||'';
async function api(path,opt){opt=Object.assign({credentials:'same-origin'},opt||{});if((opt.method||'GET').toUpperCase()!=='GET')opt.headers=Object.assign({},opt.headers||{},{'X-CSRF-Token':CSRF()});
  const r=await fetch(path,opt);let d={};try{d=await r.json()}catch(e){}
  if(r.status===401){location.href='/login?next='+encodeURIComponent(location.pathname);throw new Error('Please sign in.')}
  if(!r.ok)throw new Error(d.error||'Request failed ('+r.status+')');return d}
const post=(p,b)=>api(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
const COL={SAFE:'#2ee59d',SUSPICIOUS:'#ffb84a',MALICIOUS:'#ff4d6a'};
const fmt=s=>new Date(s).toLocaleString();
function badge(l){return el('span','badge '+l,l)}
function gauge(score,label){const g=el('div','gauge');g.style.setProperty('--c',COL[label]);g.appendChild(el('b',null,0));
  requestAnimationFrame(()=>{g.style.setProperty('--p',score)});let n=0;const t=setInterval(()=>{n=Math.min(score,n+Math.max(1,score/25));g.firstChild.textContent=Math.round(n);if(n>=score)clearInterval(t)},20);return g}
function reportText(d){const L=['CYBERSHIELD AI - Scan report','Type: '+d.type.toUpperCase(),'Input: '+(d.decoded||d.input),'Result: '+(d.display_label||d.label)+' ('+d.risk_score+(d.type==='media'?'% similarity)':'/100)'),'Summary: '+d.summary,''];
  (d.indicators||[]).filter(i=>i.triggered).forEach(i=>L.push('! '+i.name+': '+i.detail));(d.findings||[]).forEach(f=>L.push('! '+f.category+': '+f.explanation));
  L.push('',d.disclaimer);return L.join('\n')}
function download(d){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([reportText(d)],{type:'text/plain'}));a.download='cybershield-report'+(d.id?'-'+d.id:'')+'.txt';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
function renderResult(box,d){
  box.replaceChildren();const c=el('div','card fade');
  const top=el('div','res');top.appendChild(gauge(d.risk_score,d.label));
  const r=el('div');const bd=badge(d.label);if(d.display_label)bd.textContent=d.display_label;r.appendChild(bd);r.appendChild(el('h3',null,d.type==='media'?'Match similarity '+d.risk_score+'%':'Risk score '+d.risk_score+'/100')).style.margin='10px 0 4px';
  r.appendChild(el('p',null,d.summary));if(d.id)r.appendChild(el('p',null,'Report #'+d.id)).style.fontSize='12px';top.appendChild(r);c.appendChild(top);
  if(d.type==='qr'){const q=el('div','msgbox');q.appendChild(el('b',null,'Decoded from QR ('+(d.payload_kind||'')+'): '));q.appendChild(document.createTextNode(d.decoded||d.input));c.appendChild(q)}
  if(d.facts)c.appendChild(el('p','facts',d.facts.join('  ·  ')));
  if(d.indicators){
    c.appendChild(el('h3',null,d.type==='media'?'Findings':'Risk indicators'));
    d.indicators.forEach(i=>{const row=el('div','ind'+(i.triggered?' hit':''));row.appendChild(el('i',null,i.triggered?'⚠️':'✅'));
      const t=el('div');t.appendChild(el('b',null,i.name));t.appendChild(el('small',null,i.detail));row.appendChild(t);c.appendChild(row)});
    if(d.ml_probability!=null&&d.top_model_features){const m=el('p',null,'ML model probability of phishing: '+(d.ml_probability*100).toFixed(1)+'%  ·  Most influential features: '+d.top_model_features.map(f=>f.feature).join(', '));m.style.marginTop='14px';c.appendChild(m)}
  }else{
    if(d.ml){const b=el('div','msgbox');
      if(d.ml.available){b.appendChild(el('b',null,'🤖 ML model: '+d.ml.prediction+' · probability '+(d.ml.probability*100).toFixed(1)+'%'));
        b.appendChild(el('div','facts','Model: '+d.ml.algorithm+' · '+d.ml.data_source+' · trained on '+d.ml.trained_on.total+' messages'));
        if(d.ml.top_terms&&d.ml.top_terms.length)b.appendChild(el('div','facts','Words weighted most toward spam by the model: '+d.ml.top_terms.map(t=>t.term).join(', ')+' (model weights, not a causal explanation)'))}
      else b.appendChild(el('b',null,'🤖 ML model not trained yet: showing the rule-based result only.'));
      if(d.score_breakdown)b.appendChild(el('div','facts','Final risk score (heuristic): '+d.risk_score+'/100 · '+d.score_breakdown.formula+' · rule score '+d.score_breakdown.rule_score));
      c.appendChild(b)}
    c.appendChild(el('h3',null,'Message with highlighted phrases'));const mb=el('div','msgbox');const txt=d.input;
    let last=0;(d.highlights||[]).forEach(h=>{if(h.start<last)return;mb.appendChild(document.createTextNode(txt.slice(last,h.start)));const m=el('mark',h.category==='Link'?'Link':'',txt.slice(h.start,h.end));m.title=h.category;mb.appendChild(m);last=h.end});
    mb.appendChild(document.createTextNode(txt.slice(last)));c.appendChild(mb);
    if(d.ml)c.appendChild(el('h3',null,'Rule-based indicators'));
    if(!(d.findings||[]).length)c.appendChild(el('p',null,'No scam patterns matched.'));
    (d.findings||[]).forEach(f=>{const row=el('div','ind hit');row.appendChild(el('i',null,'⚠️'));const t=el('div');t.appendChild(el('b',null,f.category));t.appendChild(el('small',null,f.explanation+(f.matches.length?' — '+f.matches.join(', '):'')));row.appendChild(t);c.appendChild(row)});
    (d.links||[]).forEach(l=>{const row=el('div','ind');row.appendChild(el('i',null,'🔗'));const t=el('div');t.appendChild(el('b',null,l.url));t.appendChild(el('small',null,'Link analysed locally (never opened): '+l.label+' ('+l.risk_score+')'));row.appendChild(t);c.appendChild(row)});
  }
  if(d.recommended_action)c.appendChild(el('div','disc','✅ Recommended action: '+d.recommended_action));
  if(d.model&&d.model.source==='synthetic_baseline')c.appendChild(el('div','disc','⚠️ This URL result comes from the SYNTHETIC BASELINE model, not a model trained on real data.'));
  c.appendChild(el('div','disc','ℹ️ '+d.disclaimer));
  const dl=el('button','btn ghost','⬇ Download report');dl.style.marginTop='16px';dl.onclick=()=>download(d);c.appendChild(dl);
  box.appendChild(c);box.scrollIntoView({behavior:'smooth',block:'nearest'});
}
async function guarded(btn,errBox,fn){errBox.textContent='';btn.disabled=true;const old=btn.textContent;btn.replaceChildren(el('span','spin'),document.createTextNode('Analysing…'));
  try{await fn()}catch(e){errBox.textContent=e.message}finally{btn.disabled=false;btn.textContent=old}}
const runScan=(kind,value,btn,box,errBox)=>guarded(btn,errBox,async()=>renderResult(box,await post(kind==='url'?'/api/scan-url':'/api/scan-message',kind==='url'?{url:value}:{message:value})));
const runQr=(file,btn,box,errBox)=>guarded(btn,errBox,async()=>{if(!file)throw new Error('Choose an image containing a QR code first.');const fd=new FormData();fd.append('image',file);renderResult(box,await api('/api/scan-qr',{method:'POST',body:fd}))});

const runApp=(btn,box,errBox)=>guarded(btn,errBox,async()=>{const f=$('#apk').files[0];
  if(f){const fd=new FormData();fd.append('apk',f);renderResult(box,await api('/api/scan-app',{method:'POST',body:fd}));return}
  renderResult(box,await post('/api/scan-app',{app_name:$('#an').value,package_name:$('#pk').value,source:$('#src').value,permissions:$('#pm').value}))});
