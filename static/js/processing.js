(function(){
  const items=[...document.querySelectorAll('#stages li')];
  const fill=document.getElementById('fill'), pct=document.getElementById('pct'), name=document.getElementById('stagename'), bar=document.getElementById('bar');
  const fail=document.getElementById('fail');
  let misses=0;
  async function tick(){
    try{
      const r=await fetch('/api/status/'+FV.aid,{cache:'no-store'});
      if(!r.ok) throw new Error('status '+r.status);
      const s=await r.json(); misses=0;
      if(s.status==='completed'){fill.style.width='100%';pct.textContent='100%';items.forEach(li=>li.className='done');location.href=FV.results;return;}
      if(s.status==='failed'){
        fail.style.display='block';
        fail.innerHTML='<strong>The analysis could not be completed.</strong><br>'+(s.error||'Unknown error')+'<br><br><a class="btn small" href="/upload">Try another video</a>';
        name.textContent='Stopped';return;
      }
      fill.style.width=s.progress+'%';pct.textContent=s.progress+'%';bar.setAttribute('aria-valuenow',s.progress);
      name.textContent=s.status==='queued'?'Queued - waiting for the previous video to finish...':(s.stage||'Working...');
      const idx=FV.stages.indexOf(s.stage);
      items.forEach((li,i)=>{li.className=idx<0?'':(i<idx?'done':(i===idx?'now':''));});
    }catch(e){
      misses++; if(misses>10){fail.style.display='block';fail.textContent='Lost connection to the server. Is it still running? Reload this page after restarting it.';return;}
    }
    setTimeout(tick,1000);
  }
  tick();
})();
