(function(){
  // ---------- simple dependency-free line chart
  const cv=document.getElementById('chart'); if(!cv) return;
  const colors=['#c9a24c','#7fb3e0','#6dbe8c'];
  function draw(){
    const dpr=window.devicePixelRatio||1, W=cv.clientWidth, H=cv.clientHeight;
    cv.width=W*dpr; cv.height=H*dpr; const g=cv.getContext('2d'); g.scale(dpr,dpr); g.clearRect(0,0,W,H);
    const t=FV.chart.t, names=Object.keys(FV.chart.series); if(!t.length) return;
    const L=40,R=10,T=10,B=24, pw=W-L-R, ph=H-T-B, t0=t[0], t1=t[t.length-1]||1;
    const X=v=>L+(v-t0)/(t1-t0||1)*pw;
    g.font='11px Segoe UI,Arial'; g.fillStyle='#99a3b3'; g.strokeStyle='#283245';
    (FV.chart.segments||[]).forEach(s=>{g.fillStyle='rgba(201,162,76,.10)';g.fillRect(X(s.start),T,Math.max(X(s.end)-X(s.start),2),ph);});
    g.fillStyle='#99a3b3';
    for(let i=0;i<=4;i++){const v=t0+(t1-t0)*i/4,x=X(v);g.fillText(v.toFixed(1)+'s',x-10,H-6);g.beginPath();g.moveTo(x,T);g.lineTo(x,T+ph);g.stroke();}
    names.forEach((n,k)=>{
      const ys=FV.chart.series[n].filter(v=>v!==null); if(!ys.length) return;
      // each series is scaled to its own range so shapes are comparable
      const lo=Math.min(...ys), hi=Math.max(...ys), Y=v=>T+ph-(v-lo)/((hi-lo)||1)*ph;
      g.strokeStyle=colors[k%3]; g.lineWidth=2; g.beginPath(); let pen=false;
      FV.chart.series[n].forEach((v,i)=>{ if(v===null){pen=false;return;} const x=X(t[i]),y=Y(v); if(!pen){g.moveTo(x,y);pen=true;}else g.lineTo(x,y); }); g.stroke();
    });
  }
  const lg=document.getElementById('legend');
  Object.keys(FV.chart.series).forEach((n,k)=>{lg.insertAdjacentHTML('beforeend','<span><i style="background:'+colors[k%3]+'"></i>'+n+'</span>');});
  lg.insertAdjacentHTML('beforeend','<span><i style="background:rgba(201,162,76,.35)"></i>detected movement</span><span>(each line is scaled to its own range)</span>');
  draw(); window.addEventListener('resize',draw);

  // ---------- manual reaction time
  const vid=document.getElementById('vid'), tin=document.getElementById('tin'), rin=document.getElementById('rin'), msg=document.getElementById('rxmsg');
  document.getElementById('mt').onclick=()=>{tin.value=vid.currentTime.toFixed(3);};
  document.getElementById('mr').onclick=()=>{rin.value=vid.currentTime.toFixed(3);};
  document.getElementById('calc').onclick=async()=>{
    msg.className='small'; if(tin.value===''||rin.value===''){msg.textContent='Mark both moments first.';return;}
    try{
      const r=await fetch('/api/reaction/'+FV.aid,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({trigger_s:parseFloat(tin.value),response_s:parseFloat(rin.value)})});
      const d=await r.json(); if(!r.ok){msg.textContent=d.error||'Could not calculate.';return;}
      const rx=d.reaction, big=document.getElementById('rxbig');
      if(rx.ms){big.innerHTML=rx.ms+' <small>ms &middot; manually marked</small>';msg.textContent='Reaction time: '+rx.ms+' ms (manually marked). Saved to history.';const w=document.getElementById('rxwhy'); if(w) w.remove();}
      else{big.innerHTML='<span class="muted" style="font-size:1.1rem">Reaction Time Unavailable</span>';msg.textContent=rx.reason;}
      document.getElementById('catchip').textContent=d.category.label; document.getElementById('catwhy').textContent=d.category.reason;
    }catch(e){msg.textContent='Network error - is the server running?';}
  };
})();
