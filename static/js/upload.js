(function(){
  const input=document.getElementById('video'), prev=document.getElementById('preview'), noprev=document.getElementById('noprev');
  const err=document.getElementById('err'), fname=document.getElementById('fname'), drop=document.getElementById('drop');
  const form=document.getElementById('uform'), go=document.getElementById('go');
  function showErr(m){err.textContent=m;err.style.display='block';}
  function clearErr(){err.style.display='none';}
  function check(f){
    if(!f) return 'Please choose a video file first.';
    const ext='.'+f.name.split('.').pop().toLowerCase();
    if(!FV.exts.includes(ext)) return 'Unsupported file type "'+ext+'". Allowed: '+FV.exts.join(', ')+'.';
    if(f.size===0) return 'This file is empty (0 bytes).';
    if(f.size>FV.maxMb*1024*1024) return 'File is larger than '+FV.maxMb+' MB.';
    return null;
  }
  function pick(f){
    clearErr();
    const m=check(f);
    if(m){showErr(m);prev.style.display='none';noprev.style.display='block';fname.textContent='No file selected';return;}
    fname.textContent=f.name+' ('+(f.size/1048576).toFixed(1)+' MB)';
    prev.src=URL.createObjectURL(f);prev.style.display='block';noprev.style.display='none';
    prev.onerror=function(){noprev.textContent='This browser cannot preview the file, but it can still be analysed.';noprev.style.display='block';prev.style.display='none';};
  }
  input.addEventListener('change',()=>pick(input.files[0]));
  ['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('drag');}));
  ['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('drag');}));
  drop.addEventListener('drop',ev=>{const f=ev.dataTransfer.files[0];if(f){const dt=new DataTransfer();dt.items.add(f);input.files=dt.files;pick(f);}});
  form.addEventListener('submit',ev=>{
    const m=check(input.files[0]);
    if(m){ev.preventDefault();showErr(m);return;}
    go.disabled=true;go.textContent='Uploading...';
  });
})();
