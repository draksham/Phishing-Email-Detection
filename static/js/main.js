document.addEventListener('DOMContentLoaded', ()=>{
  const btn = document.getElementById('analyzeBtn')
  const txt = document.getElementById('emailText')
  const modelSel = document.getElementById('modelSelect')

  const setResults = (data)=>{
    document.getElementById('prediction').textContent = data.prediction===1? 'Phishing (1)':'Legitimate (0)'
    document.getElementById('probability').textContent = (data.probability*100).toFixed(1) + '%'
    document.getElementById('confidence').textContent = data.probability>=0.8? 'High' : (data.probability>=0.5? 'Medium':'Low')
    document.getElementById('risk').textContent = data.prediction===1? 'High Risk':'Low Risk'
    const expl = []
    if(data.extracted && data.extracted.urls && data.extracted.urls.length) expl.push('Contains URL(s): '+data.extracted.urls.join(', '))
    expl.push('Suspicious words: '+(data.extracted? data.extracted.num_suspicious_words:0))
    document.getElementById('explanation').textContent = expl.join(' | ')
    // Show per-model probabilities and stored percentage metrics (precision/recall/f1)
    const mr = document.getElementById('modelResults')
    mr.innerHTML = ''
    // If the API explicitly lists available models, use that to decide what to show
    const available = Array.isArray(data.models_available) ? data.models_available : Object.keys(data.all_models || {})
    if(!available || available.length === 0){
      mr.textContent = 'No trained models available. Run training (python train.py) to enable predictions.'
    } else {
      const ul = document.createElement('ul')
      // Helper: make model name pretty (e.g. 'random_forest' -> 'Random Forest')
      function prettyName(n){
        return n.replace(/_/g,' ').split(' ').map(s=>s.charAt(0).toUpperCase()+s.slice(1)).join(' ')
      }

      // Show only accuracy per model (no prediction/probability)
      available.forEach(name=>{
        const li = document.createElement('li')
        let acc = 'N/A'
        if(data.model_metrics && data.model_metrics[name]){
          const m = data.model_metrics[name]
          acc = (m.accuracy!==undefined && m.accuracy!==null) ? (parseFloat(m.accuracy).toFixed(2)+'%') : 'N/A'
        }
        li.textContent = `${prettyName(name)}: Accuracy: ${acc}`
        ul.appendChild(li)
      })
      mr.appendChild(ul)
    }
  }

  btn.addEventListener('click', async ()=>{
    const text = txt.value.trim()
    if(!text){ alert('Please paste email text to analyze'); return }
    btn.disabled = true
    btn.textContent = 'Analyzing...'
    try{
      const resp = await fetch('/predict',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body: JSON.stringify({text, model: modelSel.value})
      })
      const data = await resp.json()
      if(resp.ok){ setResults(data) }
      else{ alert(data.error || 'Prediction failed') }
    }catch(e){ alert('Request error: '+e.message) }
    btn.disabled = false
    btn.textContent = 'Analyze'
  })
})
