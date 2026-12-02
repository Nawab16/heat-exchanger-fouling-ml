const featureNames = ["Operating_Hours","Hot_Inlet_Temp","Hot_Outlet_Temp","Cold_Inlet_Temp","Cold_Outlet_Temp","Mass_Flow_Rate","Pressure_Drop_kPa"];
const pretty = {"Operating_Hours":"Operating hours","Hot_Inlet_Temp":"Hot inlet temperature","Hot_Outlet_Temp":"Hot outlet temperature","Cold_Inlet_Temp":"Cold inlet temperature","Cold_Outlet_Temp":"Cold outlet temperature","Mass_Flow_Rate":"Mass flow rate","Pressure_Drop_kPa":"Pressure drop"};
const fmt = (v) => Number(v).toExponential(3);
async function loadDashboard(){
  try{
    const res=await fetch("/api");
    if(!res.ok) throw new Error("API returned "+res.status);
    const data=await res.json(), m=data.metrics;
    document.getElementById("api-status").textContent="Online";
    document.getElementById("records").textContent=Number(m.dataset.rows).toLocaleString();
    document.getElementById("selected-model").textContent=m.selected_model;
    document.getElementById("model-chip").textContent=m.selected_model;
    document.getElementById("r2").textContent=Number(m.test_metrics.R2).toFixed(4);
    document.getElementById("rmse").textContent=fmt(m.test_metrics.RMSE);
    const tbody=document.getElementById("comparison-body");
    tbody.innerHTML=m.validation_comparison.map(r=>`<tr><td>${r.model}${r.model===m.selected_model?'<span class="best-tag">SELECTED</span>':''}</td><td>${fmt(r.MAE)}</td><td>${fmt(r.RMSE)}</td><td>${Number(r.R2).toFixed(4)}</td></tr>`).join("");
    const imp=m.feature_importance||[], max=Math.max(...imp.map(x=>x.importance),1e-20);
    document.getElementById("importance-list").innerHTML=imp.map(x=>`<div class="importance-row"><div class="importance-meta"><span>${pretty[x.feature]||x.feature}</span><b>${(100*x.importance/max).toFixed(1)}%</b></div><div class="bar-track"><div class="bar-fill" style="width:${100*x.importance/max}%"></div></div></div>`).join("");
  }catch(e){document.getElementById("api-status").textContent="Offline";document.getElementById("error-message").textContent="Could not load model information. Check that the API function and model files are deployed. "+e.message;document.getElementById("error-message").classList.remove("hidden");}
}
document.getElementById("prediction-form").addEventListener("submit",async(e)=>{
  e.preventDefault();
  const btn=document.getElementById("predict-btn"), error=document.getElementById("error-message"), result=document.getElementById("prediction-result");
  error.classList.add("hidden");result.classList.add("hidden");btn.disabled=true;btn.textContent="Calculating…";
  const form=new FormData(e.currentTarget), values={};
  for(const name of featureNames) values[name]=Number(form.get(name));
  try{
    const res=await fetch("/api",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({features:values})});
    const data=await res.json();if(!res.ok)throw new Error(data.error||"Prediction request failed");
    document.getElementById("prediction-value").textContent=Number(data.prediction).toExponential(5);
    document.getElementById("prediction-note").textContent=data.interpretation;
    result.classList.remove("hidden");
  }catch(err){error.textContent=err.message;error.classList.remove("hidden");}
  finally{btn.disabled=false;btn.innerHTML='Run prediction <span>→</span>';}
});
loadDashboard();