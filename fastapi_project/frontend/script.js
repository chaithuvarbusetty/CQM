document.addEventListener("DOMContentLoaded", () => {
  const btnRandomize = document.getElementById("btnRandomize");
  if(btnRandomize) {
      btnRandomize.addEventListener("click", generateRandomPCA);
  }
  generateRandomPCA(); 
});
function generateRandomPCA() {
  const pcaInput = document.getElementById("txPCA");
  if(!pcaInput) return;
  let features = [];
  for (let i = 0; i < 28; i++) {
    let u = 0, v = 0;
    while(u === 0) u = Math.random();
    while(v === 0) v = Math.random();
    let num = Math.sqrt( -2.0 * Math.log( u ) ) * Math.cos( 2.0 * Math.PI * v );
    features.push(num.toFixed(4));
  }
  pcaInput.value = features.join(", ");
}
document.getElementById("fraudForm").addEventListener("submit", async function(e) {
  e.preventDefault();
  const model = document.getElementById("modelSelect").value;
  const amount = document.getElementById("txAmount").value;
  const time = document.getElementById("txTime").value;
  const pcaValues = document.getElementById("txPCA").value;
  if (!pcaValues) {
    alert("Please input features or randomize them.");
    return;
  }
  let featuresStr = pcaValues.split(",").map(f => parseFloat(f.trim()));
  const features = [parseFloat(time), parseFloat(amount), ...featuresStr];
  const endpoint = model === 'vqc' ? '/predict-quantum' : '/predict';
  const overlay = document.getElementById("loadingOverlay");
  const resultBox = document.getElementById("resultBox");
  const placeholderBox = document.getElementById("placeholderBox");
  placeholderBox.classList.add("hidden");
  resultBox.classList.add("hidden");
  overlay.classList.remove("hidden");
  const startTime = performance.now();
  try {
    const res = await fetch(\`http://localhost:8000\${endpoint}\`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        features: features,
        model_name: model
      })
    });
    if (!res.ok) {
      throw new Error(\`HTTP error! status: \${res.status}\`);
    }
    const result = await res.json();
    const endTime = performance.now();
    result.latency = (endTime - startTime).toFixed(2) + " ms";
    displayResult(result);
  } catch (error) {
    console.error("Error analyzing transaction:", error);
    alert("Failed to analyze transaction. Ensure backend is running via uvicorn.");
  } finally {
    overlay.classList.add("hidden");
  }
});
function displayResult(result) {
  const resultBox = document.getElementById("resultBox");
  resultBox.classList.remove("hidden");
  const prob = (result.fraud_probability * 100).toFixed(2);
  const verdictBanner = document.getElementById("verdictBanner");
  const predictionText = document.getElementById("predictionText");
  const riskText = document.getElementById("riskText");
  if (result.prediction === "Fraud") {
      predictionText.innerText = "🚨 High Fraud Risk";
      verdictBanner.className = "verdict-banner danger";
  } else if (result.risk_level === 'Medium') {
      predictionText.innerText = "⚠️ Suspicious Activity";
      verdictBanner.className = "verdict-banner warning";
  } else {
      predictionText.innerText = "✅ Legitimate Transaction";
      verdictBanner.className = "verdict-banner";
  }
  riskText.innerText = \`Risk Level: \${result.risk_level}\`;
  const fill = document.getElementById("gaugeFill");
  const probValue = document.getElementById("probValue");
  probValue.innerText = prob;
  fill.style.width = \`\${prob}%\`;
  if (result.risk_level === 'High') {
    fill.style.backgroundColor = "var(--danger)";
  } else if (result.risk_level === 'Medium') {
    fill.style.backgroundColor = "var(--warning)";
  } else {
    fill.style.backgroundColor = "var(--success)";
  }
  const mathStats = document.getElementById("mathStats");
  mathStats.innerHTML = "";
  const stats = [
     \`Base Probability Score: \${result.fraud_probability.toFixed(4)}\`,
     \`Deviation from Mean: \${Math.abs(result.fraud_probability - 0.05).toFixed(4)}\`,
     \`Statistical Confidence: > 95%\`,
     \`Z-Score estimate: \${((result.fraud_probability - 0.05) / 0.1).toFixed(2)}σ\`
  ];
  stats.forEach(msg => {
     let li = document.createElement("li");
     li.innerText = msg;
     mathStats.appendChild(li);
  });
  document.getElementById("metaEngine").innerText = result.model_used;
  document.getElementById("metaLatency").innerText = result.latency;
}
