const navLinks = document.querySelectorAll('.nav-links li');
const pages = document.querySelectorAll('.page-section');
const predictionForm = document.getElementById('predictionForm');
const submitBtn = document.getElementById('submitBtn');
const loadingSpinner = document.getElementById('loadingSpinner');
const resultCard = document.getElementById('resultCard');
const marketGrid = document.getElementById('marketGrid');

const resPredicted = document.getElementById('resPredicted');
const resClaimed = document.getElementById('resClaimed');
const resDiff = document.getElementById('resDiff');
const statusBanner = document.getElementById('statusBanner');

// Navigation Logic
navLinks.forEach(link => {
    link.addEventListener('click', () => {
        // Remove active class from all
        navLinks.forEach(n => n.classList.remove('active'));
        pages.forEach(p => p.classList.remove('active'));

        // Add to targeted
        link.classList.add('active');
        const targetId = link.getAttribute('data-target');
        document.getElementById(targetId).classList.add('active');
    });
});

// Marketplace Array
let certifiedCredits = [];

// Handle Form Submission
predictionForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // UI State Loading
    submitBtn.disabled = true;
    submitBtn.querySelector('span').textContent = 'Analyzing Data...';
    loadingSpinner.style.display = 'block';
    loadingSpinner.classList.remove('hidden');
    resultCard.classList.add('hidden');

    // Gather Form Data
    const formData = new FormData(predictionForm);
    const data = Object.fromEntries(formData.entries());

    // Type cast numerical fields manually since FormData creates Strings!
    const numericFields = [
        'Total_Energy_Consumption_kWh', 'Renewable_Energy_Consumption_kWh',
        'NonRenewable_Energy_Consumption_kWh', 'Production_Output_Units',
        'Supply_Chain_Transport_km', 'Raw_Material_Usage_kg', 
        'Process_Efficiency_Percent', 'Claimed_Carbon_Emission'
    ];

    numericFields.forEach(field => {
        if(data[field]) data[field] = parseFloat(data[field]);
    });

    try {
        // API Call
        const response = await fetch('http://127.0.0.1:8000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error(`API Error: ${response.status}`);
        }

        const result = await response.json();

        // Update UI
        renderResult(result, data);
        
    } catch (err) {
        console.error('Error:', err);
        alert('Failed to validate claim. Make sure the backend server (app.py) is running on port 8000!');
    } finally {
        // UI State Restore
        submitBtn.disabled = false;
        submitBtn.querySelector('span').textContent = 'Validate Claim';
        loadingSpinner.style.display = 'none';
        loadingSpinner.classList.add('hidden');
    }
});

function renderResult(result, formData) {
    resultCard.classList.remove('hidden');
    resPredicted.textContent = result.predicted_emission.toFixed(2);
    resClaimed.textContent = result.claimed_emission.toFixed(2);
    resDiff.textContent = result.difference_percentage.toFixed(2) + '%';

    // Inject New Metrics if they don't exist yet
    const detailsContainer = document.querySelector('.result-details');
    
    let confEl = document.getElementById('resConf');
    if (!confEl) {
        const confMetric = document.createElement('div');
        confMetric.className = 'metric';
        confMetric.innerHTML = `<small>Confidence Score</small>
                                <h2 id="resConf">0/100</h2>
                                <span>AI Certainty</span>`;
        detailsContainer.appendChild(confMetric);
        confEl = document.getElementById('resConf');
    }
    
    let riskEl = document.getElementById('resRisk');
    if (!riskEl) {
        const riskMetric = document.createElement('div');
        riskMetric.className = 'metric';
        riskMetric.innerHTML = `<small>Risk Level</small>
                                <h2 id="resRisk">Unknown</h2>
                                <span>Classification</span>`;
        detailsContainer.appendChild(riskMetric);
        riskEl = document.getElementById('resRisk');
    }

    // Update new metric values
    confEl.textContent = result.confidence_score.toFixed(2) + '/100';
    riskEl.textContent = result.risk_level;

    // Reset styles
    statusBanner.className = 'status-banner';
    riskEl.style.color = '';

    // Handle styling based on Risk Level
    if (result.risk_level === 'Strong Valid') {
        riskEl.style.color = '#38ef7d'; // Green
        statusBanner.style.backgroundColor = 'rgba(56, 239, 125, 0.1)';
        statusBanner.style.border = '1px solid rgba(56, 239, 125, 0.5)';
        statusBanner.innerHTML = `✅ ${result.status} <br><small>Accuracy within strict AI limits (Threshold: ${result.dynamic_threshold}%)</small>`;
        
        addToMarketplace({
            sector: formData.Sector,
            'sub Sector': formData.Industry_Sectors,
            claimed: result.claimed_emission,
            score: result.difference_percentage.toFixed(2),
            risk: result.risk_level
        });

    } else if (result.risk_level === 'Borderline') {
        riskEl.style.color = '#f1c40f'; // Yellow
        statusBanner.style.backgroundColor = 'rgba(241, 196, 15, 0.1)';
        statusBanner.style.border = '1px solid rgba(241, 196, 15, 0.5)';
        statusBanner.innerHTML = `⚠️ ${result.status} <br><small>Claim is close to anomaly threshold (Threshold: ${result.dynamic_threshold}%). Flagged for review.</small>`;
        
        addToMarketplace({
            sector: formData.Sector,
            'sub Sector': formData.Industry_Sectors,
            claimed: result.claimed_emission,
            score: result.difference_percentage.toFixed(2),
            risk: result.risk_level
        });

    } else {
        riskEl.style.color = '#FF5F6D'; // Red
        statusBanner.style.backgroundColor = 'rgba(255, 95, 109, 0.1)';
        statusBanner.style.border = '1px solid rgba(255, 95, 109, 0.5)';
        statusBanner.innerHTML = `❌ ${result.status} <br><small>Claim deviates beyond AI limits (Threshold: ${result.dynamic_threshold}%).</small>`;
    }
}

function addToMarketplace(item) {
    certifiedCredits.push(item);
    
    // Clear empty state
    if (certifiedCredits.length === 1) {
        marketGrid.innerHTML = '';
    }

    // Determine badge color based on risk
    let badgeColor = item.risk === 'Strong Valid' ? '#38ef7d' : '#f1c40f';

    const itemHtml = `
        <div class="market-item">
            <div class="market-item-title">${item.sector.toUpperCase()} Initiative</div>
            <div class="market-item-meta">${item['sub Sector']}</div>
            <div class="market-item-meta">Verified Emission: <strong>${item.claimed.toFixed(2)} tCO2e</strong></div>
            <div class="market-item-badge" style="color: ${badgeColor}; border: 1px solid ${badgeColor}; display: inline-block; padding: 5px 10px; border-radius: 20px; font-size: 0.9em; margin-top: 10px;">
                ${item.risk === 'Borderline' ? '⚠️' : '✅'} ${item.risk} (${item.score}% var)
            </div>
        </div>
    `;

    marketGrid.insertAdjacentHTML('afterbegin', itemHtml);
}
