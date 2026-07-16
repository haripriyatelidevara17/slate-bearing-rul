// app.js

// Initialize State Variables
let state = {
    age: 30, // Current age percentage (0-100)
    rpm: 1500,
    load: 12.0,
    rms: 0.82,
    kurtosis: 3.0,
    injectNoise: true,
    visibleSeries: {
        slate: true,
        perstep: false,
        rolling: false
    }
};

// UI Elements
const elAge = document.getElementById('param-age');
const elRpm = document.getElementById('param-rpm');
const elLoad = document.getElementById('param-load');
const elRms = document.getElementById('param-rms');
const elKurtosis = document.getElementById('param-kurtosis');
const elNoise = document.getElementById('param-noise');

const valAge = document.getElementById('val-age');
const valRpm = document.getElementById('val-rpm');
const valLoad = document.getElementById('val-load');
const valRms = document.getElementById('val-rms');
const valKurtosis = document.getElementById('val-kurtosis');

const rulPctDisplay = document.getElementById('rul-pct-display');
const rulHoursDisplay = document.getElementById('rul-hours-display');
const statusBadge = document.getElementById('status-badge');
const statusDescText = document.getElementById('status-desc-text');
const statusColorBar = document.getElementById('status-color-bar');
const recBox = document.getElementById('rec-box');
const recText = document.getElementById('rec-text');
const recIcon = document.getElementById('rec-icon');
const rulGaugeCircle = document.getElementById('rul-gauge-circle');
const rulIcon = document.getElementById('rul-icon');
const timestampDisplay = document.getElementById('current-timestamp');

// Charts references
let trajectoryChart = null;
let weightChart = null;

// Clock update
function updateClock() {
    const now = new Date();
    timestampDisplay.textContent = now.toTimeString().split(' ')[0];
}
setInterval(updateClock, 1000);
updateClock();

// SVG Circular Progress Ring Logic
const radius = 85;
const circumference = 2 * Math.PI * radius;
rulGaugeCircle.style.strokeDasharray = `${circumference} ${circumference}`;

function setGaugePercentage(percent) {
    const offset = circumference - (percent / 100) * circumference;
    rulGaugeCircle.style.strokeDashoffset = offset;
}

// -------------------------------------------------------------
// 1. BEARING WEAR PHYSICS ENGINE
// -------------------------------------------------------------
// Simulates sensor values based on operating parameters and age
function calculateSensorTelemetry() {
    const ageFrac = state.age / 100;
    
    // Base RMS vibration level grows slowly, then exponentially (quartic curve)
    let baseRms = 0.18 + 4.5 * Math.pow(ageFrac, 4.5);
    
    // Operating Speed (RPM) and Load factors scale the vibration amplitude
    const rpmFactor = state.rpm / 1500;
    const loadFactor = Math.sqrt(state.load / 12.0);
    let currentRms = baseRms * rpmFactor * loadFactor;
    
    // Kurtosis spikes around 80%-90% age (incipient spalling/cracking on race)
    // then can settle or drop slightly as the damage averages out, then grows again
    let kurtosisBase = 3.0;
    if (state.age > 60) {
        // peak at 85% age
        const peakAge = 85;
        const width = 10;
        kurtosisBase = 3.0 + 6.5 * Math.exp(-Math.pow(state.age - peakAge, 2) / (2 * width * width));
        if (state.age > 90) {
            // terminal roughness increases kurtosis again
            kurtosisBase += 2.0 * ((state.age - 90) / 10);
        }
    }
    
    // Add micro-vibrations / measurement noise if enabled
    if (state.injectNoise) {
        const noiseRms = (Math.random() - 0.5) * 0.08 * (1 + ageFrac * 2);
        const noiseKurt = (Math.random() - 0.5) * 0.4 * (1 + ageFrac);
        currentRms = Math.max(0.1, currentRms + noiseRms);
        kurtosisBase = Math.max(2.0, kurtosisBase + noiseKurt);
    }
    
    return {
        rms: parseFloat(currentRms.toFixed(2)),
        kurtosis: parseFloat(kurtosisBase.toFixed(2))
    };
}

// Reverse mapping: updates sliders when changing the main age slider
function syncSensorTelemetryToAge() {
    const telemetry = calculateSensorTelemetry();
    state.rms = telemetry.rms;
    state.kurtosis = telemetry.kurtosis;
    
    elRms.value = state.rms;
    elKurtosis.value = state.kurtosis;
    
    valRms.textContent = `${state.rms} g`;
    valKurtosis.textContent = state.kurtosis.toFixed(2);
}

// -------------------------------------------------------------
// 2. DIAGNOSTICS & STATUS DECISION ENGINE
// -------------------------------------------------------------
// Computes Remaining Useful Life (RUL) and generates engineering report
function updateDiagnostics() {
    // Estimate lifespan. Standard lifespan is 1000 operational hours.
    const maxLifespanHours = 1000;
    const currentAgeHours = Math.round((state.age / 100) * maxLifespanHours);
    
    // RUL is affected by operational stress (RPM, Load, Vibration)
    // Higher vibration/kurtosis accelerate RUL degradation compared to nominal calendar age
    const wearSpeedMultiplier = (state.rms / 0.8) * (state.kurtosis / 3.0) * (state.load / 12.0);
    
    // Compute remaining useful life (scaled dynamically)
    let rulPct = 100 - state.age;
    
    // If telemetry is extremely bad, RUL drops faster than linear age
    if (state.rms > 2.5 || state.kurtosis > 6.0) {
        const penalty = Math.min(30, (state.rms - 2.5) * 10 + (state.kurtosis - 6.0) * 4);
        rulPct = Math.max(0, rulPct - penalty);
    }
    rulPct = Math.round(rulPct);
    const rulHours = Math.max(0, Math.round((rulPct / 100) * maxLifespanHours));

    // Update displays
    rulPctDisplay.textContent = `${rulPct}%`;
    rulHoursDisplay.textContent = `${rulHours} hours left`;
    setGaugePercentage(rulPct);

    // Determine Health status using ISO 10816 vibration guidelines & Kurtosis
    let status = 'SAFE';
    let summary = 'Bearing operations are fully within safe parameters. Continuous monitoring active.';
    let recommendation = 'No immediate action required. Next scheduled maintenance is in 250 operational hours.';
    let iconClass = 'fa-solid fa-circle-check';
    let statusClass = 'status-safe';
    let indicatorClass = 'text-glow-cyan';
    
    // Threshold triggers
    const ISO_WARNING_RMS = 1.8; // mm/s or g-level threshold for small-medium machines
    const ISO_DANGER_RMS = 3.5;
    
    if (state.rms >= ISO_DANGER_RMS || state.kurtosis >= 7.5 || state.age >= 92) {
        status = 'CRITICAL';
        summary = `CRITICAL WARNING: Severe vibration amplitude (${state.rms}g) and/or structural anomaly (Kurtosis: ${state.kurtosis}) detected. Severe inner/outer race spalling imminent.`;
        recommendation = 'IMMEDIATE SHUTDOWN ADVISED. Schedule emergency replacement and vibration audit immediately.';
        iconClass = 'fa-solid fa-triangle-exclamation';
        statusClass = 'status-danger';
        indicatorClass = 'text-glow-red';
        
        // Apply danger overrides to document class
        document.body.classList.remove('status-warning');
        document.body.classList.add('status-danger');
    } else if (state.rms >= ISO_WARNING_RMS || state.kurtosis >= 4.5 || state.age >= 75) {
        status = 'WARNING';
        summary = `ALERT: Elevated vibration signature (${state.rms}g) and/or localized pitting indicators (Kurtosis: ${state.kurtosis}). Bearing shows signs of fatigue wear.`;
        recommendation = 'Monitor closely. Schedule localized inspection and grease analysis within 50 operational hours.';
        iconClass = 'fa-solid fa-circle-exclamation';
        statusClass = 'status-warning';
        indicatorClass = 'text-glow-amber';
        
        // Apply warning overrides to document class
        document.body.classList.remove('status-danger');
        document.body.classList.add('status-warning');
    } else {
        // Reset classes to nominal
        document.body.classList.remove('status-warning', 'status-danger');
    }

    // Render Diagnostic Panel
    statusBadge.textContent = status;
    statusBadge.className = `badge ${statusClass}`;
    statusDescText.textContent = summary;
    recText.textContent = recommendation;
    recIcon.className = iconClass;
    
    // Reset colors on gauge icon
    rulIcon.className = `fa-solid fa-hourglass-half ${indicatorClass}`;
}

// -------------------------------------------------------------
// 3. CHART VISUALIZATION & MOCK TRAJECTORIES
// -------------------------------------------------------------

// Precompute static trajectories for the charts (100 domains/time steps)
const DOMAINS_COUNT = 100;
const trueRulCurve = [];
const slateCurve = [];
const perstepCurve = [];
const rollingCurve = [];

function generateBaselineData() {
    // Seeded random noise generator
    let seed = 7;
    function random() {
        let x = Math.sin(seed++) * 10000;
        return x - Math.floor(x);
    }

    for (let t = 0; t < DOMAINS_COUNT; t++) {
        const trueRul = 100 - t;
        trueRulCurve.push(trueRul);

        // SLATE-lite: Smooth weight trajectory, filters noise perfectly (0.011 MSE)
        // Tracks the true curve with minimal delay and noise
        const slateNoise = (random() - 0.5) * 1.8;
        slateCurve.push(parseFloat(Math.max(0, trueRul + slateNoise).toFixed(1)));

        // Per-step retrained: Trained independently per-step on sparse data (0.062 MSE)
        // High variance, jumps wildly in response to noise
        const ptNoise = (random() - 0.5) * 12.0 + (t % 15 === 0 ? (random() - 0.5) * 20 : 0);
        perstepCurve.push(parseFloat(Math.max(0, Math.min(100, trueRul + ptNoise)).toFixed(1)));

        // Rolling fine-tune: Warm-starts from previous step (0.030 MSE)
        // Lags behind the true failure curve (phase lag) and has moderate noise
        const lag = -3.0 * Math.sin((t / DOMAINS_COUNT) * Math.PI);
        const rollNoise = (random() - 0.5) * 4.5;
        rollingCurve.push(parseFloat(Math.max(0, trueRul + lag + rollNoise).toFixed(1)));
    }
}
generateBaselineData();

// Project model weight parameters into 2D space (Latent space trajectory)
const slateWeights = [];
const perstepWeights = [];

function generateWeightSpaceData() {
    // Generate a smooth parametric spiral for SLATE-lite parameters
    for (let t = 0; t < DOMAINS_COUNT; t++) {
        const angle = (t / DOMAINS_COUNT) * Math.PI * 1.5;
        const radius = 2.0 + 8.0 * (t / DOMAINS_COUNT);
        const x = radius * Math.cos(angle);
        const y = radius * Math.sin(angle);
        slateWeights.push({ x: x, y: y });

        // Per-step retrained weights are highly scattered/noisy around the trajectory
        let seed = t * 13;
        function rand() { return Math.sin(seed++) * 10000 - Math.floor(Math.sin(seed++) * 10000); }
        const noiseX = (rand() - 0.5) * 2.8;
        const noiseY = (rand() - 0.5) * 2.8;
        perstepWeights.push({ x: x + noiseX, y: y + noiseY });
    }
}
generateWeightSpaceData();

// Initialize Chart.js objects
function initCharts() {
    const ctxTrajectory = document.getElementById('trajectory-chart').getContext('2d');
    
    // Create gradient fill for SLATE-lite active RUL line
    const gradientSlate = ctxTrajectory.createLinearGradient(0, 0, 0, 300);
    gradientSlate.addColorStop(0, 'rgba(74, 127, 165, 0.22)');
    gradientSlate.addColorStop(1, 'rgba(74, 127, 165, 0.0)');

    trajectoryChart = new Chart(ctxTrajectory, {
        type: 'line',
        data: {
            labels: Array.from({length: DOMAINS_COUNT}, (_, i) => i),
            datasets: [
                {
                    label: 'True RUL',
                    data: trueRulCurve,
                    borderColor: 'rgba(255, 255, 255, 0.15)',
                    borderWidth: 2,
                    borderDash: [5, 5],
                    pointRadius: 0,
                    fill: false
                },
                {
                    label: 'SLATE-lite (Proposed)',
                    data: slateCurve,
                    borderColor: '#4a7fa5',
                    borderWidth: 2.5,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    fill: true,
                    backgroundColor: gradientSlate,
                    hidden: !state.visibleSeries.slate
                },
                {
                    label: 'Per-Step Retrained',
                    data: perstepCurve,
                    borderColor: '#c88c2a',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: false,
                    hidden: !state.visibleSeries.perstep
                },
                {
                    label: 'Rolling Fine-tune',
                    data: rollingCurve,
                    borderColor: '#4a9b6f',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: false,
                    hidden: !state.visibleSeries.rolling
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false } // Custom legend buttons are handled in HTML
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#6b7280', font: { size: 10 } },
                    title: { display: true, text: 'Time Step (Domain)', color: '#9ca3af' }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#6b7280', font: { size: 10 } },
                    title: { display: true, text: 'RUL (%)', color: '#9ca3af' },
                    min: 0,
                    max: 110
                }
            }
        }
    });

    // Latent space projection chart
    const ctxWeight = document.getElementById('weight-space-chart').getContext('2d');
    weightChart = new Chart(ctxWeight, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: 'SLATE-lite Parameter Path',
                    data: slateWeights,
                    borderColor: 'rgba(74, 127, 165, 0.5)',
                    borderWidth: 1.5,
                    showLine: true,
                    pointRadius: 0,
                    fill: false
                },
                {
                    label: 'Per-Step Parameters',
                    data: perstepWeights,
                    backgroundColor: 'rgba(200, 140, 42, 0.35)',
                    pointRadius: 2.5,
                    hidden: !state.visibleSeries.perstep
                },
                {
                    label: 'Active Model state',
                    data: [slateWeights[state.age]],
                    backgroundColor: '#4a7fa5',
                    pointRadius: 8,
                    pointHoverRadius: 10,
                    pointBorderColor: '#ffffff',
                    pointBorderWidth: 2,
                    boxShadow: '0 0 15px rgba(0, 242, 254, 0.8)'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { display: false }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { display: false }
                }
            }
        }
    });
}

// Update charts with highlighted cursor position based on active bearing age
function updateChartPosition() {
    if (!trajectoryChart || !weightChart) return;
    
    // Draw vertical marker line/dot on active age step
    trajectoryChart.options.plugins.annotation = {
        annotations: {
            line1: {
                type: 'line',
                xMin: state.age,
                xMax: state.age,
                borderColor: '#ffffff',
                borderWidth: 1,
                borderDash: [2, 2],
            }
        }
    };
    
    // Update active model state weight space marker position
    weightChart.data.datasets[2].data = [slateWeights[state.age]];
    
    // Update datasets visibility
    trajectoryChart.data.datasets[1].hidden = !state.visibleSeries.slate;
    trajectoryChart.data.datasets[2].hidden = !state.visibleSeries.perstep;
    trajectoryChart.data.datasets[3].hidden = !state.visibleSeries.rolling;
    
    weightChart.data.datasets[1].hidden = !state.visibleSeries.perstep;

    trajectoryChart.update('none');
    weightChart.update('none');
}

// -------------------------------------------------------------
// 4. INTERACTION & HANDLERS
// -------------------------------------------------------------

function handleAgeChange(e) {
    state.age = parseInt(e.target.value);
    valAge.textContent = `${state.age * 10} h (${state.age}%)`;
    
    // Sync RMS & Kurtosis to age curve (physics engine)
    syncSensorTelemetryToAge();
    updateDiagnostics();
    updateChartPosition();
}

function handleRpmChange(e) {
    state.rpm = parseInt(e.target.value);
    valRpm.textContent = `${state.rpm} RPM`;
    
    // Update vibration telemetry
    const telemetry = calculateSensorTelemetry();
    state.rms = telemetry.rms;
    elRms.value = state.rms;
    valRms.textContent = `${state.rms} g`;
    
    updateDiagnostics();
    updateChartPosition();
}

function handleLoadChange(e) {
    state.load = parseFloat(e.target.value);
    valLoad.textContent = `${state.load.toFixed(1)} kN`;
    
    // Update vibration telemetry
    const telemetry = calculateSensorTelemetry();
    state.rms = telemetry.rms;
    elRms.value = state.rms;
    valRms.textContent = `${state.rms} g`;
    
    updateDiagnostics();
    updateChartPosition();
}

function handleRmsChange(e) {
    state.rms = parseFloat(e.target.value);
    valRms.textContent = `${state.rms.toFixed(2)} g`;
    updateDiagnostics();
}

function handleKurtosisChange(e) {
    state.kurtosis = parseFloat(e.target.value);
    valKurtosis.textContent = state.kurtosis.toFixed(2);
    updateDiagnostics();
}

function handleNoiseToggle(e) {
    state.injectNoise = e.target.checked;
    syncSensorTelemetryToAge();
    updateDiagnostics();
    updateChartPosition();
}

// Custom legend buttons toggle functionality
function setupLegendToggles() {
    const btnSlate = document.getElementById('btn-toggle-slate');
    const btnPerstep = document.getElementById('btn-toggle-perstep');
    const btnRolling = document.getElementById('btn-toggle-rolling');

    btnSlate.addEventListener('click', () => {
        state.visibleSeries.slate = !state.visibleSeries.slate;
        btnSlate.classList.toggle('btn-active', state.visibleSeries.slate);
        updateChartPosition();
    });

    btnPerstep.addEventListener('click', () => {
        state.visibleSeries.perstep = !state.visibleSeries.perstep;
        btnPerstep.classList.toggle('btn-active', state.visibleSeries.perstep);
        updateChartPosition();
    });

    btnRolling.addEventListener('click', () => {
        state.visibleSeries.rolling = !state.visibleSeries.rolling;
        btnRolling.classList.toggle('btn-active', state.visibleSeries.rolling);
        updateChartPosition();
    });
}

// Bind Event Listeners
elAge.addEventListener('input', handleAgeChange);
elRpm.addEventListener('input', handleRpmChange);
elLoad.addEventListener('input', handleLoadChange);
elRms.addEventListener('input', handleRmsChange);
elKurtosis.addEventListener('input', handleKurtosisChange);
elNoise.addEventListener('change', handleNoiseToggle);

// Initialize Page
syncSensorTelemetryToAge();
updateDiagnostics();
initCharts();
setupLegendToggles();
updateChartPosition();
