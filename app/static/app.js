class F1TelemetryApp {
    constructor() {
        this.telCanvas = document.getElementById('telemetry-canvas');
        this.telCtx = this.telCanvas.getContext('2d');
        this.scoreCanvas = document.getElementById('score-canvas');
        this.scoreCtx = this.scoreCanvas.getContext('2d');

        this.theme = 'dark';
        this.currentLap = null;
        this.scoreSeries = [];
        this.playhead = 500;
        this.animId = null;

        this.init();
    }

    init() {
        document.documentElement.setAttribute('data-theme', this.theme);
        this.setupCanvases();
        this.setupBulbToggle();
        this.setupControls();

        this.currentLap = this.generateLap('healthy', 1.0);
        this.drawTelemetry();
        this.drawScoreGraph();
    }

    setupCanvases() {
        const resize = () => {
            const tRect = this.telCanvas.parentElement.getBoundingClientRect();
            this.telCanvas.width = Math.max(300, tRect.width - 32);
            this.telCanvas.height = 480;

            const sRect = this.scoreCanvas.parentElement.getBoundingClientRect();
            this.scoreCanvas.width = Math.max(300, sRect.width - 48);
            this.scoreCanvas.height = 280;

            this.drawTelemetry();
            this.drawScoreGraph();
        };
        resize();
        window.addEventListener('resize', resize);
    }

    setupBulbToggle() {
        const bulbToggle = document.getElementById('bulb-toggle');
        const cordEnd = document.getElementById('cord-end');
        const cordSvg = document.getElementById('cord-svg');
        const cordPath = cordSvg ? cordSvg.querySelector('.cord-path') : null;
        if (!bulbToggle || !cordEnd || !cordPath) return;

        let isDragging = false;
        let startClientY = 0;
        let startPull = 0;
        let pullAmount = 0;
        const restLength = 60;
        const toggleThreshold = 35;
        const maxPull = 80;

        const updateCord = () => {
            const totalLength = restLength + pullAmount;
            cordSvg.style.height = totalLength + 'px';
            cordSvg.setAttribute('viewBox', `0 0 50 ${totalLength}`);
            cordPath.setAttribute('d', `M 25 0 L 25 ${totalLength}`);
            cordEnd.style.transform = `translateY(${pullAmount}px)`;
        };

        const springBack = () => {
            const duration = 450;
            const startTime = performance.now();
            const initialPull = pullAmount;
            const animate = (ts) => {
                const progress = Math.min((ts - startTime) / duration, 1);
                const eased = 1 - Math.pow(1 - progress, 4);
                pullAmount = initialPull * (1 - eased);
                updateCord();
                if (progress < 1) requestAnimationFrame(animate);
                else {
                    pullAmount = 0;
                    updateCord();
                    bulbToggle.classList.remove('dragging');
                    cordPath.style.transition = 'd 0.2s cubic-bezier(0.34, 1.56, 0.64, 1)';
                }
            };
            cordPath.style.transition = 'none';
            requestAnimationFrame(animate);
        };

        const release = () => {
            if (!isDragging) return;
            isDragging = false;
            if (pullAmount >= toggleThreshold) {
                this.theme = this.theme === 'light' ? 'dark' : 'light';
                document.documentElement.setAttribute('data-theme', this.theme);
                this.drawTelemetry();
                this.drawScoreGraph();
            }
            springBack();
        };

        cordEnd.addEventListener('mousedown', (e) => {
            isDragging = true;
            startClientY = e.clientY;
            startPull = pullAmount;
            bulbToggle.classList.add('dragging');
            cordPath.style.transition = 'none';
            e.preventDefault();
        });
        document.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            pullAmount = Math.max(0, Math.min(maxPull, startPull + (e.clientY - startClientY)));
            updateCord();
        });
        document.addEventListener('mouseup', release);

        cordEnd.addEventListener('touchstart', (e) => {
            isDragging = true;
            startClientY = e.touches[0].clientY;
            startPull = pullAmount;
            bulbToggle.classList.add('dragging');
            cordPath.style.transition = 'none';
            e.preventDefault();
        });
        document.addEventListener('touchmove', (e) => {
            if (!isDragging) return;
            pullAmount = Math.max(0, Math.min(maxPull, startPull + (e.touches[0].clientY - startClientY)));
            updateCord();
            e.preventDefault();
        });
        document.addEventListener('touchend', release);
        updateCord();
    }

    setupControls() {
        const scenarioEl = document.getElementById('scenario-select');
        const severityEl = document.getElementById('severity-slider');
        const severityValEl = document.getElementById('severity-value');
        const runBtn = document.getElementById('run-btn');
        const resetBtn = document.getElementById('reset-btn');

        const refreshPreview = () => {
            const mode = scenarioEl.value;
            const sev = parseFloat(severityEl.value);
            severityValEl.textContent = sev.toFixed(1) + 'x';
            this.currentLap = this.generateLap(mode, sev);
            this.playhead = 500;
            this.drawTelemetry();
        };

        scenarioEl.addEventListener('change', refreshPreview);
        severityEl.addEventListener('input', refreshPreview);
        runBtn.addEventListener('click', () => this.scoreCurrentLap());
        resetBtn.addEventListener('click', () => {
            scenarioEl.value = 'healthy';
            severityEl.value = '1.0';
            severityValEl.textContent = '1.0x';
            this.currentLap = this.generateLap('healthy', 1.0);
            this.scoreSeries = [];
            this.updateBadge('Ready', false);
            document.getElementById('stat-alarm-rate').textContent = '—';
            document.getElementById('stat-peak-score').textContent = '—';
            document.getElementById('stat-status').textContent = 'Ready';
            document.getElementById('stat-latency').textContent = '0.765 ms';
            this.drawTelemetry();
            this.drawScoreGraph();
        });
    }

    generateLap(mode, severity) {
        const n = 500;
        const speed = [], throttle = [], rpm = [], long_accel = [];
        for (let i = 0; i < n; i++) {
            const s = i / n;
            const corner = Math.exp(-Math.pow((s - 0.22) / 0.04, 2))
                         + Math.exp(-Math.pow((s - 0.55) / 0.045, 2))
                         + Math.exp(-Math.pow((s - 0.82) / 0.04, 2));
            let v = 310 - 155 * corner;
            let t = Math.max(0, Math.min(100, 100 - 95 * corner));
            let r = 11800 - 2600 * corner;
            let a = -18 * (corner > 0.35 ? corner : -0.18);

            if (mode === 'brake_fade' && s > 0.18 && s < 0.32) {
                v += 38 * severity;
                a += 12 * severity;
                t = Math.min(100, t + 22 * severity);
            } else if (mode === 'power_clip' && s > 0.36 && s < 0.50) {
                v -= 32 * severity;
                r -= 1400 * severity;
            } else if (mode === 'sensor_drift') {
                r += 1100 * s * severity;
            }

            speed.push(Number(v.toFixed(2)));
            throttle.push(Number(t.toFixed(2)));
            rpm.push(Number(r.toFixed(1)));
            long_accel.push(Number(a.toFixed(3)));
        }
        return { mode, severity, speed, throttle, rpm, long_accel };
    }

    async scoreCurrentLap() {
        const runBtn = document.getElementById('run-btn');
        const compound = document.getElementById('compound-select').value;
        runBtn.disabled = true;
        runBtn.querySelector('.btn-text').textContent = 'Scoring...';
        this.updateBadge('Calling POST /score...', false);

        const t0 = performance.now();
        try {
            const API_BASE = 'https://f1-telemetry-anomaly-detector.onrender.com';
            const res = await fetch(`${API_BASE}/score`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    compound,
                    speed: this.currentLap.speed,
                    throttle: this.currentLap.throttle,
                    rpm: this.currentLap.rpm,
                    long_accel: this.currentLap.long_accel
                })
            });
            const data = await res.json();
            const elapsed = Math.round(performance.now() - t0);
            if (!res.ok) throw new Error(data.detail || 'Scoring request failed');

            const pct = (data.alarm_rate * 100).toFixed(1) + '%';
            const peak = data.peak_combined_score.toFixed(2) + 'x';
            const isAnom = data.is_anomalous_lap;

            document.getElementById('stat-alarm-rate').textContent = pct;
            document.getElementById('stat-peak-score').textContent = peak;
            document.getElementById('stat-status').textContent = isAnom ? 'Anomalous' : 'Nominal';
            document.getElementById('stat-latency').textContent = elapsed + ' ms RTT';
            this.updateBadge(isAnom ? 'Anomaly Detected' : 'Nominal Lap', isAnom);

            // Pulse key stat
            FramerAnimations.pulse(document.getElementById('stat-peak-score'), { scale: 1.08 });

            // Build smooth illustrative trace matched to returned peak & mode
            this.scoreSeries = this.buildScoreTrace(this.currentLap.mode, data.peak_combined_score);
            this.animateSweep();
        } catch (err) {
            this.updateBadge('Error: ' + err.message, true);
        } finally {
            runBtn.disabled = false;
            runBtn.querySelector('.btn-text').textContent = 'Run Check';
        }
    }

    buildScoreTrace(mode, peak) {
        const n = 500;
        const cap = Math.max(1.2, Math.min(peak, 6.0));
        const arr = [];
        for (let i = 0; i < n; i++) {
            const s = i / n;
            let val = 0.25 + 0.12 * Math.sin(s * 28);
            if (mode === 'brake_fade') {
                val += (cap - 0.3) * Math.exp(-Math.pow((s - 0.25) / 0.045, 2));
            } else if (mode === 'power_clip') {
                val += (cap - 0.3) * Math.exp(-Math.pow((s - 0.43) / 0.05, 2));
            } else if (mode === 'sensor_drift') {
                val += (cap - 0.3) * Math.pow(s, 1.8);
            }
            arr.push(Math.max(0.05, val));
        }
        return arr;
    }

    animateSweep() {
        if (this.animId) cancelAnimationFrame(this.animId);
        this.playhead = 0;
        const step = () => {
            this.playhead = Math.min(500, this.playhead + 18);
            this.drawTelemetry();
            this.drawScoreGraph();
            if (this.playhead < 500) {
                this.animId = requestAnimationFrame(step);
            }
        };
        this.animId = requestAnimationFrame(step);
    }

    updateBadge(text, isAlert) {
        const badge = document.getElementById('status-badge');
        if (!badge) return;
        badge.innerHTML = `<span class="status-text">${text}</span>`;
        badge.style.color = isAlert ? 'var(--accent-alert)' : 'var(--text-primary)';
        badge.style.borderColor = isAlert ? 'var(--accent-alert)' : 'var(--border-color)';
        FramerAnimations.pulse(badge, { scale: 1.05, duration: 0.2 });
    }

    drawTelemetry() {
        const ctx = this.telCtx;
        const w = this.telCanvas.width;
        const h = this.telCanvas.height;
        const pad = 36;
        const isLight = this.theme === 'light';
        const bg = isLight ? '#f5f5f5' : '#0a0a0a';
        const grid = isLight ? 'rgba(0,0,0,0.08)' : 'rgba(255,255,255,0.08)';
        const labelColor = isLight ? '#666666' : '#888888';

        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, w, h);
        if (!this.currentLap) return;

        // Horizontal grid
        ctx.strokeStyle = grid;
        ctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
            const y = pad + (i / 4) * (h - 2 * pad);
            ctx.beginPath();
            ctx.moveTo(pad, y);
            ctx.lineTo(w - pad, y);
            ctx.stroke();
        }

        const drawSeries = (vals, minV, maxV, color, width) => {
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            ctx.beginPath();
            const limit = Math.max(2, this.playhead);
            for (let i = 0; i < limit; i++) {
                const x = pad + (i / 499) * (w - 2 * pad);
                const norm = (vals[i] - minV) / (maxV - minV);
                const y = pad + (1 - norm) * (h - 2 * pad);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
        };

        drawSeries(this.currentLap.speed, 100, 350, isLight ? '#000000' : '#ffffff', 2.0);
        drawSeries(this.currentLap.throttle, 0, 110, isLight ? 'rgba(0,0,0,0.4)' : 'rgba(255,255,255,0.4)', 1.25);
        drawSeries(this.currentLap.rpm, 7000, 13500, isLight ? 'rgba(0,0,0,0.22)' : 'rgba(255,255,255,0.22)', 1.1);

        // Legend
        ctx.fillStyle = labelColor;
        ctx.font = '12px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillText('— Speed (km/h)   — Throttle (%)   — RPM   ·   500-point distance grid', pad, h - 12);
    }

    drawScoreGraph() {
        const ctx = this.scoreCtx;
        const w = this.scoreCanvas.width;
        const h = this.scoreCanvas.height;
        const pad = 28;
        const isLight = this.theme === 'light';
        const bg = isLight ? '#f5f5f5' : '#0a0a0a';
        const grid = isLight ? 'rgba(0,0,0,0.08)' : 'rgba(255,255,255,0.08)';
        const line = isLight ? '#000000' : '#ffffff';

        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, w, h);

        ctx.strokeStyle = grid;
        ctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
            const y = pad + (i / 4) * (h - 2 * pad);
            ctx.beginPath();
            ctx.moveTo(pad, y);
            ctx.lineTo(w - pad, y);
            ctx.stroke();
        }

        if (this.scoreSeries.length < 2) {
            ctx.fillStyle = isLight ? '#666666' : '#888888';
            ctx.font = '13px -apple-system, BlinkMacSystemFont, sans-serif';
            ctx.fillText('Click "Run Check" to score the lap via POST /score and visualize the control chart.', pad, h / 2);
            return;
        }

        const maxY = Math.max(1.5, Math.max(...this.scoreSeries) * 1.1);
        const threshY = pad + (1 - 1.0 / maxY) * (h - 2 * pad);

        // 1.0x control limit dashed line
        ctx.strokeStyle = '#e5534b';
        ctx.setLineDash([6, 5]);
        ctx.beginPath();
        ctx.moveTo(pad, threshY);
        ctx.lineTo(w - pad, threshY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Score line
        ctx.strokeStyle = line;
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        const limit = Math.max(2, this.playhead);
        for (let i = 0; i < limit; i++) {
            const x = pad + (i / 499) * (w - 2 * pad);
            const y = pad + (1 - this.scoreSeries[i] / maxY) * (h - 2 * pad);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();

        ctx.fillStyle = '#e5534b';
        ctx.font = '11px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillText('1.0x Empirical 99% Control Limit', pad + 6, threshY - 6);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    setTimeout(() => {
        new F1TelemetryApp();
        setTimeout(() => FramerAnimations.initPageAnimations(), 100);
    }, 10);
});