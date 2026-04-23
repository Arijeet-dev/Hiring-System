document.addEventListener('DOMContentLoaded', () => {
    // Sidebar Navigation
    const navItems = document.querySelectorAll('.nav-item');
    const tabContents = document.querySelectorAll('.tab-content');
    const pageTitle = document.getElementById('pageTitle');
    const pageSubtitle = document.getElementById('pageSubtitle');

    const pageMeta = {
        predictor: { title: "AI Based Predictor", subtitle: "Next-gen candidate screening engine" },
        database: { title: "Candidates Data", subtitle: "Dataset from hiring_data.csv (via SQLite)" },
        statistics: { title: "System Statistics", subtitle: "Model performance and analysis metrics" }
    };

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const target = item.dataset.target;
            
            navItems.forEach(i => i.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            item.classList.add('active');
            if (document.getElementById(target)) {
                document.getElementById(target).classList.add('active');
            }

            // Update Header
            if (pageMeta[target]) {
                pageTitle.textContent = pageMeta[target].title;
                pageSubtitle.textContent = pageMeta[target].subtitle;
            }
            
            if (target === 'database') loadDatabase();
            if (target === 'statistics') loadStatistics();
        });
    });

    // Predictor Logic
    const form = document.getElementById('predictionForm');
    const placeholder = document.getElementById('placeholder');
    const resultCard = document.getElementById('resultCard');
    const loader = document.getElementById('loader');
    const statusBadge = document.getElementById('statusBadge');
    const confidenceBar = document.getElementById('confidenceBar');
    const confidenceValue = document.getElementById('confidenceValue');
    const summaryText = document.getElementById('summaryText');

    let lastPrediction = null;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const formData = {
            education: document.getElementById('education').value,
            experience: parseFloat(document.getElementById('experience').value),
            projects: parseInt(document.getElementById('projects').value),
            salary: parseFloat(document.getElementById('salary').value),
            skills: document.getElementById('skills').value,
            certifications: document.getElementById('certifications').value
        };

        placeholder.classList.add('hidden');
        resultCard.classList.add('hidden');
        loader.classList.remove('hidden');

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(formData)
            });
            const result = await response.json();
            loader.classList.add('hidden');
            resultCard.classList.remove('hidden');

            const isHire = result.prediction === 'Hire';
            statusBadge.textContent = result.prediction;
            statusBadge.className = `status-badge ${isHire ? 'status-hire' : 'status-reject'}`;
            
            const prob = result.probability * 100;
            confidenceValue.textContent = `${prob.toFixed(1)}%`;
            confidenceBar.style.width = `${prob}%`;
            summaryText.textContent = isHire ? "Recommended for immediate recruitment. Qualifications exceed standard benchmarks." : "Does not meet current hiring standards. Core credentials lack the required depth.";
            
            lastPrediction = {
                decision: result.prediction,
                score: prob
            };
            
            const saveBtn = document.getElementById('saveCandidateBtn');
            if (saveBtn) {
                if (result.exists) {
                    saveBtn.style.display = 'none';
                } else {
                    saveBtn.style.display = 'block';
                }
            }
        } catch (err) {
            loader.classList.add('hidden');
            placeholder.classList.remove('hidden');
            alert("Backend connection error.");
        }
    });

    const saveBtn = document.getElementById('saveCandidateBtn');
    if (saveBtn) {
        saveBtn.addEventListener('click', async () => {
            if (!lastPrediction) return;
            
            const originalText = saveBtn.textContent;
            saveBtn.textContent = 'Saving...';
            
            const formData = {
                name: document.getElementById('name').value,
                education: document.getElementById('education').value,
                experience: parseFloat(document.getElementById('experience').value),
                projects: parseInt(document.getElementById('projects').value),
                salary: parseFloat(document.getElementById('salary').value),
                skills: document.getElementById('skills').value,
                certifications: document.getElementById('certifications').value,
                job_role: document.getElementById('jobRole') ? document.getElementById('jobRole').value : 'Unspecified',
                decision: lastPrediction.decision,
                ai_score: lastPrediction.score
            };

            try {
                const response = await fetch('/add_candidate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(formData)
                });
                
                if (response.ok) {
                    saveBtn.textContent = 'Saved Successfully!';
                    saveBtn.style.background = '#065F46';
                    setTimeout(() => {
                        saveBtn.textContent = originalText;
                        saveBtn.style.background = '';
                        const dbTabBtn = document.querySelector('[data-target="database"]');
                        if (dbTabBtn) dbTabBtn.click();
                    }, 1500);
                } else {
                    alert('Failed to save candidate.');
                    saveBtn.textContent = originalText;
                }
            } catch (err) {
                alert('Backend error while saving.');
                saveBtn.textContent = originalText;
            }
        });
    }

    // Database Logic
    async function loadDatabase() {
        const body = document.getElementById('dataBody');
        if (!body) return;
        body.innerHTML = '<tr><td colspan="5" style="text-align: center; padding: 40px;">Fetching records...</td></tr>';
        
        try {
            const res = await fetch('/data');
            const rawData = await res.json();
            const data = JSON.parse(rawData);
            
            body.innerHTML = '';
            data.forEach((row, index) => {
                const tr = document.createElement('tr');
                const isHire = row['Recruiter Decision'] === 'Hire';
                const cleanName = row.Name.replace(/[0-9]/g, '').trim();
                tr.innerHTML = `
                    <td style="color: rgba(255,255,255,0.4); font-weight: 600;">${index + 1}</td>
                    <td>${cleanName}</td>
                    <td>${row.Education}</td>
                    <td>${row['Experience (Years)']} Yrs</td>
                    <td>$${row['Salary Expectation ($)'].toLocaleString()}</td>
                    <td><span style="color: ${isHire ? '#22C55E' : '#EF4444'}; font-weight: 700;">${row['Recruiter Decision']}</span></td>
                `;
                body.appendChild(tr);
            });
        } catch (err) { 
            body.innerHTML = '<tr><td colspan="5" style="text-align: center; color: #EF4444; padding: 40px;">Data loading failed. Check backend connection.</td></tr>'; 
        }
    }

    const refreshBtn = document.getElementById('refreshData');
    if (refreshBtn) {
        refreshBtn.addEventListener('click', loadDatabase);
    }

    // Statistics Logic
    function loadStatistics() {
        const metricsContainer = document.getElementById('accuracyMetrics');
        if (!metricsContainer) return;

        // Model accuracy data from the last training run
        const accuracies = [
            { name: 'Logistic Regression', value: '97.0%' },
            { name: 'Random Forest', value: '94.0%' },
            { name: 'SVM (Best)', value: '97.5%' },
            { name: 'KNN', value: '94.5%' }
        ];

        metricsContainer.innerHTML = accuracies.map(m => `
            <div class="metric-box">
                <span class="metric-label">${m.name}</span>
                <span class="metric-value">${m.value}</span>
            </div>
        `).join('');
    }
});
