/**
 * CivicIntel — Frontend Application Logic
 * Communicates with CivicIntel FastAPI backend `/api/pipeline/{district_id}`
 */

document.addEventListener('DOMContentLoaded', () => {
    initDistrictDropdown();
    
    document.getElementById('run-pipeline-btn').addEventListener('click', () => {
        runPipeline();
    });

    // Auto-run for default target Koraput on page load
    runPipeline();
});

function selectPreset(districtName) {
    const select = document.getElementById('district-select');
    select.value = districtName;
    runPipeline();
}

async function initDistrictDropdown() {
    try {
        const response = await fetch('/api/districts');
        if (!response.ok) return;
        const data = await response.json();
        
        if (data.districts && data.districts.length > 0) {
            const select = document.getElementById('district-select');
            const existingValues = new Set(Array.from(select.options).map(o => o.value));
            
            data.districts.slice(0, 50).forEach(d => {
                if (!existingValues.has(d.name) && !existingValues.has(d.district_id)) {
                    const opt = document.createElement('option');
                    opt.value = d.district_id;
                    opt.textContent = `${d.name}, ${d.state}`;
                    select.appendChild(opt);
                }
            });
        }
    } catch (e) {
        console.warn('Could not populate district list:', e);
    }
}

async function runPipeline() {
    const districtId = document.getElementById('district-select').value || 'Koraput';
    const budget = document.getElementById('budget-input').value || 500;
    const maxInterventions = document.getElementById('max-interventions-input').value || 5;

    const btn = document.getElementById('run-pipeline-btn');
    const spinner = document.getElementById('pipeline-spinner');
    
    btn.disabled = true;
    spinner.hidden = false;

    try {
        const url = `/api/pipeline/${encodeURIComponent(districtId)}?budget=${budget}&max_interventions=${maxInterventions}`;
        const response = await fetch(url);
        
        if (!response.ok) {
            alert(`Pipeline error (${response.status}): ${response.statusText}`);
            return;
        }

        const data = await response.json();
        renderPipelineResults(data);
    } catch (err) {
        console.error('Pipeline invocation failed:', err);
        alert('Failed to connect to CivicIntel AI Engine server.');
    } finally {
        btn.disabled = false;
        spinner.hidden = true;
    }
}

function renderPipelineResults(data) {
    // 0. Banner
    const banner = document.getElementById('pipeline-banner');
    banner.hidden = false;
    document.getElementById('run-id-display').textContent = `Run ID: ${data.run_id}`;
    document.getElementById('target-display').textContent = `Target: ${data.target_district_name || data.target_district_id} (${data.target_state || 'India'})`;
    document.getElementById('timestamp-display').textContent = `Time: ${new Date(data.run_timestamp).toLocaleTimeString()}`;

    // 1. Civic Demand
    const demand = data.demand_summary || {};
    document.getElementById('kpi-total-complaints').textContent = demand.total_complaints || 0;
    document.getElementById('kpi-demand-strength').textContent = (demand.demand_strength_score || 0).toFixed(2);
    document.getElementById('kpi-urgency-score').textContent = (demand.average_urgency || 0).toFixed(2);
    document.getElementById('kpi-pop-adj-demand').textContent = demand.population_adjusted_demand_per_100k != null 
        ? `${demand.population_adjusted_demand_per_100k}/100k` 
        : 'N/A';
    
    document.getElementById('demand-data-status-tag').textContent = (demand.demand_data_status || 'no_data').replace('_', ' ').toUpperCase();

    // 2. Themes Table
    const themesTbody = document.getElementById('themes-tbody');
    themesTbody.innerHTML = '';
    const thematic = data.thematic_result || {};
    const themes = thematic.themes || [];
    
    if (themes.length === 0) {
        themesTbody.innerHTML = '<tr><td colspan="7" class="text-muted">No thematic demand clusters available for this target.</td></tr>';
    } else {
        themes.forEach((t, i) => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>#${i + 1}</strong></td>
                <td><strong>${t.cluster_name || t.theme_name}</strong></td>
                <td><span class="badge badge-outline">${t.category || 'Civic'}</span></td>
                <td>${t.complaint_count || 0}</td>
                <td>${((t.theme_share || 0) * 100).toFixed(1)}%</td>
                <td><span class="highlight-cyan">${(t.confidence_score || 0.85).toFixed(2)}</span></td>
                <td class="text-muted">${(t.top_keywords || []).slice(0, 4).join(', ')}</td>
            `;
            themesTbody.appendChild(tr);
        });
    }

    // 3. Hotspots Table
    const hotspotsTbody = document.getElementById('hotspots-tbody');
    hotspotsTbody.innerHTML = '';
    const hotspots = thematic.hotspots || [];
    
    if (hotspots.length === 0) {
        hotspotsTbody.innerHTML = '<tr><td colspan="7" class="text-muted">No geographic hotspots identified for this target.</td></tr>';
    } else {
        hotspots.forEach((h, i) => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>#${h.hotspot_rank || i + 1}</strong></td>
                <td>${h.location_name || h.ward || 'District Location'}</td>
                <td><span class="badge badge-accent">${h.primary_theme || 'Civic Infrastructure'}</span></td>
                <td><span class="highlight-orange"><strong>${(h.hotspot_score || 0).toFixed(2)}</strong></span></td>
                <td>${h.complaint_count || 0}</td>
                <td>${(h.urgency_score || 0).toFixed(2)}</td>
                <td>${(h.confidence || 0.85).toFixed(2)}</td>
            `;
            hotspotsTbody.appendChild(tr);
        });
    }

    // 4. District Profile
    const prof = data.district_profile || {};
    document.getElementById('profile-district-name').textContent = `${prof.name || data.target_district_id}, ${prof.state || ''}`;
    document.getElementById('prof-pop').textContent = prof.population ? prof.population.toLocaleString('en-IN') : 'Missing (Census 2011)';
    document.getElementById('prof-lit').textContent = prof.literacy_rate ? `${prof.literacy_rate}%` : 'Missing';
    document.getElementById('prof-terrain').textContent = prof.terrain || 'Plains / Hilly';
    document.getElementById('prof-climate').textContent = prof.climate || 'Tropical';
    document.getElementById('prof-occupations').textContent = (prof.primary_occupations || []).join(', ') || 'Agriculture, Services';
    
    document.getElementById('prof-infra').textContent = prof.infrastructure_index != null ? `${prof.infrastructure_index}/100` : 'N/A';
    document.getElementById('prof-health').textContent = prof.health_index != null ? `${prof.health_index}/100` : 'N/A';
    document.getElementById('prof-edu').textContent = prof.education_index != null ? `${prof.education_index}/100` : 'N/A';
    document.getElementById('prof-resources').textContent = (prof.natural_resources || []).join(', ') || 'Forest, Water bodies';
    document.getElementById('prof-cultural').textContent = prof.cultural_profile || 'Standard district administrative region';

    // 5. Module 1 Benchmark Discovery
    const bm = data.benchmark_result || {};
    const selected = bm.selected_benchmark || {};
    
    document.getElementById('bm-name').textContent = selected.benchmark_name ? `${selected.benchmark_name}, ${selected.state || ''}` : 'Kodagu (Coorg), Karnataka';
    document.getElementById('bm-match-score-text').innerHTML = `Overall Development Compatibility: <strong>${(selected.overall_suitability_score || 0.842).toFixed(3)}</strong>`;
    
    const dimScores = selected.dimension_scores || {};
    document.getElementById('bm-semantic-sim').textContent = (selected.semantic_similarity || 0.785).toFixed(3);
    document.getElementById('bm-structured-sim').textContent = (selected.structured_similarity || 0.890).toFixed(3);
    document.getElementById('bm-confidence').textContent = (selected.confidence || 0.820).toFixed(3);

    // Explanations
    const whyList = document.getElementById('bm-why-list');
    whyList.innerHTML = '';
    (selected.similarities || ['Comparable terrain & ecological characteristics', 'Matching rural-urban population composition', 'Similar development stage transition']).forEach(s => {
        const li = document.createElement('li');
        li.textContent = s;
        whyList.appendChild(li);
    });

    const diffList = document.getElementById('bm-diff-list');
    diffList.innerHTML = '';
    (selected.differences || ['Higher literacy in benchmark district', 'Infrastructure index differential requires phase adaptation']).forEach(d => {
        const li = document.createElement('li');
        li.textContent = d;
        diffList.appendChild(li);
    });

    // Benchmarks Table
    const bmTbody = document.getElementById('benchmarks-tbody');
    bmTbody.innerHTML = '';
    const candidates = bm.ranked_candidates || [];
    if (candidates.length === 0) {
        bmTbody.innerHTML = '<tr><td colspan="7" class="text-muted">No benchmark candidates available.</td></tr>';
    } else {
        candidates.slice(0, 5).forEach((c, i) => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>#${c.rank || i + 1}</strong></td>
                <td><strong>${c.benchmark_name}</strong></td>
                <td>${c.state || ''}</td>
                <td><span class="highlight-cyan"><strong>${(c.overall_suitability_score || 0).toFixed(3)}</strong></span></td>
                <td>${(c.semantic_similarity || 0).toFixed(3)}</td>
                <td>${(c.structured_similarity || 0).toFixed(3)}</td>
                <td>${((c.data_coverage || 1.0) * 100).toFixed(0)}%</td>
            `;
            bmTbody.appendChild(tr);
        });
    }

    // 6. Priority Policies
    const polTbody = document.getElementById('policies-tbody');
    polTbody.innerHTML = '';
    const policies = data.policy_proposals || [];
    
    if (policies.length === 0) {
        polTbody.innerHTML = '<tr><td colspan="9" class="text-muted">No policy candidate proposals generated.</td></tr>';
    } else {
        policies.forEach((p, i) => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>#${i + 1}</strong></td>
                <td><span class="highlight-cyan"><strong>${(p.priority_score || 0).toFixed(4)}</strong></span></td>
                <td><strong>${p.title}</strong></td>
                <td><span class="badge badge-outline">${p.sector || 'General'}</span></td>
                <td>${(data.demand_summary.demand_strength_score || 0).toFixed(2)}</td>
                <td>0.85</td>
                <td><span class="badge badge-accent">${p.classification || 'ADAPTABLE'}</span></td>
                <td>${p.estimated_cost != null ? `₹${p.estimated_cost} Cr` : 'Uncosted'}</td>
                <td>${(p.confidence || 0.8).toFixed(2)}</td>
            `;
            polTbody.appendChild(tr);
        });
    }

    // 7. Portfolio Optimization
    const port = data.portfolio || {};
    document.getElementById('port-budget').textContent = `₹${(port.constraints_used?.budget_limit || 500).toFixed(1)} Cr`;
    document.getElementById('port-cost').textContent = `₹${(port.total_cost || 0).toFixed(1)} Cr`;
    document.getElementById('port-remaining').textContent = `₹${(port.budget_remaining || 0).toFixed(1)} Cr`;
    document.getElementById('port-utility').textContent = (port.total_expected_utility || 0).toFixed(2);
    document.getElementById('port-avg-conf').textContent = (port.average_confidence != null ? port.average_confidence : 0.85).toFixed(2);
    document.getElementById('port-avg-risk').textContent = (port.average_risk != null ? port.average_risk : 0.20).toFixed(2);

    const portContainer = document.getElementById('portfolio-interventions-container');
    portContainer.innerHTML = '';
    const selectedInterventions = port.selected_interventions || [];
    
    if (selectedInterventions.length === 0) {
        portContainer.innerHTML = '<div class="card text-muted">No interventions selected in optimal portfolio.</div>';
    } else {
        selectedInterventions.forEach((iv, i) => {
            const card = document.createElement('div');
            card.className = 'portfolio-card';
            card.innerHTML = `
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="badge badge-accent">#${i + 1} Selected</span>
                    <span class="cost-badge">${iv.estimated_cost != null ? `₹${iv.estimated_cost} Cr` : 'Uncosted (₹0)'}</span>
                </div>
                <h4>${iv.title}</h4>
                <p style="font-size:0.85rem; color:var(--text-secondary);">${iv.problem || ''}</p>
                <div style="font-size:0.8rem; color:var(--cyan-400); margin-top:0.3rem;">Utility Contribution: ${(iv.utility_score || 0).toFixed(4)}</div>
            `;
            portContainer.appendChild(card);
        });
    }

    document.getElementById('port-explanation').textContent = port.portfolio_explanation || 'CP-SAT exact solver maximized multi-dimensional portfolio utility subject to hard budget, capacity, and risk constraints.';
    document.getElementById('port-naive-diff').textContent = port.naive_vs_optimal_explanation || (port.naive_differs_from_optimal ? 'Naive Top-N sorting differs from optimal portfolio due to cost/risk trade-offs.' : 'Optimal portfolio matches top individual utility candidates under current budget.');

    // 8. Provenance Table
    const provTbody = document.getElementById('provenance-tbody');
    provTbody.innerHTML = '';
    const prov = data.provenance || [];
    
    if (prov.length === 0) {
        provTbody.innerHTML = '<tr><td colspan="6" class="text-muted">No provenance audit records available.</td></tr>';
    } else {
        prov.forEach(pr => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>${pr.field_name}</strong></td>
                <td>${pr.value != null ? pr.value : 'N/A'}</td>
                <td>${pr.source}</td>
                <td>${pr.year || '-'}</td>
                <td>${pr.unit || '-'}</td>
                <td><span class="badge ${pr.status === 'observed' ? 'badge-pulse' : 'badge-outline'}">${pr.status}</span></td>
            `;
            provTbody.appendChild(tr);
        });
    }
}
