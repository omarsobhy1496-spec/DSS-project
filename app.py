import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="DSS Studio | AHP + TOPSIS + Sensitivity Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1B365D 0%, #2C6E7F 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        opacity: 0.92;
    }
    .step-badge {
        display: inline-block;
        background-color: #1B365D;
        color: white;
        padding: 0.25rem 0.8rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Saaty Scale & Constants
# ------------------------------------------------------------------------------
SAATY_VALUES = [
    1/9, 1/8, 1/7, 1/6, 1/5, 1/4, 1/3, 1/2,
    1.0,
    2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0
]

SAATY_LABELS = {
    1/9: "1/9 (Extreme Less Important)",
    1/8: "1/8 (Very Strong to Extreme Less)",
    1/7: "1/7 (Very Strong Less Important)",
    1/6: "1/6 (Strong to Very Strong Less)",
    1/5: "1/5 (Strong Less Important)",
    1/4: "1/4 (Moderate to Strong Less)",
    1/3: "1/3 (Moderate Less Important)",
    1/2: "1/2 (Equal to Moderate Less)",
    1.0: "1 (Equal Importance)",
    2.0: "2 (Equal to Moderate More)",
    3.0: "3 (Moderate More Important)",
    4.0: "4 (Moderate to Strong More)",
    5.0: "5 (Strong More Important)",
    6.0: "6 (Strong to Very Strong More)",
    7.0: "7 (Very Strong More Important)",
    8.0: "8 (Very Strong to Extreme More)",
    9.0: "9 (Extreme More Important)",
}

RI_TABLE = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49
}

DEFAULT_CRITERIA = [
    {"name": "Land / Lease Cost", "unit": "Thousand EGP/Mo", "type": "Cost (Min)"},
    {"name": "Delivery Time", "unit": "Hours", "type": "Cost (Min)"},
    {"name": "Roads Quality", "unit": "Score (1-10)", "type": "Benefit (Max)"},
    {"name": "Labor Availability", "unit": "Score (1-10)", "type": "Benefit (Max)"},
    {"name": "Risk Index", "unit": "Score (1-10)", "type": "Cost (Min)"},
]

DEFAULT_ALTERNATIVES = [
    "6th of October City",
    "10th of Ramadan City",
    "New Administrative Capital",
    "Borg El Arab (Alexandria)"
]

DEFAULT_RAW_DATA = np.array([
    [360.0, 14.0, 8.5, 8.5, 4.5],
    [330.0, 17.0, 8.0, 9.0, 3.5],
    [540.0, 16.0, 9.5, 6.0, 5.0],
    [255.0, 26.0, 7.5, 8.0, 3.0],
], dtype=float)

DEFAULT_UPPER_PAIRWISE = {
    (0, 1): 2.0,
    (0, 2): 2.0,
    (0, 3): 3.0,
    (0, 4): 4.0,
    (1, 2): 2.0,
    (1, 3): 2.0,
    (1, 4): 3.0,
    (2, 3): 2.0,
    (2, 4): 2.0,
    (3, 4): 2.0,
}

# ------------------------------------------------------------------------------
# Mathematical Functions: AHP, TOPSIS & Sensitivity Analysis (What-If)
# ------------------------------------------------------------------------------
def compute_ahp(matrix: np.ndarray):
    n = matrix.shape[0]
    col_sums = matrix.sum(axis=0)
    norm_matrix = matrix / col_sums
    weights = norm_matrix.mean(axis=1)

    if n <= 2:
        lambda_max = float(n)
        ci = 0.0
        ri = 0.0
        cr = 0.0
    else:
        weighted_sum = matrix @ weights
        lambda_max = float(np.mean(weighted_sum / weights))
        ci = (lambda_max - n) / (n - 1)
        ri = RI_TABLE.get(n, 1.49)
        cr = ci / ri if ri > 0 else 0.0

    return {
        "col_sums": col_sums,
        "norm_matrix": norm_matrix,
        "weights": weights,
        "lambda_max": lambda_max,
        "ci": ci,
        "ri": ri,
        "cr": cr,
        "is_consistent": cr < 0.10
    }


def compute_topsis(raw_matrix: np.ndarray, weights: np.ndarray, is_benefit: list[bool]):
    denom = np.sqrt(np.sum(raw_matrix ** 2, axis=0))
    denom = np.where(denom == 0, 1e-12, denom)
    norm_matrix = raw_matrix / denom

    weighted_matrix = norm_matrix * weights

    ideal_best = np.zeros(raw_matrix.shape[1])
    ideal_worst = np.zeros(raw_matrix.shape[1])

    for j, benefit in enumerate(is_benefit):
        if benefit:
            ideal_best[j] = np.max(weighted_matrix[:, j])
            ideal_worst[j] = np.min(weighted_matrix[:, j])
        else:
            ideal_best[j] = np.min(weighted_matrix[:, j])
            ideal_worst[j] = np.max(weighted_matrix[:, j])

    s_plus = np.sqrt(np.sum((weighted_matrix - ideal_best) ** 2, axis=1))
    s_minus = np.sqrt(np.sum((weighted_matrix - ideal_worst) ** 2, axis=1))

    total_dist = s_plus + s_minus
    closeness = np.where(total_dist == 0, 0.0, s_minus / total_dist)

    return {
        "norm_matrix": norm_matrix,
        "weighted_matrix": weighted_matrix,
        "ideal_best": ideal_best,
        "ideal_worst": ideal_worst,
        "s_plus": s_plus,
        "s_minus": s_minus,
        "closeness": closeness
    }


def run_sensitivity_analysis(
    raw_matrix: np.ndarray,
    base_weights: np.ndarray,
    is_benefit: list[bool],
    target_idx: int,
    alt_names: list[str],
    min_pct: int = 5,
    max_pct: int = 80,
    step_pct: int = 5
):
    """
    Varies the weight of `target_idx` from min_pct% to max_pct%, scales all other
    criteria weights proportionally so the total remains 1.0, and recomputes TOPSIS
    closeness scores at each point. Also detects rank crossover points.
    """
    weight_grid_pct = np.arange(min_pct, max_pct + 1, step_pct)
    other_indices = [i for i in range(len(base_weights)) if i != target_idx]
    other_sum = np.sum(base_weights[other_indices])

    records = []
    scores_matrix = np.zeros((len(weight_grid_pct), len(alt_names)))

    for idx_w, w_pct in enumerate(weight_grid_pct):
        w_target = w_pct / 100.0
        remaining = 1.0 - w_target
        new_weights = np.zeros_like(base_weights)
        new_weights[target_idx] = w_target

        if other_sum > 0:
            new_weights[other_indices] = base_weights[other_indices] * (remaining / other_sum)
        else:
            new_weights[other_indices] = remaining / len(other_indices)

        res = compute_topsis(raw_matrix, new_weights, is_benefit)
        scores_matrix[idx_w, :] = res["closeness"]

        for a_idx, alt in enumerate(alt_names):
            records.append({
                "Target Weight (%)": int(w_pct),
                "Alternative": alt,
                "Closeness C": float(res["closeness"][a_idx])
            })

    sens_df = pd.DataFrame(records)

    # Fine-grained grid (1% step) to detect exact crossover points where #1 changes
    fine_grid = np.linspace(min_pct / 100.0, max_pct / 100.0, 151)
    fine_winners = []
    fine_scores = np.zeros((len(fine_grid), len(alt_names)))
    for g_idx, w_t in enumerate(fine_grid):
        rem = 1.0 - w_t
        nw = np.zeros_like(base_weights)
        nw[target_idx] = w_t
        if other_sum > 0:
            nw[other_indices] = base_weights[other_indices] * (rem / other_sum)
        else:
            nw[other_indices] = rem / len(other_indices)
        c_vals = compute_topsis(raw_matrix, nw, is_benefit)["closeness"]
        fine_scores[g_idx, :] = c_vals
        fine_winners.append(alt_names[int(np.argmax(c_vals))])

    crossovers = []
    for k in range(1, len(fine_grid)):
        if fine_winners[k] != fine_winners[k - 1]:
            crossovers.append({
                "weight_pct": round(fine_grid[k] * 100, 1),
                "prev_winner": fine_winners[k - 1],
                "new_winner": fine_winners[k],
                "score": round(float(np.max(fine_scores[k])), 4)
            })

    never_wins = [alt for alt in alt_names if alt not in set(fine_winners)]

    return {
        "df": sens_df,
        "weight_grid_pct": weight_grid_pct,
        "scores_matrix": scores_matrix,
        "fine_grid_pct": fine_grid * 100,
        "fine_winners": fine_winners,
        "crossovers": crossovers,
        "never_wins": never_wins
    }


def format_reciprocal(val: float) -> str:
    if np.isclose(val, 1.0):
        return "1"
    if val > 1.0:
        return f"{int(round(val))}" if np.isclose(val, round(val)) else f"{val:.2f}"
    inv = 1.0 / val
    return f"1/{int(round(inv))}" if np.isclose(inv, round(inv)) else f"{val:.3f}"


# ------------------------------------------------------------------------------
# Sidebar: Quick Presets & Saaty Guide
# ------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ DSS Control Panel")
    if st.button("🔄 Reset to Default Fulfillment Case", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    st.markdown("---")
    st.subheader("📏 Saaty Scale Reference (1–9)")
    saaty_ref_df = pd.DataFrame({
        "Scale": ["1", "3", "5", "7", "9", "2, 4, 6, 8", "Reciprocals (1/2..1/9)"],
        "Definition": [
            "Equal importance",
            "Moderate importance",
            "Strong importance",
            "Very strong importance",
            "Extreme importance",
            "Intermediate values",
            "Inverse comparison (auto-filled)"
        ]
    })
    st.dataframe(saaty_ref_df, hide_index=True, use_container_width=True)

    st.info(
        "**Consistency Rule:**\n"
        "- **CR < 10% (0.10):** Consistent judgments (no contradiction).\n"
        "- **CR ≥ 10% (0.10):** Inconsistent judgments (contradiction exists; revise pairwise scores)."
    )

# ------------------------------------------------------------------------------
# Main Header
# ------------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>📊 Intelligent Decision Support System (AHP + TOPSIS + What-If Analysis)</h1>
    <p>Problem Definition → AHP Pairwise Weighting & Consistency Check → TOPSIS Ranking → Sensitivity Analysis</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# STEP 1: Organization & Business Problem Definition
# ==============================================================================
st.markdown('<span class="step-badge">STEP 1</span>', unsafe_allow_html=True)
st.subheader("1. Organization & Business Problem Definition")

col_org, col_prob = st.columns([1, 2])
with col_org:
    company_name = st.text_input(
        "Company / Organization Name",
        value="NileCart Logistics Egypt",
        placeholder="Enter company or institution name..."
    )
with col_prob:
    problem_statement = st.text_area(
        "Business Problem Statement",
        value="Selecting the optimal location for a new 3,000 sqm Fulfillment Center in Egypt to minimize lease costs, delivery time, and operational risks while maximizing highway connectivity and labor availability.",
        height=68
    )

st.markdown("---")

# ==============================================================================
# STEP 2: Select / Configure Criteria & Alternatives
# ==============================================================================
st.markdown('<span class="step-badge">STEP 2</span>', unsafe_allow_html=True)
st.subheader("2. Select & Configure Decision Criteria and Alternatives")

col_c_cfg, col_a_cfg = st.columns([1.4, 1])

with col_c_cfg:
    st.markdown("**A. Decision Criteria Configuration (Select 3 to 7 Criteria)**")
    num_criteria = st.number_input("Number of Criteria", min_value=3, max_value=7, value=5, step=1)

    criteria_names = []
    criteria_units = []
    criteria_types = []

    for i in range(int(num_criteria)):
        c1, c2, c3 = st.columns([2.2, 1.4, 1.5])
        def_c = DEFAULT_CRITERIA[i] if i < len(DEFAULT_CRITERIA) else {
            "name": f"Criterion {i+1}", "unit": "Score (1-10)", "type": "Benefit (Max)"
        }
        with c1:
            cname = st.text_input(f"Criterion {i+1} Name", value=def_c["name"], key=f"cname_{i}")
        with c2:
            cunit = st.text_input(f"Unit", value=def_c["unit"], key=f"cunit_{i}")
        with c3:
            ctype = st.selectbox(
                "Optimization Type",
                options=["Cost (Min)", "Benefit (Max)"],
                index=0 if def_c["type"] == "Cost (Min)" else 1,
                key=f"ctype_{i}"
            )
        criteria_names.append(cname.strip() or f"C{i+1}")
        criteria_units.append(cunit.strip())
        criteria_types.append(ctype)

with col_a_cfg:
    st.markdown("**B. Candidate Alternatives (2 to 6 Locations/Options)**")
    num_alts = st.number_input("Number of Alternatives", min_value=2, max_value=6, value=4, step=1)
    alt_names = []
    for a in range(int(num_alts)):
        def_a = DEFAULT_ALTERNATIVES[a] if a < len(DEFAULT_ALTERNATIVES) else f"Alternative {a+1}"
        aname = st.text_input(f"Alternative {a+1} Name", value=def_a, key=f"aname_{a}")
        alt_names.append(aname.strip() or f"Alt {a+1}")

st.markdown("---")

# ==============================================================================
# STEP 3: AHP Pairwise Comparison Matrix (Auto-Mirroring) & Consistency Check
# ==============================================================================
st.markdown('<span class="step-badge">STEP 3</span>', unsafe_allow_html=True)
st.subheader("3. AHP Pairwise Comparison Matrix (Saaty Scale 1–9 with Auto-Mirroring)")
st.caption(
    "Select how important the **Row Criterion** is compared to the **Column Criterion** using Saaty's 1–9 scale. "
    "The **mirror cell** $a_{ji} = 1 / a_{ij}$ is filled automatically in real time."
)

n_c = len(criteria_names)
ahp_matrix = np.ones((n_c, n_c), dtype=float)

header_cols = st.columns([1.8] + [1.3] * n_c)
header_cols[0].markdown("**Criteria Matrix**")
for j, cname in enumerate(criteria_names):
    header_cols[j + 1].markdown(f"**{cname}**")

for i in range(n_c):
    row_cols = st.columns([1.8] + [1.3] * n_c)
    row_cols[0].markdown(f"**{criteria_names[i]}**")
    for j in range(n_c):
        if i == j:
            ahp_matrix[i, j] = 1.0
            row_cols[j + 1].text_input(
                label=f"diag_{i}_{j}",
                value="1 (Diagonal)",
                disabled=True,
                label_visibility="collapsed",
                key=f"ahp_diag_{i}_{j}"
            )
        elif i < j:
            default_val = DEFAULT_UPPER_PAIRWISE.get((i, j), 1.0)
            default_idx = SAATY_VALUES.index(default_val) if default_val in SAATY_VALUES else SAATY_VALUES.index(1.0)
            selected_val = row_cols[j + 1].selectbox(
                label=f"Compare {criteria_names[i]} vs {criteria_names[j]}",
                options=SAATY_VALUES,
                index=default_idx,
                format_func=lambda x: SAATY_LABELS[x],
                label_visibility="collapsed",
                key=f"ahp_input_{i}_{j}"
            )
            ahp_matrix[i, j] = float(selected_val)
            ahp_matrix[j, i] = 1.0 / float(selected_val)
        else:
            mirror_val = ahp_matrix[i, j]
            row_cols[j + 1].text_input(
                label=f"mirror_{i}_{j}",
                value=f"🔄 {format_reciprocal(mirror_val)} ({mirror_val:.3f})",
                disabled=True,
                label_visibility="collapsed",
                key=f"ahp_mirror_{i}_{j}_{mirror_val:.6f}"
            )

ahp_res = compute_ahp(ahp_matrix)

st.markdown("#### AHP Consistency Verification & Calculated Weights")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Max Eigenvalue (λ_max)", f"{ahp_res['lambda_max']:.4f}")
m2.metric("Consistency Index (CI)", f"{ahp_res['ci']:.4f}")
m3.metric("Random Index (RI)", f"{ahp_res['ri']:.2f}")
m4.metric(
    "Consistency Ratio (CR)",
    f"{ahp_res['cr'] * 100:.2f}%",
    delta="Consistent (< 10%)" if ahp_res["is_consistent"] else "Inconsistent (≥ 10%)",
    delta_color="normal" if ahp_res["is_consistent"] else "inverse"
)

if ahp_res["is_consistent"]:
    st.success(
        f"✅ **Consistent Judgments (CR = {ahp_res['cr']*100:.2f}% < 10%):** "
        f"The decision maker's pairwise comparisons are **consistent** and there is **no contradiction** in the evaluations."
    )
else:
    st.error(
        f"⚠️ **Inconsistent Judgments (CR = {ahp_res['cr']*100:.2f}% ≥ 10%):** "
        f"The decision maker's pairwise comparisons are **inconsistent** (contradiction detected). "
        f"Please adjust the Saaty scale ratings above until CR drops below 10%."
    )

col_w_table, col_w_chart = st.columns([1.1, 1.2])
with col_w_table:
    weights_df = pd.DataFrame({
        "Criterion": criteria_names,
        "Direction": criteria_types,
        "AHP Weight": np.round(ahp_res["weights"], 4),
        "Weight (%)": np.round(ahp_res["weights"] * 100, 2)
    })
    st.dataframe(weights_df, hide_index=True, use_container_width=True)

with col_w_chart:
    fig_w = px.bar(
        weights_df,
        x="Criterion",
        y="Weight (%)",
        text="Weight (%)",
        title="Calculated Criteria Priority Weights (AHP)",
        color="Weight (%)",
        color_continuous_scale="Teal"
    )
    fig_w.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_w.update_layout(height=300, showlegend=False, coloraxis_showscale=False, yaxis_range=[0, max(weights_df["Weight (%)"]) * 1.25])
    st.plotly_chart(fig_w, use_container_width=True)

st.markdown("---")

# ==============================================================================
# STEP 4: Alternatives Evaluation Data & TOPSIS Execution
# ==============================================================================
st.markdown('<span class="step-badge">STEP 4</span>', unsafe_allow_html=True)
st.subheader("4. Alternatives Performance Matrix & TOPSIS Best Decision")
st.caption("Edit the performance values of each alternative across the selected criteria below, then run TOPSIS.")

init_matrix = np.zeros((len(alt_names), len(criteria_names)), dtype=float)
for r in range(len(alt_names)):
    for c in range(len(criteria_names)):
        if r < DEFAULT_RAW_DATA.shape[0] and c < DEFAULT_RAW_DATA.shape[1]:
            init_matrix[r, c] = DEFAULT_RAW_DATA[r, c]
        else:
            init_matrix[r, c] = 5.0

raw_df = pd.DataFrame(init_matrix, index=alt_names, columns=criteria_names)
edited_df = st.data_editor(
    raw_df,
    use_container_width=True,
    num_rows="fixed",
    key="topsis_raw_editor"
)

calculate_clicked = st.button("🚀 Calculate Best Decision (Run AHP + TOPSIS)", type="primary", use_container_width=True)

raw_vals = edited_df.to_numpy(dtype=float)
is_benefit_flags = [t == "Benefit (Max)" for t in criteria_types]
topsis_res = compute_topsis(raw_vals, ahp_res["weights"], is_benefit_flags)

results_df = pd.DataFrame({
    "Alternative": alt_names,
    "Distance to Ideal (S+)": np.round(topsis_res["s_plus"], 4),
    "Distance to Worst (S-)": np.round(topsis_res["s_minus"], 4),
    "TOPSIS Score (Ci*)": np.round(topsis_res["closeness"], 4),
})
results_df["Rank"] = results_df["TOPSIS Score (Ci*)"].rank(ascending=False, method="min").astype(int)
results_df = results_df.sort_values("Rank").reset_index(drop=True)

best_alt = results_df.loc[0, "Alternative"]
best_score = results_df.loc[0, "TOPSIS Score (Ci*)"]

st.markdown(f"### 🏆 Recommended Decision for **{company_name}**")
if not ahp_res["is_consistent"]:
    st.warning("⚠️ Note: Your AHP Consistency Ratio is currently ≥ 10%. Resolve the contradiction in Step 3 for a fully validated decision.")

st.info(
    f"**Best Choice:** **{best_alt}** (TOPSIS Closeness Score $C_i^* = {best_score:.4f}$)\n\n"
    f"**Why this option wins:** Under your AHP priority weights (led by **{criteria_names[int(np.argmax(ahp_res['weights']))]}** at "
    f"**{np.max(ahp_res['weights'])*100:.2f}%**), **{best_alt}** achieves the shortest Euclidean distance to the Positive Ideal Solution "
    f"($S^+ = {results_df.loc[0, 'Distance to Ideal (S+)']:.4f}$) and strong separation from the Negative Ideal Solution "
    f"($S^- = {results_df.loc[0, 'Distance to Worst (S-)']:.4f}$)."
)

col_rank_tbl, col_rank_cht = st.columns([1.1, 1.2])
with col_rank_tbl:
    st.markdown("**Final TOPSIS Ranking Table**")
    st.dataframe(results_df, hide_index=True, use_container_width=True)

with col_rank_cht:
    fig_topsis = px.bar(
        results_df,
        x="Alternative",
        y="TOPSIS Score (Ci*)",
        text="TOPSIS Score (Ci*)",
        color="TOPSIS Score (Ci*)",
        color_continuous_scale="Blues",
        title="TOPSIS Closeness Coefficient (Ci*) by Alternative"
    )
    fig_topsis.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig_topsis.update_layout(height=330, showlegend=False, coloraxis_showscale=False, yaxis_range=[0, 1.05])
    st.plotly_chart(fig_topsis, use_container_width=True)

with st.expander("🔍 View Step-by-Step TOPSIS & AHP Intermediate Matrices (For Verification)"):
    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Full AHP Matrix",
        "2. Normalized Matrix (R)",
        "3. Weighted Normalized (V)",
        "4. Ideal Solutions (A+ & A-)"
    ])
    with tab1:
        st.dataframe(pd.DataFrame(np.round(ahp_matrix, 4), index=criteria_names, columns=criteria_names), use_container_width=True)
    with tab2:
        st.dataframe(pd.DataFrame(np.round(topsis_res["norm_matrix"], 4), index=alt_names, columns=criteria_names), use_container_width=True)
    with tab3:
        st.dataframe(pd.DataFrame(np.round(topsis_res["weighted_matrix"], 4), index=alt_names, columns=criteria_names), use_container_width=True)
    with tab4:
        ideal_df = pd.DataFrame({
            "Criterion": criteria_names,
            "Direction": criteria_types,
            "Ideal Best (A+)": np.round(topsis_res["ideal_best"], 4),
            "Ideal Worst (A-)": np.round(topsis_res["ideal_worst"], 4)
        })
        st.dataframe(ideal_df, hide_index=True, use_container_width=True)

st.markdown("---")

# ==============================================================================
# STEP 5: Sensitivity Analysis (What-If Analysis on Criteria Weights)
# ==============================================================================
st.markdown('<span class="step-badge">STEP 5</span>', unsafe_allow_html=True)
st.subheader("5. Is the Decision Robust? — Sensitivity Analysis (What-If Analysis)")
st.caption(
    "Explore how changing the weight of any selected criterion (while proportionally scaling all other criteria weights so their sum remains 100%) "
    "affects the TOPSIS Closeness Coefficient ($C_i^*$) and alternative rankings."
)

s_col1, s_col2, s_col3 = st.columns([1.5, 1.5, 1])
with s_col1:
    selected_crit_name = st.selectbox(
        "Select Criterion to Vary (What-If Target)",
        options=criteria_names,
        index=0,
        key="sens_target_criterion"
    )
    target_crit_idx = criteria_names.index(selected_crit_name)

with s_col2:
    weight_range = st.slider(
        f"Weight Range for '{selected_crit_name}' (%)",
        min_value=5,
        max_value=85,
        value=(10, 60),
        step=5,
        key="sens_weight_range"
    )

with s_col3:
    current_base_w_pct = round(float(ahp_res["weights"][target_crit_idx]) * 100, 1)
    st.metric(
        f"Current AHP Weight ({selected_crit_name})",
        f"{current_base_w_pct:.1f}%"
    )

sens_res = run_sensitivity_analysis(
    raw_matrix=raw_vals,
    base_weights=ahp_res["weights"],
    is_benefit=is_benefit_flags,
    target_idx=target_crit_idx,
    alt_names=alt_names,
    min_pct=weight_range[0],
    max_pct=weight_range[1],
    step_pct=5
)

fig_sens = go.Figure()
palette = ["#E67E22", "#1B365D", "#64748B", "#0D9488", "#8B5CF6", "#DC2626"]

for a_idx, alt in enumerate(alt_names):
    alt_sub = sens_res["df"][sens_res["df"]["Alternative"] == alt]
    fig_sens.add_trace(go.Scatter(
        x=alt_sub["Target Weight (%)"],
        y=alt_sub["Closeness C"],
        mode="lines+markers",
        name=alt,
        line=dict(width=3, color=palette[a_idx % len(palette)]),
        marker=dict(size=8)
    ))

if weight_range[0] <= current_base_w_pct <= weight_range[1]:
    fig_sens.add_vline(
        x=current_base_w_pct,
        line_dash="dot",
        line_color="#16A34A",
        annotation_text=f"Current AHP Weight = {current_base_w_pct:.1f}%",
        annotation_position="bottom right"
    )

for co in sens_res["crossovers"]:
    fig_sens.add_vline(
        x=co["weight_pct"],
        line_dash="dash",
        line_color="#D97706",
        annotation_text=f"{co['new_winner']} overtakes ≈ {co['weight_pct']:.0f}%",
        annotation_position="top right"
    )

fig_sens.update_layout(
    title=f"How the Closeness Coefficient (C) Changes with '{selected_crit_name}' Weight ({weight_range[0]}% to {weight_range[1]}%)",
    xaxis_title=f"Weight of {selected_crit_name} (%)",
    yaxis_title="Closeness Coefficient C",
    yaxis_range=[0.0, 1.02],
    height=430,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    hovermode="x unified"
)
st.plotly_chart(fig_sens, use_container_width=True)

st.markdown("#### 📝 Automated Sensitivity Analysis Interpretation (تفسير الرسم البياني والتغييرات)")

initial_winner = sens_res["fine_winners"][0]
final_winner = sens_res["fine_winners"][-1]
crossovers = sens_res["crossovers"]
never_wins = sens_res["never_wins"]

en_bullets = []
ar_bullets = []

if len(crossovers) == 0:
    en_bullets.append(
        f"**Decision is Highly Robust:** Across the entire tested range (**{weight_range[0]}% to {weight_range[1]}%**) for "
        f"**{selected_crit_name}**, **{initial_winner}** remains in **1st place** without any rank reversal."
    )
    ar_bullets.append(
        f"**القرار مستقر وثابت جداً (Robust):** على مدار المدى بالكامل من **{weight_range[0]}% إلى {weight_range[1]}%** لوزن معيار "
        f"**{selected_crit_name}**، يظل بديل **{initial_winner}** في **المركز الأول** دون أي تغير في الترتيب الأول."
    )
else:
    first_co = crossovers[0]
    en_bullets.append(
        f"**Up to ~{first_co['weight_pct']:.0f}%:** **{first_co['prev_winner']}** stays in 1st place."
    )
    ar_bullets.append(
        f"**حتى وزن {first_co['weight_pct']:.0f}% تقريباً:** يظل بديل **{first_co['prev_winner']}** في المركز الأول."
    )
    for co in crossovers:
        en_bullets.append(
            f"**Above ~{co['weight_pct']:.0f}%:** The lines cross and **{co['new_winner']}** overtakes 1st place (with $C_i^* \\approx {co['score']:.3f}$)."
        )
        ar_bullets.append(
            f"**بعد وزن {co['weight_pct']:.0f}% تقريباً:** تتقاطع المنحنيات ويتقدم بديل **{co['new_winner']}** ليأخذ المركز الأول (بدرجة قرب $C_i^* \\approx {co['score']:.3f}$)."
        )

if never_wins:
    never_str = ", ".join(f"**{x}**" for x in never_wins)
    en_bullets.append(
        f"**Alternatives that never reach 1st place in this range:** {never_str} never take the lead regardless of how much **{selected_crit_name}** changes within {weight_range[0]}%–{weight_range[1]}%."
    )
    ar_bullets.append(
        f"**بدائل لا تصل للمركز الأول في هذا المدى:** {never_str} لا تفوز بالمركز الأول مهما تغير وزن **{selected_crit_name}** بين {weight_range[0]}% و {weight_range[1]}%."
    )

start_scores = sens_res["scores_matrix"][0, :]
end_scores = sens_res["scores_matrix"][-1, :]
start_order = [alt_names[i] for i in np.argsort(-start_scores)]
end_order = [alt_names[i] for i in np.argsort(-end_scores)]

en_bullets.append(
    f"**Full Ranking Shift:** At **{weight_range[0]}%**, ranking is `{' > '.join(start_order)}`. "
    f"At **{weight_range[1]}%**, ranking becomes `{' > '.join(end_order)}`."
)
ar_bullets.append(
    f"**تغير الترتيب الكامل:** عند وزن **{weight_range[0]}%** يكون الترتيب `{' > '.join(start_order)}`. "
    f"وعند وزن **{weight_range[1]}%** يصبح الترتيب `{' > '.join(end_order)}`."
)

col_exp_en, col_exp_ar = st.columns(2)
with col_exp_en:
    st.markdown("**English Management Summary**")
    for b in en_bullets:
        st.markdown(f"- {b}")
    if len(crossovers) == 0:
        st.success(f"**Message to Management:** Choose **{initial_winner}** with high confidence; moderate shifts in **{selected_crit_name}** do not alter the optimal choice.")
    else:
        st.warning(
            f"**Message to Management:** Choose **{initial_winner}** unless **{selected_crit_name}** exceeds **~{crossovers[0]['weight_pct']:.0f}%** priority, "
            f"in which case switch to **{crossovers[0]['new_winner']}**."
        )

with col_exp_ar:
    st.markdown("**الملخص التفسيري للإدارة (بالعربية)**")
    for b in ar_bullets:
        st.markdown(f"- {b}")
    if len(crossovers) == 0:
        st.success(f"**الرسالة للإدارة:** اختر **{initial_winner}** بثقة؛ لأن تغير وزن **{selected_crit_name}** في هذا المدى لا يغير القرار الأفضل.")
    else:
        st.warning(
            f"**الرسالة للإدارة:** اختر **{initial_winner}** ما لم ترتفع أهمية **{selected_crit_name}** لتتجاوز **~{crossovers[0]['weight_pct']:.0f}%**، "
            f"فعندها يتفوق **{crossovers[0]['new_winner']}**."
        )
