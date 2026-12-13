# Module 1 Technical Specification: Latent Renal Function State for Personalised Vancomycin QSP-ML

**Version:** 0.2 (revised after internal review) · **Date:** 10 December 2026  
**Parent document:** Vancomycin_QSP-ML_model_hypotheses.md

---

## 1. Scientific Rationale & Knowledge Gap

### What is already established
- Static creatinine equations (Cockcroft–Gault, CKD-EPI Cr) fail in critically ill sepsis (non-steady-state lag, augmented renal clearance [ARC], fluid dilution) and in low-muscle-mass/sarcopenic patients (overestimating GFR due to low creatinine generation).
- Single-axis corrections improve over static creatinine alone: **CKD-EPI Cr–CysC** mitigates muscle-mass bias (Frazee et al. 2014, 2017; Chung et al. 2013; Barreto et al. 2019; Wansing et al. 2026), **kinetic eGFR** addresses acute SCr lag (Jelliffe 2002; Chen 2013), **8-hour urinary CrCl** improves ARC detection (Udy et al. 2013; Baptista et al. 2014), and a **dynamic creatinine compartment model** outperforms static eGFR and raw measured CrCl for beta-lactam clearance in Western ICU patients (Ullah et al. 2021).

### The unresolved knowledge gap
In Indian tertiary ICU patients with sepsis and undernutrition/sarcopenia, **all steady-state creatinine assumptions fail simultaneously**:
1. **Lower basal GFR and markedly lower creatinine generation:** Healthy Indian adults have lower basal measured GFR (~79–82 mL/min/1.73 m²; Barai et al. 2008; Kumar et al. 2018; Yadav et al. 2024) and lower daily creatinine excretion (14.7 mg/kg/day in males, 12.4 mg/kg/day in females; Kumar et al. 2018) than Western reference cohorts (the size of that difference, taken here as ~25–35%, is this document's comparison and is not a figure from the Kumar abstract), causing CKD-EPI Cr (2021) to overestimate measured GFR by ~19 mL/min/1.73 m² (Yadav et al. 2024).
2. **Simultaneous acute ICU perturbations:** Acute sepsis further suppresses creatinine production (Doi et al. 2009), positive fluid balance dilutes serum creatinine (Macedo et al. 2010), early hyperdynamic sepsis recruits renal functional reserve into ARC while later injury drives decline (ARC: Udy et al. 2013; Baptista et al. 2014; a doubling of vancomycin half-life between Day 1 and Day 3 in an Indian medical ICU: Mali et al. 2019, a 15-patient PK study that does not itself measure ARC or renal reserve), and co-administered organic anion/cation transporter (OAT3/OCT2) inhibitors such as piperacillin–tazobactam raise creatinine by ~8% without altering true GFR or cystatin C (Miano et al. 2022; Alosaimy et al. 2024).
3. **Lack of coupled multi-marker latent-state inference:** Existing tools correct one failure mode at a time (kinetic eGFR ignores muscle mass/secretion; Cr–CysC ignores non-steady-state dynamics and fluid dilution; Ullah et al. 2021 models creatinine without cystatin C, fluid balance, or vancomycin unbound fraction).

> **Knowledge gap:** We do not yet know whether jointly inferring **latent time-varying GFR**, **dynamic creatinine generation ($G_{\text{Cr}}$)**, and **tubular creatinine secretion** from routine multimodal renal biomarkers inside a mechanistic mass-balance state-space model tracks non-stationary vancomycin clearance ($CL_{\text{vanc}}(t)$) more accurately than single-correction empirical benchmarks (CKD-EPI Cr–CysC, kinetic eGFR, timed urinary CrCl, and standard MAP-Bayesian PopPK) in low-muscle-mass, septic Indian ICU patients.

---

## 2. Refined Falsifiable Hypotheses (Module 1)

To avoid conflating **real-time state tracking (nowcasting)** with **multi-day trajectory forecasting** (which depends on haemodynamic and nephrotoxic drivers in Modules 2 and 3), Hypothesis 1 is split into two distinct, falsifiable claims:

- **Hypothesis 1a (Unbiased real-time clearance tracking — Module 1 standalone):**  
  In low-muscle-mass and septic ICU patients, a mechanistic state-space model jointly inferring latent $\text{GFR}(t)$, $G_{\text{Cr}}(t)$, and tubular secretion from serial creatinine, cystatin C, muscle-mass prior, fluid balance, albumin, and timed 4–8 h urinary creatinine excretion predicts *contemporaneous* total and unbound vancomycin clearance ($CL_{\text{vanc}}(t)$) and *a priori* (pre-TDM) Day 1–5 vancomycin concentrations/$\text{AUC}_{24}$ with lower bias and lower RMSE than Cockcroft–Gault, CKD-EPI Cr, CKD-EPI Cr–CysC, kinetic eGFR, and raw timed 4–8 h urinary CrCl.

- **Hypothesis 1b (Tracking clearance drift across non-stationary transitions — Module 1 + minimal Module 2/3 boundary covariates):**  
  Across Days 1–5 of therapy (early ARC $\rightarrow$ subsequent GFR decline, or recovery), sequential Bayesian updating of Module 1’s latent renal state tracks individual within-patient clearance drift ($\Delta CL_{\text{vanc}}$) more accurately—and predicts held-out Day 3–5 concentrations from Day 1–2 biomarker + Day 1 TDM trajectories better—than a standard time-invariant MAP-Bayesian 2-compartment PopPK model (or a PopPK model updated with static/lagged SCr).

  *Boundary note:* Forecasting *unobserved future* inflection points (predicting on Day 1 that a currently hyperfiltering patient will suffer AKI on Day 4) is explicitly deferred to **Modules 1 + 2 + 3 coupled**, because the causal triggers of future decline (vasopressors, inflammation, cumulative vancomycin exposure, co-nephrotoxins) live outside Module 1.

---

## 3. Minimal Identifiable State-Space Model (ODE Formulation)

### 3.1 Unit Convention
All ODEs use **mass in $\text{mg}$**, **volume in $\text{L}$**, and **time in $\text{h}$**, so all clearances and GFR are in **$\text{L/h}$** and all internal concentrations are in **$\text{mg/L}$**.
- Clinical conversions:
  - $1\ \text{L/h} = 16.667\ \text{mL/min}$ ($100\ \text{mL/min} = 6.0\ \text{L/h}$)
  - Serum creatinine: $C_{\text{Cr}}\ [\text{mg/dL}] = C_{\text{Cr}}\ [\text{mg/L}] / 10$ ($1\ \text{mg/dL} = 10\ \text{mg/L} = 88.42\ \mu\text{mol/L}$)
  - Cystatin C: $\text{mg/L}$ directly
  - Vancomycin: $\text{mg/L} = \mu\text{g/mL}$ directly

### 3.2 Latent Renal Function Trajectory $\text{GFR}_i(t)$
For patient $i$, true glomerular filtration rate $\text{GFR}_i(t) > 0$ ($\text{L/h}$) is modelled in log-space to guarantee positivity and proportional noise:

$$\log \text{GFR}_i(t) = \log \text{GFR}_{i,0} + x_i(t)$$

Two equivalent discretizations are specified to match the project’s two workflows:
- **Offline calibration (~35-patient cohort; Stan / PyMC / JAX / NONMEM):**  
  Discrete 12-hour or 24-hour autoregressive AR(1) inter-occasion state (following Ullah et al. 2021, where AR(1) IOV improved AIC by $-49.0$ over independent IOV):
  $$x_{i,k} = \rho_{\text{GFR}} \, x_{i,k-1} + \omega_{\text{GFR}} \, \varepsilon_{i,k}, \qquad \varepsilon_{i,k} \sim \mathcal{N}(0,1), \quad \rho_{\text{GFR}} \in (0,1)$$
- **Online bedside filtering / digital twin (EKF / UKF / particle filter):**  
  Continuous-time damped local-linear drift (or Ornstein–Uhlenbeck) SDE:
  $$dx_i(t) = v_i(t)\,dt + \sigma_g\,dW_{1,i}(t), \qquad dv_i(t) = -\frac{1}{\tau_v}\,v_i(t)\,dt + \sigma_v\,dW_{2,i}(t)$$
  where $v_i(t)$ is the instantaneous log-GFR velocity (detecting acute decline or ARC onset) damped with relaxation time $\tau_v \approx 24\text{–}48\ \text{h}$ so multi-day extrapolations do not diverge unphysically without new observations.

### 3.3 Creatinine Mass-Balance Compartment
Writing the ODE in **total body mass** $A_{\text{Cr},i}(t)$ ($\text{mg}$) automatically conserves mass under time-varying fluid accumulation without requiring noisy numerical derivatives of fluid balance:

$$\frac{dA_{\text{Cr},i}}{dt} = G_{\text{Cr},i}(t) - \left(\text{GFR}_i(t) + CL_{\text{sec,Cr},i}(t) + CL_{\text{nr,Cr}}\right)\frac{A_{\text{Cr},i}(t)}{V_{\text{Cr},i}(t)}$$

$$C_{\text{Cr},i}(t) = \frac{A_{\text{Cr},i}(t)}{V_{\text{Cr},i}(t)}$$

with mechanistic sub-models:
1. **Fluid-adjusted distribution volume** (Macedo et al. 2010):
   $$V_{\text{Cr},i}(t) = \phi_{\text{TBW,sex}} \cdot \text{WT}_{i,0} + \gamma_{\text{FB}} \cdot \text{CFB}_i(t)$$
   where $\text{WT}_{i,0}$ is dry/admission body weight (kg), $\phi_{\text{TBW}} \approx 0.60\ \text{L/kg}$ (male) / $0.55\ \text{L/kg}$ (female), $\text{CFB}_i(t)$ is cumulative net fluid balance (L; borrowed from Module 2), and $\gamma_{\text{FB}} = 1.0$ (fixed baseline; sensitivity tested in $[0.8, 1.0]$).
2. **Creatinine generation rate** $G_{\text{Cr},i}(t)$ ($\text{mg/h}$):
   $$G_{\text{Cr},i}(t) = G_{\text{Cr},i,0} \cdot s_{\text{sep},i}(t)$$
   - **Baseline generation prior** anchored to Indian adult excretion data (Kumar et al. 2018) and scaled by a muscle-mass proxy $M_i$ (preferred hierarchy: opportunistic L3 CT skeletal muscle area $\rightarrow$ mid-upper arm/calf circumference $\rightarrow$ ideal/lean body weight; never unadjusted oedematous weight):
     $$G_{\text{Cr},i,0} = \theta_{G,\text{sex}} \cdot \left(\frac{M_i}{M_{\text{ref}}}\right)^{\beta_M} \cdot e^{\eta_{G,i}}$$
     Using a random effect $\eta_{G,i}$ captures unmeasured dietary creatine/vegetarian intake differences (Kumar et al. 2018).
   - **Acute sepsis/immobilization suppression** (Doi et al. 2009):
     $$s_{\text{sep},i}(t) = 1 - \delta_{\text{sep},i}\left(1 - e^{-k_{\text{sep}} t}\right), \qquad \delta_{\text{sep},i} \in [0, 0.45]$$
     *Identifiability rule:* $\delta_{\text{sep},i}$ is strongly shrunk toward a population prior unless serial cystatin C and/or timed urinary creatinine observations are present.
3. **Tubular creatinine secretion state** $CL_{\text{sec,Cr},i}(t)$ ($\text{L/h}$):
   Captures inverse-GFR hypersecretion by remnant tubules (Shemesh et al. 1985) and reversible competitive blockade by OAT3/OCT2 inhibitors such as piperacillin–tazobactam, trimethoprim, or cimetidine (Miano et al. 2022; Alosaimy et al. 2024):
   $$CL_{\text{sec,Cr},i}(t) = \text{GFR}_i(t) \cdot f_{\text{sec,base}}\!\big(\text{GFR}_i(t)\big) \cdot \left(1 - \theta_{\text{block}} \, I_{\text{block},i}(t)\right) \cdot e^{\eta_{\text{sec},i}}$$
   $$f_{\text{sec,base}}(\text{GFR}) = \min\!\left(f_{\text{sec,max}},\; f_{\text{sec,0}} \left(\frac{\text{GFR}}{\text{GFR}_{\text{ref}}}\right)^{-\gamma_{\text{sec}}}\right)$$
   where $I_{\text{block},i}(t) \in [0,1]$ is the active secretion-blocker exposure indicator (e.g., piperacillin–tazobactam on-treatment smoothed with a ~6 h wash-in/wash-out lag).

### 3.4 Cystatin C Mass-Balance Compartment
Cystatin C (13.3 kDa) equilibrates in extracellular water (ECW), is freely filtered with virtually no intact urinary excretion ($<0.5\%$, catabolized in proximal tubules; Tenstad et al. 1996), and has a substantial **non-renal clearance** that prevents concentration blow-up in anuric AKI (Sjöström et al. 2005):

$$\frac{dA_{\text{CysC},i}}{dt} = G_{\text{CysC},i}(t) - \left(S_{\text{CysC}} \cdot \text{GFR}_i(t) + CL_{\text{nr,CysC},i}\right)\frac{A_{\text{CysC},i}(t)}{V_{\text{CysC},i}(t)}$$

$$C_{\text{CysC},i}(t) = \frac{A_{\text{CysC},i}(t)}{V_{\text{CysC},i}(t)}$$

with:
- **ECW-scaled volume:** $V_{\text{CysC},i}(t) = \phi_{\text{ECW}} \cdot \text{WT}_{i,0} + \gamma_{\text{ECW}} \cdot \text{CFB}_i(t)$ ($\phi_{\text{ECW}} \approx 0.22\ \text{L/kg}$, $\gamma_{\text{ECW}} \approx 0.8$). Because $V_{\text{CysC}} \approx \frac{1}{3} V_{\text{Cr}}$, cystatin C has a ~3× shorter half-life (~1.5 h vs. ~4.4 h at normal Indian GFR), providing rapid dynamic sensitivity to acute GFR shifts.
- **Production rate with glucocorticoid confounder modifier** (Sjöström et al. 2005; Risch et al. 2001; Pianta et al. 2017; Zhu et al. 2019; Tsushita et al. 2020; Larsson et al. 2022):
  $$G_{\text{CysC},i}(t) = G_{\text{CysC,ref}} \cdot \left(\frac{\text{BSA}_i}{1.73}\right) \cdot \left(1 + \theta_{\text{steroid}} \cdot \max\!\big(0,\; D_{\text{pred},i}(t) - D_{\text{thr}}\big)\right) \cdot e^{\eta_{\text{CysC},i}}$$
  where $D_{\text{pred},i}(t)$ is daily prednisolone-equivalent glucocorticoid dose ($\text{mg/kg/day}$, with threshold $D_{\text{thr}} = 0.17\ \text{mg/kg/day}$ per Tsushita et al. 2020; or a simple binary high-dose dexamethasone/prednisolone indicator for the 35-patient cohort to save degrees of freedom). **From 14 December 2026 the term applies to prednisolone and dexamethasone only**: $D_{\text{pred},i}(t)$ counts those two drugs and nothing else. Tsushita et al. (2020) found the eGFRcys/eGFRcreat ratio falling with prednisolone dose and no relation for hydrocortisone or methylprednisolone; dexamethasone raised cystatin C without a matching change in creatinine or injury markers in patients (Pianta et al. 2017) and raised its production in rats (Zhu et al. 2019). Hydrocortisone and methylprednisolone are accepted in the drug chart, listed in the QC issues and given no effect. Optional sensitivity covariate: $\log(\text{CRP})$ (Knight et al. 2004; Larsson et al. 2022).
- **Non-renal clearance:** $CL_{\text{nr,CysC},i} = CL_{\text{nr,CysC,ref}} \cdot (\text{BSA}_i / 1.73) \cdot e^{\eta_{\text{nr,CysC},i}}$ ($\approx 22.3\ \text{mL/min/1.73 m}^2 = 1.34\ \text{L/h/1.73 m}^2$ for $S_{\text{CysC}} = 1.0$; Sjöström et al. 2005).
- *Known biological boundary condition:* Selective glomerular hypofiltration / shrunken pore syndrome (Malmgren et al. 2023; Åkesson et al. 2025) lowers $S_{\text{CysC}}$ relative to small solutes; kept fixed at $S_{\text{CysC}} = 1.0$ in Module 1 and flagged for evaluation under Module 5 (diabetic kidney disease stratum).

### 3.5 Coupled 2-Compartment Vancomycin PK Backbone
Following established adult/ICU 2-compartment models (Thomson et al. 2009; Goti et al. 2018; Colin et al. 2019; Llopis-Salvia et al. 2006):

$$\frac{dA_{1,i}}{dt} = R_{\text{inf},i}(t) - \frac{CL_{\text{vanc},i}(t) + Q_i}{V_{1,i}(t)} A_{1,i}(t) + \frac{Q_i}{V_{2,i}} A_{2,i}(t)$$

$$\frac{dA_{2,i}}{dt} = \frac{Q_i}{V_{1,i}(t)} A_{1,i}(t) - \frac{Q_i}{V_{2,i}} A_{2,i}(t)$$

$$C_{\text{vanc,total},i}(t) = \frac{A_{1,i}(t)}{V_{1,i}(t)}, \qquad C_{\text{vanc,free},i}(t) = f_{u,i}(t) \cdot C_{\text{vanc,total},i}(t)$$

- **Mechanistic clearance coupling (core Module 1 link):**
  $$CL_{\text{vanc},i}(t) = \kappa_{\text{tub}} \cdot f_{u,i}(t) \cdot \text{GFR}_i(t) + CL_{\text{nr,vanc},i}$$
  where:
  - $f_{u,i}(t)$ is the unbound vancomycin fraction driven by serum albumin (Oyaert et al. 2015):
    $$f_{u,i}(t) = \frac{1}{1 + K_{\text{alb}} \cdot \text{Alb}_i(t) + K_{\text{other}}}$$
  - $\kappa_{\text{tub}} \approx 1.15$ represents net renal clearance relative to pure unbound filtration $f_u \cdot \text{GFR}$ (accounting for minor active tubular secretion/reabsorption; Matzke et al. 1984; Emoto et al. 2018).
  - $CL_{\text{nr,vanc},i} \approx 0.25\ \text{L/h}$ ($\approx 4.2\ \text{mL/min}$ for a 60 kg adult; Moellering et al. 1981; Matzke et al. 1984) ensures realistic clearance in severe/anuric AKI.
- **Distribution volumes in Module 1 standalone:** $V_{1,i}$, $V_{2,i}$, and $Q_i$ are allometrically scaled to body weight ($\text{WT}/70$ with exponent $1.0$ for volumes and $0.75$ for $Q$). Dynamic fluid/albumin effects on $V_1(t)$ and $V_2(t)$ are explicitly handed off to **Module 2** (with optional $\gamma_{V1}\cdot\text{CFB}_i(t)$ tested as a Module 1$\leftrightarrow$2 bridge sensitivity analysis).

### 3.6 Initial Conditions ($t = 0$)
At ICU/vancomycin initiation ($t = 0$), patients are frequently *not* at steady state. To avoid imposing false steady state:
- $A_{\text{Cr},i}(0) = C_{\text{Cr},i,\text{obs}}(0) \cdot V_{\text{Cr},i}(0) \cdot e^{\epsilon_{0,\text{Cr}}}$ (anchored to baseline measured SCr with measurement-error prior).
- $A_{\text{CysC},i}(0) = C_{\text{CysC},i,\text{obs}}(0) \cdot V_{\text{CysC},i}(0) \cdot e^{\epsilon_{0,\text{CysC}}}$ (when baseline CysC is measured; otherwise initialized at quasi-steady state $G_{\text{CysC},i}(0) / (\text{GFR}_{i,0} + CL_{\text{nr,CysC},i})$).
- $A_{1,i}(0) = A_{2,i}(0) = 0$ (or carried forward from prior dosing history if vancomycin was started pre-ICU).

---

## 4. Observation Model & Role of Each Clinical Input

Missing observations (e.g., cystatin C measured only on Days 1 & 3, or absent timed urine collections in retrospective EHR data) are handled natively by omitting unobserved likelihood terms and letting the state-space prior propagate uncertainty.

| Tier | Clinical Input | Likelihood / Role in Module 1 | Noise / Confounder Handling |
| :--- | :--- | :--- | :--- |
| **Core state observation** | Serial serum creatinine $y_{\text{Cr},ij}$ | $\log y_{\text{Cr},ij} \sim \mathcal{N}\!\big(\log C_{\text{Cr},i}(t_{ij}),\; \sigma_{\text{Cr}}^2\big)$ | $\sigma_{\text{Cr}} \approx 0.05$; IDMS-traceable enzymatic preferred over Jaffe |
| **Core state observation** | Serial serum cystatin C $y_{\text{CysC},ij}$ | $\log y_{\text{CysC},ij} \sim \mathcal{N}\!\big(\log C_{\text{CysC},i}(t_{ij}),\; \sigma_{\text{CysC}}^2\big)$ | $\sigma_{\text{CysC}} \approx 0.06$; adjusted for high-dose glucocorticoids |
| **Core state observation** | Timed 4–8 h urinary creatinine amount $y_{\text{UCr},ik} = U_{\text{Cr},ik} V_{u,ik}$ | $\log y_{\text{UCr},ik} \sim \mathcal{N}\!\left(\log \int_{t_{k1}}^{t_{k2}} (\text{GFR}_i + CL_{\text{sec,Cr},i}) C_{\text{Cr},i}\,dt,\; \sigma_{\text{UCr}}^2\right)$ | **Integral flux observation** (not error-free CrCl plug-in; Ullah et al. 2021); $\sigma_{\text{UCr}} \approx 0.20$ absorbs collection/bladder error |
| **PK target / calibration** | Plasma vancomycin $y_{\text{vanc},ij}$ | $y_{\text{vanc},ij} \sim \mathcal{N}\!\big(C_{\text{vanc,total},i}(t_{ij}),\; (\sigma_{\text{prop}} C)^2 + \sigma_{\text{add}}^2\big)$ | Held out in pre-TDM validation; Day 1 only in Day 3–5 drift forecasting |
| **Structural prior covariate** | Muscle-mass proxy $M_i$ (L3 CT $\rightarrow$ MUAC $\rightarrow$ dry/LBW) | Anchors baseline $G_{\text{Cr},i,0}$ prior | Avoids oedematous raw body weight |
| **Minimal boundary covariates** | Cumulative fluid balance $\text{CFB}_i(t)$, serum albumin $\text{Alb}_i(t)$, pip–tazo/OAT blocker $I_{\text{block},i}(t)$, glucocorticoid dose $D_{\text{pred},i}(t)$ | Enter $V_{\text{Cr}}(t)/V_{\text{CysC}}(t)$, $f_u(t)$, $CL_{\text{sec,Cr}}(t)$, and $G_{\text{CysC}}(t)$ directly | Prevents known ICU confounders from corrupting latent $\text{GFR}(t)$ |
| **Tier-2 auxiliary signals** | Urine output (UOP), serum urea (BUN) | **Excluded from filtration ODE mass balance.** UOP feeds $\text{CFB}(t)$ & KDIGO staging; BUN:Cr retained for optional UDE/ML residual or sensitivity model (Ullah et al. 2021) | Heavily confounded by loop diuretics, catabolism, steroids, GI bleeding |

---

## 5. Structural & Practical Identifiability Analysis

Because the calibration ICU cohort has $N \approx 35$ patients, **no patient-level state may be left unanchored**. The table below specifies which parameters are identifiable under each observation subset, directly motivating the Step 3 Value-of-Information (VoI) experiment:

| Available Data Regime | Structurally Identifiable Quantities | Unidentifiable / Confounded Quantities | Calibration Strategy for $N \approx 35$ |
| :--- | :--- | :--- | :--- |
| **1. Serial SCr only** | Composite $G_{\text{Cr}} / (\text{GFR} + CL_{\text{sec,Cr}})$ | Cannot separate $\text{GFR}(t)$, $G_{\text{Cr}}(t)$, $V_{\text{Cr}}(t)$, and $CL_{\text{sec,Cr}}(t)$ | Baseline comparator only |
| **2. Serial SCr + Muscle proxy + CFB** | $V_{\text{Cr}}(t)$ and prior-anchored $\text{GFR}(t) + CL_{\text{sec,Cr}}(t)$ | Acute sepsis drop in $G_{\text{Cr}}(t)$ and pip–tazo secretion block still confound $\text{GFR}(t)$ | Matches Ullah et al. (2021) regime without urine |
| **3. Serial SCr + CysC + Muscle proxy + CFB + Drug/Steroid flags** *(Minimal identifiable core)* | $\text{GFR}(t)$ (pinned by CysC with known $G_{\text{CysC}}, CL_{\text{nr,CysC}}$); composite $G_{\text{Cr}}(t)/(1 + f_{\text{sec}}(t))$; pip–tazo effect $\theta_{\text{block}}$ across cohort | Individual patient's baseline $f_{\text{sec},i}$ vs. individual $\eta_{G,i}$ weakly correlated without urine Cr | Fix $V_{\text{Cr}}, V_{\text{CysC}}, G_{\text{CysC,ref}}, CL_{\text{nr,CysC}}, CL_{\text{nr,vanc}}$ to literature priors; estimate tight IIV on $G_{\text{Cr},0}$ and $\text{GFR}(t)$ |
| **4. Regime 3 + Timed 4–8 h Urinary Cr excretion** *(Fully identifiable)* | **All three states separately:** CysC $\rightarrow \text{GFR}(t)$; Urine Cr $/ C_{\text{Cr}} - \text{GFR}(t) \rightarrow CL_{\text{sec,Cr}}(t)$; Cr mass balance + Urine Cr $\rightarrow G_{\text{Cr}}(t)$ | None (up to measurement noise $\sigma_{\text{UCr}}$ and steroid prior uncertainty) | Ideal prospective calibration regime; allows empirical verification of $f_{\text{sec}}$ and $\delta_{\text{sep}}$ priors |

### Degrees-of-Freedom Budget for the ~35-Patient Calibration Cohort
To avoid overfitting $N \approx 35$, parameters are split into **literature-fixed**, **strongly regularized population priors**, and **freely calibrated**:
- **Fixed from physiology/literature:** $\phi_{\text{TBW}}$, $\phi_{\text{ECW}}$, $\gamma_{\text{FB}} = 1.0$, $S_{\text{CysC}} = 1.0$, $CL_{\text{nr,Cr}} = 0.04\ \text{L/h}$, $G_{\text{CysC,ref}} = 7.44\ \text{mg/h/1.73 m}^2$, $CL_{\text{nr,CysC,ref}} = 1.34\ \text{L/h/1.73 m}^2$, $D_{\text{thr}} = 0.17\ \text{mg/kg/day}$.
- **Strongly informative hierarchical priors (updated only weakly by cohort):** $\theta_{G,\text{sex}}$, $\beta_M$, $f_{\text{sec,0}}$, $\gamma_{\text{sec}}$, $\theta_{\text{block}}$, $\theta_{\text{steroid}}$, $K_{\text{alb}}$, $CL_{\text{nr,vanc}}$.
- **Primary calibrated PK/state parameters (estimated from the ~35-patient rich PK + biomarker dataset):** $\kappa_{\text{tub}}$ (vancomycin renal clearance proportionality), typical $V_1, V_2, Q$ (with literature priors from Colin et al. 2019 / Mali et al. 2019), process volatility $(\rho_{\text{GFR}}, \omega_{\text{GFR}})$, and residual error parameters.

---

## 6. Verified Literature Priors & Reference Audit

### 6.1 Quantitative Parameter Prior Table

| Parameter | Symbol | Prior Value (Model Units) | Clinical Equivalent / Range | Verified Primary Source (PMID / DOI) |
| :--- | :--- | :--- | :--- | :--- |
| Indian healthy basal GFR | $\text{GFR}_{\text{ref}}$ | $4.80\ \text{L/h/1.73 m}^2$ | $79.4\text{–}82.4\ \text{mL/min/1.73 m}^2$ (vs. the 120–130 quoted as the Western norm by Barai 2008) | Barai et al. 2008 (`PMID 18295056`, `10.1053/j.ajkd.2007.11.008`); Kumar et al. 2018 (`PMID 29390980`); Yadav et al. 2024 (`PMID 39698357`) |
| Indian basal Cr generation (M / F) | $\theta_{G,\text{M}} / \theta_{G,\text{F}}$ | $0.613\ /\ 0.517\ \text{mg/kg/h}$ | $14.7\ (13.5\text{–}15.9)$ M / $12.4\ (11.2\text{–}13.6)$ F $\text{mg/kg/day}$ | Kumar et al. 2018 (`PMID 29390980`, `10.1186/s12882-018-0813-9`) |
| Cr distribution volume | $\phi_{\text{TBW}}$ | $0.60$ M / $0.55$ F $\text{L/kg}$ + $1.0\cdot\text{CFB}$ | Total body water + cumulative fluid balance | Macedo et al. 2010 (`PMID 20459609`, `10.1186/cc9004`); Chen 2013 (`PMID 23704286`) |
| Sepsis Cr production drop | $\delta_{\text{sep}}$ | Prior mean $0.20$ (range $0\text{–}0.40$) | Acute sepsis suppresses Cr synthesis independent of fluid/weight (shown in nephrectomised mice; the human prior of 0.20 is an assumption, not a value from the paper) | Doi et al. 2009 (`PMID 19389851`, `10.1681/ASN.2008060617`) |
| Cr tubular secretion fraction | $f_{\text{sec,0}}$, $\gamma_{\text{sec}}$ | $f_{\text{sec,0}} \approx 0.18$ (cap $0.65$), $\gamma_{\text{sec}} \approx 0.4$ | Fractional creatinine clearance averaged $1.64$ across 171 patients with glomerulopathy and varied inversely with GFR (Shemesh 1985); the normal-GFR value of $1.15\text{–}1.20$ is a standard physiological figure not taken from that abstract | Shemesh et al. 1985 (`PMID 2418254`, `10.1038/ki.1985.205`) |
| Pip–tazo secretion inhibition | $\theta_{\text{block}}$ | Prior mean $0.50$ (SD $0.15$) | Reproduces $+8.0\%$ Day-2 SCr rise with null CysC change | Miano et al. 2022 (`PMID 35833959`, `10.1007/s00134-022-06811-0`); Alosaimy et al. 2024 (`PMID 37883984`) |
| CysC production rate ($S=1$) | $G_{\text{CysC,ref}}$ | $7.44 \pm 1.38\ \text{mg/h/1.73 m}^2$ | $0.124 \pm 0.023\ \text{mg/min/1.73 m}^2$ (for $S=0.94$: $0.117$) | Sjöström et al. 2005 (`PMID 16025834`, `10.1080/00365510510013523`); Tenstad et al. 1996 (`PMID 8869663`) |
| CysC non-renal clearance | $CL_{\text{nr,CysC,ref}}$ | $1.34 \pm 0.40\ \text{L/h/1.73 m}^2$ | $22.3\ \text{mL/min/1.73 m}^2$ (HD verified: $22.7 \pm 6.6$) | Sjöström et al. 2005 (`PMID 16025834`) |
| CysC distribution volume | $\phi_{\text{ECW}}$ | $0.22\ \text{L/kg}$ + $0.8\cdot\text{CFB}$ | Extracellular fluid (~13–15 L for 60–65 kg adult); standard physiological value. Tenstad 1996 is a rat tracer study supporting extracellular distribution and <0.5% urinary excretion, not this number | Tenstad et al. 1996 (`PMID 8869663`, `10.3109/00365519609088795`) |
| Steroid effect on CysC production | $\theta_{\text{steroid}}$, $D_{\text{thr}}$ | $+10\text{–}25\%$ on prednisolone or dexamethasone only (assumed size); $D_{\text{thr}} = 0.17\ \text{mg/kg/day}$; no effect for hydrocortisone or methylprednisolone | GR-mediated CysC upregulation without GFR change | Risch et al. 2001 (`PMID 11673383`); Pianta et al. 2017 (`PMID 28315878`); Zhu et al. 2019 (`PMID 31352865`); Tsushita et al. 2020 (`PMID 32705707`); Larsson et al. 2022 (`PMID 36359231`) |
| Vancomycin unbound fraction $f_u$ | $K_{\text{alb}}, K_{\text{other}}$ | $K_{\text{alb}} \approx 0.016\ \text{L/g}$, $K_{\text{other}} \approx 0.10$ | Adult ICU median $f_u = 61.7\%$ (range $47.0\text{–}87.6\%$), albumin & IgA driven | Oyaert et al. 2015 (`PMID 26349820`, `10.1128/AAC.01185-15`) |
| Vancomycin renal / non-renal CL | $\kappa_{\text{tub}}$, $CL_{\text{nr,vanc}}$ | $\kappa_{\text{tub}} \approx 1.15$; $CL_{\text{nr,vanc}} \approx 0.25\ \text{L/h}$ | $CL_{\text{vanc}} = 3.66 + 0.689\,CL_{\text{Cr}}\ \text{mL/min}$; anuric $0.086\ \text{mL/min/kg}$ | Moellering et al. 1981 (`PMID 6101256`); Matzke et al. 1984 (`PMID 6732213`, `10.1128/AAC.25.4.433`); Emoto et al. 2018 (`PMID 29446256`) |
| Vancomycin 2-comp backbone | $V_1, V_2, Q$ | $V_1 \approx 0.41\text{–}0.61\ \text{L/kg}$, $V_2 \approx 0.60\text{–}1.32\ \text{L/kg}$, $Q \approx 3.2\ \text{L/h/70 kg}$ | Typical 70 kg adult: $V_1=42.9\ \text{L}, V_2=41.7\ \text{L}, Q=3.22\ \text{L/h}$; Indian ICU $V_d \approx 52\text{–}56\ \text{L}$ | Colin et al. 2019 (`PMID 30656565`, `10.1007/s40262-018-0727-5`); Llopis-Salvia et al. 2006 (`PMID 16958822`); Thomson et al. 2009 (`PMID 19299472`); Mali et al. 2019 (`PMID 31911742`)* |

*\*Unit-audit note on Mali et al. (2019, `PMID 31911742`, Indian medical ICU, $n=15$): the abstract reports $V_d = 52.0\ \text{L}$, $t_{1/2} = 3.98\ \text{h}$ on Day 1 and $V_d = 56.4\ \text{L}$, $t_{1/2} = 6.27\ \text{h}$ on Day 3 (71.1% troughs subtherapeutic; mean Day-3 $\text{AUC}_{0-24} = 295.9\ \text{mg}\cdot\text{h/L}$). The abstract prints CL as `8.90 mL/min` and `6.98 mL/min`, which is dimensionally inconsistent with $V_d \cdot \ln 2 / t_{1/2} \approx 9.05\ \text{L/h}$ and $6.23\ \text{L/h}$—almost certainly an $\text{L/h}$ vs. $\text{mL/min}$ typographical unit swap in the published abstract; verify full text before citing CL values.*

### 6.1a Corrections after reading the sources again (14 December 2026)
Twenty cited claims were checked against the full text or abstract of each paper. Four attributions in this document were too strong:
- **Kumar 2018.** The creatinine excretion figures (14.7 and 12.4 mg/kg/day) are from kidney donors and patients with CKD together, not healthy adults, and the paper compares them only with Japanese adults (20.2 and 16.7 mg/kg/day), not with the populations in which the eGFR equations were developed.
- **Miano 2022.** The 8.04% is the day-2 difference in creatinine between vancomycin plus piperacillin-tazobactam and vancomycin plus cefepime (all 739 patients), not a rise from baseline; the cystatin C difference (−5.63%) is from the 192-patient sub-cohort.
- **Tsushita 2020.** The paper reports the eGFRcys/eGFRcreat ratio falling with prednisolone dose (cut-off 0.170 mg/kg/day), with no relation for hydrocortisone or methylprednisolone. The model used to apply the effect to the prednisolone-equivalent dose of any corticosteroid. **Changed the same day at the investigator's instruction:** the term now applies to prednisolone and dexamethasone only (section 3.4).
- **Doi 2009.** The fall in creatinine production was an estimated 29.7% in nephrectomised mice with hypodynamic septic shock; the authors caution that it may not carry over to hyperdynamic shock.
Also: Mali 2019 measured day-3 kinetics in 12 of its 15 patients; Matzke 1984 supports the proportionality of vancomycin clearance to creatinine clearance, and its abstract does not state the renal fraction.

### 6.2 Dimensional & Physiological Sanity Check (Reference 60 kg Indian Male, BSA $1.65\ \text{m}^2$)
Evaluating the ODE system at steady state with the literature priors above (zero ad-hoc tuning) reproduces key clinical phenomena quantitatively:
- **Baseline Indian norm ($\text{GFR} = 80\ \text{mL/min} = 4.80\ \text{L/h}$, $\text{Alb} = 30\ \text{g/L}$):**  
  - $\text{SCr}_{\text{ss}} = 0.64\ \text{mg/dL}$ ($t_{1/2,\text{Cr}} = 4.4\ \text{h}$); plugging $0.64\ \text{mg/dL}$ into CKD-EPI Cr (2021) yields eGFR $\approx 116\ \text{mL/min/1.73 m}^2$ (reproducing the Indian overestimation bias reported by Kumar et al. 2018 & Yadav et al. 2024).
  - $C_{\text{CysC,ss}} = 1.17\ \text{mg/L}$ ($t_{1/2,\text{CysC}} = 1.5\ \text{h}$, ~2.9× faster than SCr); anuric ceiling $C_{\text{CysC}} = 5.56\ \text{mg/L}$ (matching Sjöström et al. 2005 observed $5.74 \pm 1.15\ \text{mg/L}$).
  - $CL_{\text{vanc}} = 3.74\ \text{L/h}$ $\implies$ 1 g q12h gives $\text{AUC}_{24} = 534\ \text{mg}\cdot\text{h/L}$ (in target 400–600).
- **Piperacillin–tazobactam pseudotoxicity ($\theta_{\text{block}} = 0.50$ at constant GFR 80):**  
  - $\text{SCr}$ rises $+8.2\%$ ($0.64 \rightarrow 0.70\ \text{mg/dL}$) with $0\%$ change in CysC (matching Miano et al. 2022: $+8.04\%$ Day-2 SCr, null CysC).
- **Early ARC ($\text{GFR} = 140\ \text{mL/min}$) vs. AKI ($\text{GFR} = 25\ \text{mL/min}$):**  
  - ARC: $CL_{\text{vanc}} = 6.36\ \text{L/h}$, 2 g/day $\text{AUC}_{24} = 314\ \text{mg}\cdot\text{h/L}$ (subtherapeutic, matching Baptista et al. 2014 & Mali et al. 2019).
  - AKI: $CL_{\text{vanc}} = 1.34\ \text{L/h}$, 2 g/day $\text{AUC}_{24} = 1491\ \text{mg}\cdot\text{h/L}$ (toxic).
- **Hypoalbuminaemia ($\text{Alb}: 30 \rightarrow 20\ \text{g/L}$ at constant GFR 80):**  
  - $f_u$ rises $0.633 \rightarrow 0.704$; total $CL_{\text{vanc}}$ rises $3.74 \rightarrow 4.14\ \text{L/h}$; total $\text{AUC}_{24}$ falls $534 \rightarrow 483\ \text{mg}\cdot\text{h/L}$ while **unbound $\text{AUC}_{24}$ remains nearly constant ($338 \rightarrow 340\ \text{mg}\cdot\text{h/L}$)**, explaining why dosing to total AUC in hypoalbuminaemia risks unbound toxicity.

### 6.3 Verification of the Two Recall-Cited Anchors in the Parent Document
Both references flagged for verification in Vancomycin_QSP-ML_model_hypotheses.md are **confirmed accurate**:
1. **Luque Y et al. (2017)**, *Vancomycin-Associated Cast Nephropathy*, **J Am Soc Nephrol** 2017 Jun; DOI: `10.1681/ASN.2016080867` (`PMID 28082518`) — biopsy-confirmed nanospheric vancomycin–uromodulin obstructive casts in 9 patients and reproduced in mice.
2. **Miano TA et al. (2022)**, *Association of vancomycin plus piperacillin-tazobactam with early changes in creatinine versus cystatin C in critically ill adults: a prospective cohort study*, **Intensive Care Med** 2022 Sep; DOI: `10.1007/s00134-022-06811-0` (`PMID 35833959`) — MESSI ICU cohort ($n=739$; $n=192$ with CysC): Day-2 SCr $+8.04\%$ (95% CI $1.21\text{–}15.34\%$), Cr-AKI RR $1.34$ ($1.01\text{–}1.78$), but CysC $-5.63\%$ ($-18.19\text{ to }+8.86\%$) and no excess dialysis or mortality.

---

## 7. Tiered Benchmark Ladder & Falsification Criteria

To ensure Module 1 is tested against credible clinical and pharmacometric competitors rather than weak straw-men, evaluation uses a **four-tier comparator ladder** under patient-level cross-validation (leave-one-patient-out / 5-fold patient-grouped CV on the ~35-patient ICU cohort, plus temporal holdout on retrospective TDM):

| Tier | Comparator | What Beating This Tier Proves |
| :--- | :--- | :--- |
| **Tier 1 (Routine clinical)** | Cockcroft–Gault & CKD-EPI Cr (2021) + PopPK (Colin 2019 / Goti 2018) | Baseline necessity check (expected to be beaten substantially in Indian sarcopenic/septic ICU) |
| **Tier 2 (Best static & Indian-calibrated)** | CKD-EPI Cr–CysC (2021; Inker 2021) & Indian-recalibrated EKFC (Yadav 2026) | Value of **dynamic kinetics + fluid/secretion/steroid deconvolution** beyond static multi-marker or ethnicity-recalibrated eGFR |
| **Tier 3 (Best single-axis dynamic)** | Kinetic eGFR (Chen 2013), raw timed 4–8 h urinary CrCl (Baptista 2014), & creatinine-only dynamic state model (Ullah 2021) | Value of **joint Cr–CysC–urine mass-balance coupling** (and robustness to urine noise/missingness & pip–tazo pseudotoxicity) |
| **Tier 4 (Clinical TDM standard)** | Standard MAP-Bayesian 2-compartment PopPK updated with Day 1 vancomycin TDM (time-invariant CL, or static SCr covariate) | Incremental value of **biomarker-driven time-varying $CL(t)$** for tracking Day 3–5 drift between TDM draws |

### Primary Quantitative Endpoints & Pre-Specified Falsification Rules
Evaluated separately for **(A) Pre-TDM / *a priori* prediction (Days 1–5 from renal biomarkers only)** and **(B) Post-Day-1-TDM forecasting (Days 3–5 from Day 1 PK + Day 1–3 biomarkers)**:
1. **Concentration & $\text{AUC}_{24}$ accuracy:**
   - Relative bias: Median Prediction Error ($\text{MdPE}$, %)
   - Precision: Median Absolute Prediction Error ($\text{MdAPE}$, %) and RMSE ($\text{mg/L}$ or $\text{mg}\cdot\text{h/L}$)
   - Clinical target utility: Proportion of predicted concentrations / $\text{AUC}_{24}$ within **$\pm 20\%$** of observed ($P_{20}$) and proportion of patients achieving target $\text{AUC}_{24} \in [400, 600]\ \text{mg}\cdot\text{h/L}$ (Rybak et al. 2020) in *in-silico* dosing replay.
2. **Drift-tracking endpoint (Hypothesis 1b):** Correlation and RMSE of predicted vs. observed within-patient clearance shift $\Delta CL_{\text{vanc}} = CL_{\text{Day 3–5}} - CL_{\text{Day 1}}$ across patients experiencing $\ge 25\%$ true clearance change (ARC resolution or AKI onset).
3. **Subgroup stress tests:** Stratified performance in **(i)** low-muscle-mass / Cr–CysC discordant patients ($\text{eGFR}_{\text{Cr}} / \text{eGFR}_{\text{CysC}} \ge 1.3$; Ibe et al. 2025; $\text{eGFR}_{\text{CysC}}$ from the CKD-EPI 2012 cystatin C equation, Inker et al. 2012), **(ii)** ARC ($\text{CrCl} > 130\ \text{mL/min}$), **(iii)** piperacillin–tazobactam co-therapy, **(iv)** high-dose corticosteroid therapy, and **(v)** severe hypoalbuminaemia ($\text{Alb} < 25\ \text{g/L}$).
4. **Explicit falsification criteria:**
   - **Hypothesis 1a is falsified** if Module 1 fails to reduce *a priori* $\text{MdAPE}$ by at least **$\ge 3$ percentage points** (or improve $P_{20}$ by $\ge 5$ percentage points) relative to **Tier 2 (CKD-EPI Cr–CysC)** and **Tier 3 (kinetic eGFR / Ullah-style Cr-only model)** in cross-validation, *or* if its calibration fails posterior predictive checks on SCr/CysC trajectories.
   - **Hypothesis 1b is falsified** if adding sequential renal-state updates to Day-1 MAP-Bayesian TDM does not improve Day 3–5 concentration $\text{MdAPE}$ / $\Delta CL$ tracking over standard time-invariant MAP-Bayesian TDM (Tier 4) in patients with non-stationary renal function.

### How the gates are evaluated, and what a result means (added 10 December 2026)
- The Hypothesis 1a rule is applied exactly as worded above: against each of Tier 2a, Tier 3a and Tier 3c, a $\ge 3$ point MdAPE reduction **or** a $\ge 5$ point $P_{20}$ gain. Accuracy is pooled over patient-days, so uncertainty comes from a paired bootstrap that resamples patients. A gate is reported as met only if it is met in at least 95% of resamples; otherwise it is reported as met at the point estimate only, or not met (`module1/stats.py`).
- Hypothesis 1b is reported three ways: **real-time prediction** (each Day 3–5 sample predicted from Day-1 TDM plus the biomarkers and covariates recorded up to the hour it was drawn; the primary test), a **48-hour forecast** (nothing measured after 48 h; covariates carried forward; the latent GFR follows the AR(1) prior), and a **retrospective fit** (biomarkers through Day 5, including ones measured after the sample; descriptive only). The first implementation reported only the retrospective fit.
- The simulated cohort shares the estimator's equations and prior centres, so a met gate is a consistency check, not support for the clinical hypothesis. `module1/run_robustness_study.py` re-runs the ladder with the truth shifted away from the priors (creatinine generation, cystatin C non-GFR determinants, secretion law, assay noise and charted fluid balance, the GFR-to-clearance mapping, and a representative case mix).
- Current results are in `results/module1_sim/simulation_summary.md` and `robustness_summary.md`. In brief: 1b holds everywhere tested; 1a holds in the nominal cohort only for panels with a timed urine collection and is lost under a 20% creatinine-generation error or a 15% clearance-mapping error.
- The nominal cohort is a stress-test mix (median baseline SCr about 0.45 mg/dL; nearly half with ARC), not a representative ICU population.

### Two design choices tested and kept (added 10 December 2026)
- **The piperacillin–tazobactam secretion block stays fixed at 50%.** The virtual cohort already varies it between patients (0.50 ± 0.10). With the truth raised to 0.80 ± 0.15 and the estimator still assuming 0.50, latent GFR in patients on the drug moved by less than 6 percentage points on every panel (under 5 with cystatin C), pre-TDM AUC error by about 1 point, and every gate kept the verdict it has in the nominal cohort (scenario `PipTazo_block_80pct` in the robustness study). A per-patient block would add a parameter that is confounded with the secretion random effect whenever the drug starts at time zero, for no measurable gain.
- **The latent GFR process still reverts to the population reference.** The alternative, reversion to a latent level of the patient's own, was tried on the nominal cohort: the 48-hour forecast improved (concentration MdAPE 16.4% against 18.3%), real-time prediction was slightly worse (10.9% against 10.5%), pre-TDM AUC error and retrospective error were unchanged within 0.3 points. That is not enough to change the model, and the virtual truth is not an autoregressive process, so simulation cannot arbitrate. The real cohort can: compare the two priors there as a sensitivity analysis before relying on forecasts.
- **Correction (11 December 2026): what makes a stable patient appear to lose GFR.** An earlier version of this note blamed the prior's pull on the first time point. That was wrong as the main cause. In a stable patient with flat creatinine and cystatin C over three days, the model reports a 10% fall in GFR because it expects creatinine generation to fall by about 20% with sepsis ($\delta_{\text{sep}}$ prior centred on 0.20), so a creatinine that stays flat is read as filtration falling. With that expectation removed the apparent fall is 2.5%; with the GFR process reverting to the patient's own level instead of the population reference it is still 12%. The sepsis term is right for the septic patients this module was written for and wrong for anyone else, and the model is not told which patients are septic.
- **Both are now pre-specified sensitivity analyses** for the real cohort (analysis plan, section 7): the GFR process reverting to the patient's own level, and no sepsis-related fall in creatinine generation. On the simulated 35-patient cohort every gate keeps its verdict under both.

---

## 8. Immediate Next Step: Step 3 (*In-Silico* Simulation–Estimation & VoI Stress Test)

Before calibrating on patient data (or finalizing prospective sampling intervals), implement a self-contained Python simulation–estimation benchmark (`module1_sim_study.py`) with:
1. **Virtual Indian ICU cohort ($N = 150$):** Realistic joint distributions of low muscle mass / vegetarian $G_{\text{Cr}}$, baseline Indian GFR, early sepsis ARC $\rightarrow$ Day 3–5 AKI decline trajectories, positive cumulative fluid balance (+2 to +7 L), hypoalbuminaemia (18–35 g/L), piperacillin–tazobactam exposure (~40%), and dexamethasone/hydrocortisone exposure (~35%).
2. **State recovery & identifiability audit:** Verify that Bayesian / MAP state estimation recovers true $\text{GFR}(t)$, $G_{\text{Cr}}(t)$, $f_{\text{sec}}(t)$, and $CL_{\text{vanc}}(t)$ without bias under realistic measurement noise and sparse sampling.
3. **Value-of-Information (VoI) biomarker ablation matrix:** Quantify marginal $\text{AUC}_{24}$ error reduction across minimal bedside panels:
   - Panel A: Daily SCr only (+ fluid balance, albumin)
   - Panel B: Daily SCr + Day 1 CysC only
   - Panel C: Daily SCr + CysC on Days 1 & 3 (or daily CysC)
   - Panel D: Panel C + single Day-1 timed 4–8 h urinary CrCl
   - Panel E: Full panel (daily SCr, daily CysC, Days 1 & 3 timed urinary CrCl, L3/MUAC muscle proxy)
4. **Benchmark head-to-head:** Run Tiers 1–4 directly on the simulated cohort to confirm the exact regimes where Module 1 delivers clinically meaningful gains over CKD-EPI Cr–CysC, kinetic eGFR, Ullah’s Cr-only ODE, and standard MAP-Bayesian TDM.

---

## 9. Verified References (PubMed-Checked)

1. **Alosaimy S et al.** (2024). *Lancet Infect Dis*. DOI: `10.1016/S1473-3099(23)00432-2` (`PMID 37883984`).
2. **Baptista JP et al.** (2012). *Int J Antimicrob Agents*. DOI: `10.1016/j.ijantimicag.2011.12.011` (`PMID 22386742`).
3. **Baptista JP et al.** (2014). *Crit Care*. DOI: `10.1186/s13054-014-0654-2` (`PMID 25475123`).
4. **Barai S et al.** (2008). *Am J Kidney Dis*. DOI: `10.1053/j.ajkd.2007.11.008` (`PMID 18295056`).
5. **Barreto EF et al.** (2019). *Mayo Clin Proc*. DOI: `10.1016/j.mayocp.2018.08.002` (`PMID 30713050`).
6. **Chen S.** (2013). *J Am Soc Nephrol*. DOI: `10.1681/ASN.2012070653` (`PMID 23704286`).
7. **Chung JY et al.** (2013). *J Korean Med Sci*. DOI: `10.3346/jkms.2013.28.1.48` (`PMID 23341711`).
8. **Colin PJ et al.** (2019). *Clin Pharmacokinet*. DOI: `10.1007/s40262-018-0727-5` (`PMID 30656565`).
9. **Doi K et al.** (2009). *J Am Soc Nephrol*. DOI: `10.1681/ASN.2008060617` (`PMID 19389851`).
10. **Emoto C et al.** (2018). *CPT Pharmacometrics Syst Pharmacol*. DOI: `10.1002/psp4.12279` (`PMID 29446256`).
11. **Frazee EN et al.** (2014). *Crit Care*. DOI: `10.1186/cc13899` (`PMID 24887089`).
12. **Frazee EN et al.** (2017). *Am J Kidney Dis*. DOI: `10.1053/j.ajkd.2016.11.016` (`PMID 28131530`).
13. **Goti V et al.** (2018). *Ther Drug Monit*. DOI: `10.1097/FTD.0000000000000490` (`PMID 29470227`).
14. **Ibe Y et al.** (2025). *Int J Clin Pharm*. DOI: `10.1007/s11096-025-01960-w` (`PMID 40632485`).
15. **Inker LA et al.** (2021). *N Engl J Med*. DOI: `10.1056/NEJMoa2102953` (`PMID 34554658`).
16. **Jelliffe R.** (2002). *Am J Nephrol*. DOI: `10.1159/000065221` (`PMID 12169862`).
17. **Knight EL et al.** (2004). *Kidney Int*. DOI: `10.1111/j.1523-1755.2004.00517.x` (`PMID 15086483`).
18. **Kumar V et al.** (2018). *BMC Nephrol*. DOI: `10.1186/s12882-018-0813-9` (`PMID 29390980`).
19. **Larsson AO et al.** (2022). *Biomedicines*. DOI: `10.3390/biomedicines10112708` (`PMID 36359231`).
20. **Llopis-Salvia P et al.** (2006). *J Clin Pharm Ther*. DOI: `10.1111/j.1365-2710.2006.00762.x` (`PMID 16958822`).
21. **Luque Y et al.** (2017). *J Am Soc Nephrol*. DOI: `10.1681/ASN.2016080867` (`PMID 28082518`).
22. **Macedo E et al.** (2010). *Crit Care*. DOI: `10.1186/cc9004` (`PMID 20459609`).
23. **Mali NB et al.** (2019). *Indian J Crit Care Med*. DOI: `10.5005/jp-journals-10071-23289` (`PMID 31911742`).
24. **Malmgren L et al.** (2023). *J Intern Med*. DOI: `10.1111/joim.13589` (`PMID 36385445`).
25. **Matzke GR et al.** (1984). *Antimicrob Agents Chemother*. DOI: `10.1128/AAC.25.4.433` (`PMID 6732213`).
26. **Miano TA et al.** (2022). *Intensive Care Med*. DOI: `10.1007/s00134-022-06811-0` (`PMID 35833959`).
27. **Moellering RC Jr et al.** (1981). *Ann Intern Med*. DOI: `10.7326/0003-4819-94-3-343` (`PMID 6101256`).
28. **Oyaert M et al.** (2015). *Antimicrob Agents Chemother*. DOI: `10.1128/AAC.01185-15` (`PMID 26349820`).
29. **Pianta TJ et al.** (2017). *Kidney Blood Press Res*. DOI: `10.1159/000469715` (`PMID 28315878`).
30. **Risch L et al.** (2001). *Clin Chem*. (`PMID 11673383`).
31. **Rybak MJ et al.** (2020). *Am J Health Syst Pharm*. DOI: `10.1093/ajhp/zxaa036` (`PMID 32191793`).
32. **Shemesh O et al.** (1985). *Kidney Int*. DOI: `10.1038/ki.1985.205` (`PMID 2418254`).
33. **Sjöström P et al.** (2005). *Scand J Clin Lab Invest*. DOI: `10.1080/00365510510013523` (`PMID 16025834`).
34. **Tenstad O et al.** (1996). *Scand J Clin Lab Invest*. DOI: `10.3109/00365519609088795` (`PMID 8869663`).
35. **Thomson AH et al.** (2009). *J Antimicrob Chemother*. DOI: `10.1093/jac/dkp085` (`PMID 19299472`).
36. **Tsushita H et al.** (2020). *J Clin Pharm Ther*. DOI: `10.1111/jcpt.13235` (`PMID 32705707`).
37. **Udy AA et al.** (2013). *BMC Nephrol*. DOI: `10.1186/1471-2369-14-250` (`PMID 24225349`).
38. **Ullah S et al.** (2021). *Clin Pharmacol Ther*. DOI: `10.1002/cpt.2341` (`PMID 34137456`).
39. **Wansing EA et al.** (2026). *Clin Pharmacol Ther*. DOI: `10.1002/cpt.70125` (`PMID 41221701`).
40. **Yadav AK et al.** (2024). *Kidney Int Rep*. DOI: `10.1016/j.ekir.2024.09.020` (`PMID 39698357`).
41. **Yadav AK et al.** (2026). *Kidney Int Rep*. DOI: `10.1016/j.ekir.2026.106543` (`PMID 42254849`).
42. **Zhu XR et al.** (2019). *Ren Fail*. DOI: `10.1080/0886022X.2019.1638798` (`PMID 31352865`).
43. **Åkesson A et al.** (2025). *Scand J Clin Lab Invest*. DOI: `10.1080/00365513.2025.2546320` (`PMID 40888652`).
44. **Inker LA et al.** (2012). *N Engl J Med*. DOI: `10.1056/NEJMoa1114248` (`PMID 22762315`). Cystatin C-only eGFR equation, used to define the discordance subgroup (added in v0.2; out of alphabetical order).
