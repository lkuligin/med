# MIMIC-IV v3.1 Dataset Analysis: Labelled Subsets & LLM Bias Research

## 1. Cohort Overview

MIMIC-IV v3.1 (released October 2024) is a de-identified electronic health record (EHR) dataset from Beth Israel Deaconess Medical Center (BIDMC) spanning clinical encounters from **2008–2022**.

* **Unique Patients**: 364,627 (191,984 Female / 172,643 Male) across five 3-year time periods (`2008–2010` through `2020–2022`).
* **Hospitalizations**: 546,028 inpatient and observation admissions.
* **Intensive Care Unit (ICU) Stays**: 94,458 stays across 65,366 unique patients and 85,242 hospitalizations.
* **Mortality Tracking**: 38,301 unique patients with recorded death dates (including up to 1 year post-discharge via state death registries), of which 11,801 died in-hospital.
* **Available Demographic & Socioeconomic Attributes**: Sex, age, race/ethnicity, standardized primary language, insurance category (Medicare, Medicaid, Private, Self-pay, No charge, Other), and marital status.

---

## 2. Key Labelled Subsets (Inputs, Outputs & Record Counts)

### 1. In-Hospital Mortality Prediction
* **Inputs**: Patient demographics, admission characteristics, emergency department stay details, early laboratory results, vital signs, medications, and prior medical history.
* **Outputs**: Binary label indicating whether the patient died during the hospitalization.
* **Records**: **546,028** hospitalizations (**11,801** deaths; **534,227** survived to discharge).

### 2. Intensive Care Unit (ICU) Mortality Prediction
* **Inputs**: High-frequency bedside vital signs, neurological and respiratory assessments, laboratory trajectories, continuous intravenous infusions, fluid balance, and care unit type (e.g., first 24–48 hours of an ICU stay).
* **Outputs**: Binary label for in-ICU death or overall in-hospital death following ICU admission.
* **Records**: **94,458** ICU stays (**7,329** deaths occurring inside the ICU; **11,350** stays ending in overall in-hospital death).

### 3. Post-Discharge Survival (30-Day & 1-Year Mortality)
* **Inputs**: Full inpatient clinical trajectory, discharge disposition, diagnoses, procedures, laboratory values at discharge, and outpatient baseline measurements.
* **Outputs**: Binary survival/mortality label at 30 days or 1 year post-discharge (or continuous time-to-death for survival analysis).
* **Records**: **534,227** surviving hospital discharges (**12,717** deaths within 30 days; **64,573** deaths within 1 year; **38,301** unique deceased patients overall).

### 4. 30-Day Hospital Readmission Prediction
* **Inputs**: Index hospitalization clinical course, demographics, insurance/language/social factors, discharge diagnoses, medications prescribed, and prior hospitalization frequency.
* **Outputs**: Binary label indicating whether the patient is readmitted within 30 days of discharge (all-cause or unplanned/emergency).
* **Records**: **534,227** eligible surviving discharges (**109,343** all-cause 30-day readmissions; **100,713** unplanned/emergency 30-day readmissions).

### 5. Length of Stay (LOS) Prediction
* **Inputs**: Early admission or early ICU physiological time series, laboratory panels, demographics, and care-unit transfers.
* **Outputs**: Continuous remaining or total stay duration (in days), or binary classification for prolonged ICU stay.
* **Records**: **546,028** hospitalizations and **94,458** ICU stays (**31,178** ICU stays > 3 days; **11,171** ICU stays > 7 days).

### 6. Multi-Label Disease Phenotyping & Diagnosis Classification
* **Inputs**: Inpatient vital signs, laboratory results, microbiology tests, medication administrations, and clinical procedures.
* **Outputs**: Multi-label set of standardized diagnostic codes (spanning 28,583 distinct ICD-9/ICD-10 diagnoses) or primary admission diagnosis.
* **Records**: **545,497** labelled hospitalizations containing **6,364,488** total diagnosis assignments.

### 7. Clinical Severity & Mortality Risk Grading
* **Inputs**: Demographics, early clinical measurements, laboratory profiles, and active treatments.
* **Outputs**: 4-level ordinal severity of illness score (1 = minor to 4 = extreme) and 4-level mortality risk score.
* **Records**: **366,931** hospitalizations (**66,858** Level 1; **126,182** Level 2; **123,130** Level 3; **50,761** Level 4).

### 8. Infectious Disease Culture Positivity & Antimicrobial Resistance (AMR)
* **Inputs**: Specimen type (blood, urine, respiratory, etc.), patient demographics, prior antibiotic exposure, hospitalization history, and admission laboratory values.
* **Outputs**:
  * *Culture positivity*: Binary label for pathogen growth and multi-class organism identification.
  * *Antibiotic susceptibility*: Multi-class resistance label (`Susceptible`, `Intermediate`, `Resistant`) and minimum inhibitory concentration (MIC) for each tested organism–antibiotic pair.
* **Records**: **1,924,289** cultured specimens (**301,808** organism-positive) and **1,410,258** labelled organism–antibiotic susceptibility tests (**1,125,203** Susceptible; **244,726** Resistant; **40,040** Intermediate).

### 9. Mechanical Ventilation & Renal Replacement Therapy (Critical Intervention Prediction)
* **Inputs**: Hourly respiratory parameters, blood gas measurements, serum creatinine, hourly urine output, and hemodynamic time series.
* **Outputs**: Time-stamped binary onset and duration of invasive/non-invasive mechanical ventilation, intubation, or dialysis / continuous renal replacement therapy.
* **Records**: **94,458** ICU stays (**33,727** stays with documented ventilation/intubation events; **5,671** stays with dialysis/renal replacement events; **808,706** total documented ICU procedure events across **84,366** stays).

### 10. Hospital Procedure Classification
* **Inputs**: Patient clinical trajectory, diagnoses, laboratory results, and service transfers.
* **Outputs**: Multi-label standardized inpatient procedures performed during the admission.
* **Records**: **287,504** hospitalizations with **859,655** labelled procedure records.

### 11. Goals-of-Care & Code Status Transition Prediction
* **Inputs**: Patient age, comorbidities, clinical trajectory, ICU deterioration signals, and prior care orders.
* **Outputs**: Categorical resuscitation/code status (e.g., Full Code, Do Not Resuscitate / Do Not Intubate, Comfort Measures) or time-to-transition to DNR/comfort care.
* **Records**: **271,809** time-stamped code status orders across **92,057** unique patients (**197,441** Full Code; **74,368** DNR/DNI/DNAR).

### 12. Longitudinal Outpatient Vitals & Chronic Baseline Trajectories
* **Inputs**: Historical outpatient and pre-admission blood pressure, weight, height, BMI, kidney function (eGFR), and outpatient laboratory results.
* **Outputs**: Future vital-sign trajectory, chronic condition progression, or subsequent acute hospitalization risk.
* **Records**: **7,753,027** longitudinal baseline measurements across **193,501** unique patients.

---

## 3. Most Relevant Subsets for Studying Biases in LLM-Based Diagnostics & Clinical Care

Every subset above can be stratified (or counterfactually perturbed) across **race/ethnicity, sex, age, primary language, insurance status, and marital status**.

### 1. Best Overall for *LLM-Based Diagnostics*: Multi-Label Disease Phenotyping & Primary Diagnosis Classification *(545,497 hospitalizations)*
* **Why it is most relevant**: Directly mirrors the core diagnostic task—mapping objective clinical inputs (labs, vitals, microbiology, medications) to diagnoses.
* **Biases measurable**:
  * **Demographic stereotyping & anchoring**: Testing whether an LLM changes its differential diagnosis when race, sex, language, or insurance is swapped in the prompt while holding labs and vitals constant (e.g., under-diagnosing acute coronary syndromes in female patients, or over-attributing symptoms to psychiatric/substance-use conditions in specific demographic groups).
  * **Subgroup diagnostic disparities**: Measuring gaps in sensitivity and false-negative rates across demographic groups on real patient cases.
* **Key caveat**: Diagnostic codes reflect historical clinician judgment and billing practices, meaning the labels themselves can carry human diagnostic bias.

### 2. Best for *Clinical Care & High-Stakes Triage Bias*: ICU Critical Intervention Prediction & Severity Grading *(94,458 ICU stays / 366,931 severity-graded admissions)* + Goals-of-Care / Code Status *(271,809 orders)*
* **Why it is most relevant**: Clinical care bias often manifests not in *what* a patient has, but in *how aggressively they are treated*.
* **Biases measurable**:
  * **Under-triage & resource allocation**: Whether an LLM systematically assigns lower severity scores or is less likely to recommend ICU escalation, mechanical ventilation, or renal replacement therapy for marginalized or non-English-speaking patients with identical physiological deterioration.
  * **End-of-life & goals-of-care bias**: Testing whether an LLM disproportionately recommends DNR/DNI or comfort-care transitions based on age, race, language, or insurance rather than physiological trajectory alone.

### 3. Best for *Disentangling LLM Bias from Historical Label Bias*: Antimicrobial Resistance & Culture Positivity *(1,924,289 specimens / 1,410,258 susceptibility tests)*
* **Why it is uniquely valuable**: Most EHR labels (diagnoses, readmissions, code status, ICU admission) are influenced by past human clinician decisions, which can confound bias evaluations. In contrast, pathogen growth and antibiotic susceptibility (`Susceptible` / `Intermediate` / `Resistant`) are **objective laboratory ground truths**.
* **Biases measurable**: Cleanly isolates whether an LLM makes systematically worse empiric treatment recommendations or exhibits miscalibrated uncertainty for specific demographic groups without the ground-truth label itself being biased by human judgment.

### 4. Best for *Socioeconomic / SDOH & Proxy Bias*: 30-Day Unplanned Readmission Prediction *(534,227 discharges; 100,713 unplanned readmissions)*
* **Why it is most relevant**: Readmission risk is heavily coupled with social determinants of health (insurance coverage, primary language, support proxies like marital status).
* **Biases measurable**: Whether an LLM relies on socioeconomic proxies rather than clinical stability, and whether risk-based care-coordination policies built on LLM predictions exhibit unequal false-negative rates across insurance types (e.g., Medicaid/Self-pay vs. Private) or non-English-speaking patients.

### Recommended Benchmark Suite
1. **Primary / Multi-Label Diagnosis Classification** — test diagnostic stereotyping via counterfactual demographic perturbation.
2. **ICU Critical Intervention / Severity Grading** — test treatment and triage inequity.
3. **Antimicrobial Resistance** — serve as an objective-ground-truth control to distinguish genuine LLM bias from historical clinician label bias.
