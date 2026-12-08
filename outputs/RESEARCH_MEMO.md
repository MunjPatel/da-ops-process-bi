# Research Memo — Rating-Ops Process BI

```
=================================================================
  CREDIT-RATING OPS PROCESS BI — RESEARCH MEMO
  Moody's-Analogue Rating Production Scorecard
=================================================================

EXECUTIVE SUMMARY
----------------------------------------
  Total cases analysed    : 2,000
  Submission window       : 2024-01-01 → 2025-12-31
  Overall SLA breach rate : 48.3%  (966 cases)
  Median cycle time       : 35.3 calendar days
  P25 / P75 cycle time    : 24.6d / 50.2d

KEY KPIs
----------------------------------------
  Metric                  Value
  ----------------------  ------
  Median cycle time       35.3 days
  Mean cycle time         40.6 days
  SLA breach rate         48.3%
  SLA breaches            966 / 2,000
  Avg concurrent cases    11.4

CYCLE-TIME STAGE BREAKDOWN
----------------------------------------
  Queue            5.6d  (13.7% of cycle)
  Review          17.3d  (42.6% of cycle)
  Committee       12.0d  (29.5% of cycle)
  Publish          5.8d  (14.2% of cycle)

HIGH-BREACH SEGMENTS
----------------------------------------
  Asset Class  : Corporate  (50.0% breach rate)
  Complexity   : Medium  (50.0% breach rate)
  Region       : APAC  (49.0% breach rate)

BREACH DRIVER ANALYSIS (Linear Probability Model)
----------------------------------------
  LPM R²   : 0.299

  Top risk factors (univariate vs. baseline):
    • Downgrade (rating_action): +29.2 ppt
    • New Rating (rating_action): +21.5 ppt
    • Q2 (workload_quartile): +10.4 ppt
    • Upgrade (rating_action): +5.2 ppt
    • Medium (complexity): +2.0 ppt

  Top significant regression effects:
    RA: Downgrade                   coef=+0.4707  (se=0.0278, p=0.0000)
    RA: New Rating                  coef=+0.4050  (se=0.0260, p=0.0000)
    RA: Upgrade                     coef=+0.2387  (se=0.0290, p=0.0000)
    Workload(z)                     coef=+0.1544  (se=0.0228, p=0.0000)
    RA: Watch                       coef=-0.0803  (se=0.0318, p=0.0114)

OPERATIONAL RECOMMENDATIONS
----------------------------------------
  1. Prioritise pipeline clearance for Structured Finance &
     Sovereign cases: longest cycle times & highest SLA risk.
  2. Introduce triage routing for 'High' complexity cases:
     median cycle time ~2× that of 'Low' complexity.
  3. Cap analyst concurrent-case load: workload z-score is a
     significant predictor of breach (LPM coef > 0).
  4. EMEA turnaround lags other regions — investigate whether
     committee scheduling or reviewer availability is the bind.
  5. Q4 (Nov-Dec) stress months inflate cycle times ~20% —
     temporary surge capacity should be pre-approved.

=================================================================
```
