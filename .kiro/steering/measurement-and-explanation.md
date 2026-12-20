---
inclusion: always
description: Guardrails for measurement feasibility, error budgets, and explaining results.
---

# Measurement Error & Explanations

Apply these guardrails whenever designing a measurement, tuning a detector or model, or interpreting results.

## Before building or tuning

1. **Translate the target effect into sensor units first.** Before writing or refining code, do a back-of-the-envelope conversion of the smallest real-world change you care about into what the sensor actually captures (pixels, degrees, timestamps). If the signal is near or below one resolution quantum or known physical jitter, say so up front—better software cannot recover information the capture setup did not record.
2. **Budget the whole error chain before optimizing one link.** Account for sensor resolution, model/landmark error, uncontrolled capture variables (pose, distance, lighting, fatigue), and downstream math (differences and ratios can amplify opposite-sign errors). Independent errors combine in quadrature (`sqrt(sum(sigma_i^2))`), so shrinking a small term barely moves total error while a larger term dominates. Attack the biggest term first.
3. **Know the minimum detectable change, not just point estimates.** Measure repeat scatter on unchanged inputs under realistic conditions (e.g., repeatability coefficient `2.77 * SD` for two readings) and treat smaller changes as indistinguishable from noise. Track shared or systematic errors that repeat scatter hides (baseline bias, correlated repeats taken seconds apart, consistent pose drift).
4. **Respect the information ceiling.** Smoothing, curve fitting, and sub-pixel interpolation can reduce presentation noise, never create information absent from the raw data. Do not confuse a smoother curve or extra decimal places with higher precision; report uncertainty alongside estimates and match displayed precision to the error bar.
5. **Check validity in the regime that matters.** High correlation across a wide range (severe vs. normal) hides poor resolution across the narrow differences you actually want to track. Inspect residuals and failure cases visually and numerically in the operating range, not just aggregate metrics.

## Explaining results

1. **Separate measurement, observation, and interpretation.** Keep what the instrument recorded (with its error bar and blind spots) distinct from subjective experience and from inferred causes.
2. **Test mundane confounders before telling a causal story.** Before attributing a shift or trend to a real underlying change, check whether measurement noise, an outlier, a baseline shift, or changed capture conditions (device, distance, angle, sample count, fatigue) explains it just as well.
3. **When perception and measurement disagree, check the detection limit first.** Do not force them to agree or dismiss either one. Ask whether the perceived change sits below the instrument's resolution or outside what it measures, or whether a confounder biased the reading.
4. **Prefer "indistinguishable from noise" over speculation.** Match confidence to the error bar. Saying "too small for this setup to resolve" is a complete, useful answer.
5. **Label assumptions and trace sources.** Distinguish calculated model estimates from measurements, and state whether cited figures come from full text, an abstract, or a secondary summary.

## Where these come from

- **[JCGM 100:2008 (GUM)](https://doi.org/10.59161/JCGM100-2008E)** (*Evaluation of measurement data — Guide to the expression of uncertainty in measurement*, BIPM) and **[NIST Technical Note 1297](https://www.nist.gov/pml/nist-technical-note-1297)**: error budgets, Type A (repeatability) vs. Type B (systematic/physical) uncertainty, and quadrature combination.
- **[Bland & Altman (1996), "Measurement error"](https://pmc.ncbi.nlm.nih.gov/articles/PMC2351401/)** (*BMJ* 312:1654, PMC2351401): within-subject standard deviation, the repeatability coefficient (`2.77 * SD`), and judging detectable change rather than wide-range correlation.
- **[Data Processing Inequality](https://en.wikipedia.org/wiki/Data_processing_inequality)** (Cover & Thomas, *Elements of Information Theory*, Section 2.8, [Internet Archive](https://archive.org/details/elementsofinform0000cove)): post-processing cannot increase information beyond what the sensor captured.
- **Sanjoy Mahajan, [*Street-Fighting Mathematics*](https://direct.mit.edu/books/book/4482/Street-Fighting-MathematicsThe-Art-Of-Educated)** (MIT Press, open access): dimensional analysis, lumping, and order-of-magnitude feasibility checks before engineering.
