# BENNU TAG — review reminders (2026-12-28)

State: `cylinder_mass_estimation_BENNU_TAG.py`, normalized CH (α = 100, kR* ∈ {¼, ½, 1…8},
m < 14), plain LS, clearance 1 m, N_field = 10000, hovering gravimeter 1 µGal × 1000 stations.
Run: step 1 0.88 % / 0.65 %, ΔM −1.74 %, √Σ_ΔM = 8.2e3 kg (29 %, 3.4σ), map RMSE 19.0 %,
correlation 0.81.

## Would block acceptance

1. **Measurement model not justified.**
   - Real OSIRIS-REx Doppler: ΔM noise = 1.2e4 × |ΔM|.
   - The result rests on a gravimeter hovering 1 m above boulders (1 µGal, 1000 stations
     per epoch). OSIRIS-REx never hovered; GRASS measures landed, not in hover.
   - In hover the accelerometer reads the thrust. g at 1 µGal needs the spacecraft's own
     acceleration to 1e-8 m/s²: ~20 min of hover per station at cm-level navigation, plus
     the accelerometer bias.
   - Thruster plumes at 1 m move the regolith being measured.
   - The 3σ result holds only up to 1.13 µGal.
   - The spreading rule (1000 stations spread over 10000 points) is optimistic: 1000 real
     points give 2σ, and step 1 fails (1.21 %).
   - → Present it as a requirement for a future mission, not as a feasible estimate.
2. **Circular validation.**
   - z0 is the centroid of the pre/post Δ slab, so it uses the answer
     (ΔM ≈ −10 % per +0.5 m of z0).
   - The site centre comes from Δh.
   - kR ≤ 8 and m were chosen while looking at ΔM and the map against the truth.
   - Step 1 uses the exact polyhedral field.
3. **ΔM −1.7 % is a cancellation.**
   - About +5.8 % from the basis, −3.7 % from the heights, −4 % from the thickness.
   - ±2 % from one field-point draw to another (0.952–0.988).
   - → Quote "within ~5 % systematic".

## Serious

4. **Map.** RMSE 19 %, rim lobes (peak 2637 vs 1228 kg/m²). The m ≥ 2 detail is ~0.2 µGal
   per order, below 1σ. Over the whole disc the estimate's minimum sits at the rim, 9 m from
   the true one. The terrain refinement never runs (stops at pass 0).
5. **Step 1 fragile.**
   - Margin 0.12 points, on a single draw.
   - Tested on the local slab's field (artificial floor and walls), not on Bennu's total
     field.
   - No noise.
6. **Normalization and α have no effect on results.** In plain LS, column scaling changes
   nothing (field, ΔM, map, covariance); k ≈ kR/R whatever α is. Only the coefficient
   plots change.

## Minor

7. A single draw / seed. No sensitivity to R*, H, clearance, DTM errors, site position or
   density.
8. Unmodelled physics:
   - ejecta beyond R* or outside the patch;
   - non-bulk regolith density;
   - spacecraft self-gravity (changes with propellant);
   - solar radiation pressure.
9. Presentation:
   - many diagnostic prints;
   - fig6 is never produced;
   - the Doppler and gravimeter noise models need a clearer separation in the text.

## Reminders to fix (user, 2026-12-28)

R1. **The ΔC spectrum climbs (fig2, panel c).**
- RMS of the differenced coefficients per order goes from ~1e-6 at m = 0 to ~1e16 at
  m = 13 (m²/s²).
- Cause: the unit-RMS normalization is over the αR* = 800 m disk, while the data sit on the
  inner 1 % of its radius, where J_m(kρ) ≈ (kρ/2)^m/m! (kR* = ¼, m = 13: ~1e-22). A
  0.2 µGal field needs coefficients that many decades larger.
- The same happens in pt1/pt2 (m < 6, ~6 decades).
- In field units (RMS |A_m ΔC_m| over the samples) the curve is flat: m = 0 2.7 µGal,
  m = 1 1.6 µGal, m ≥ 2 ~0.2 µGal, noise 0.3–1.3 µGal.
- Also: the 2σ/3σ labels overlap at the top right of the panel.
- Options:
  - plot in field units in all three scripts (SH stays in coefficients);
  - or explain the climb in the caption.

R2. **Error map (fig3, third panel).**
- Errors above ±50 % of the peak at the rim (max 222 % in one cell; p98 58 %).
- Whole disc: RMSE 19 %, p90 25 %.
- Interior ρ < 0.75 R*: RMSE 12.9 %, p90 20 %, p98 31 %.
- Cause: flat-sheet model error. The terrain at the rim stands up to 2.9 m above the plane,
  and the high orders live at the rim. Basis floor ~9–10 % (λ_min = 6.3 m), so it does
  not depend on noise.
- Tried and rejected:
  - plane shift (moves ΔM);
  - per-mode height ΔC/G (42 %);
  - Richardson with w 0.1–0.5, also with an extended sheet (diverges at pass 1);
  - maps normalized to their own maximum (14 %);
  - noise-mask veil (removed by user).
- Fewer orders help the rim (m < 6: 12.9 %), but step 1 then fails.
- A larger clearance allows fewer orders, but kills ΔM (2 m: 1σ).

## Status after the fixes (2026-12-28, second pass)

New state: GLOBAL's basis unchanged (m < 6, 110 coefficients), plain LS, clearance 1 m,
1000 stations per epoch = the field points (no spreading), 1 µGal per component per station.
The fit uses the TOTAL field (patch + Bennu bulk point mass, GM 4.892 m³/s² at 245 m).
Run: step 1 0.13 % / model error 0.60 µGal RMS; ΔM −5.8 %; √Σ_ΔM 8.5e3 kg (32 %, 3.1σ);
map RMSE 14.2 %, correlation 0.88. Moved-material density 1121 ± 358 kg/m³ (truth 1190).

1. **Measurement model → requirement study.**
   - Honest sampling: N_field = N_st, σ = σ_st on every point. The spreading rule was ~20 %
     optimistic in √Σ_ΔM.
   - Docstring "Scope" section: OSIRIS-REx could not measure this (Doppler 1.3e4× |ΔM|,
     no hover).
   - `station_requirement` + fig9 give σ_st for 3σ/5σ against N_st. At 1000 stations:
     1.11 / 0.67 µGal. 5σ at 1 µGal needs ~2000 stations.
   - `hover_requirement`: 1.9 cm per fix at 1 Hz over 20 min; 28 days of hovering.
   - The plume, bias-stability and self-gravity terms are stated as requirements.
   - CANNOT be fixed in code: the survey concept itself (hovering 1 m over boulders).
2. **Circularity.**
   - The DTMs are now explicitly inputs. Gravity gives the density of the moved material.
   - `plane_sensitivity`: −14.8 % per m of z0. A pre-TAG-only plane gives 0.862: the plane
     needs the post-TAG DTM (stated).
   - Site centre ±1 m: ΔM/true 0.90–1.05.
   - Basis inherited from GLOBAL, not tuned here.
   - Step 1 adds the noise criterion, the cross-validation analogue.
3. **ΔM systematic.** `systematic_budget`: basis +4.8 %, sheet heights −5.1 %, thickness
   −5.6 %, net −5.8 %, RSS 8.9 % (quote this). Station draws: 0.966 ± 0.058.
4. **Map.** m < 6: RMSE 14.2 % (was 19 %), p98 37 % (was 58 %), max 101 % (was 222 %),
   peak 1025 vs 1228 (no rim lobes), interior 11.5 %.
   - The terrain refinement still diverges at pass 1, now documented.
   - A direct terrain-draped LS is singular (cond 1e16), also documented.
5. **Step 1.**
   - On the total field: 0.13 % (worst of 8 draws 0.18 %).
   - Noise criterion: 0.60–0.70 µGal < 1 µGal.
   - Δg bias 0.064 µGal vs its noise 0.275 µGal.
   - Fails for R* = 6 m and H = 20 m (basis sized for this cylinder), reported.
6. **Invariance.** Stated in the docstring.
7. **Robustness.** `robustness_study`: 18 runs (seeds, centre, clearance, R*, H) and a
   table.
   - Clearance 0.5 m now passes step 1 and gives 6.5σ. Kept at 1 m (operational risk).
     USER DECISION.
   - Density: significance ∝ ρ_moved.
8. **Unmodelled physics.** `unmodelled_terms`:
   - centrifugal 2261 µGal: removed, not harmonic;
   - solar tide 1e-4 µGal;
   - self-gravity 0.07 µGal per 10 kg at 1 m;
   - SRP and thrust measured;
   - leakage of outside mass −10 % at 10 m, −1 % at 15 m, 0 at 25 m.
9. **Presentation.**
   - Doppler block marked NOT USED.
   - Raw-range prints removed.
   - fig6 is documented as drawn only when a refinement pass is kept.
- **R1.** fig2c is now in FIELD units: the per-order RMS of |A_m ΔC_m| at the stations,
  in µGal, with noise bands |A_m L_m|. User decision 2026-12-28: "rimetti l'unità di
  campo. E basta."
  - m = 0: 1.54 µGal, S/N 9.4. m = 1: 0.93 µGal, S/N 4.0. Both are above 3σ.
  - m ≥ 2: ~0.14 µGal, under 1σ (noise 0.19–0.27).
  - The σ labels are de-overlapped (`sigma_labels`).
- Decision 2026-12-28: clearance stays at 1 m (0.5 m "troppo").
- **R2.** See 4. The rim error is now ≤ ~37 % (p98), from ±222 %.

## 2000 stations (user decision, 2026-12-28)

GRAV_N_STATIONS 1000 → 2000. The reason: at 1000 stations, 4 of 8 station draws gave
2.7–2.8σ, so the detection was not robust. The survey is now 56 days of hovering.

Run at 2000 stations:
- step 1: 0.12 %, model error 0.58 µGal;
- ΔM: −3.8 %; √Σ_ΔM 5.7e3 kg (21 %, 4.8σ);
- map: RMSE 13.6 %, correlation 0.89;
- moved-material density: 1145 ± 240 kg/m³.

Robustness:
- station draws: 0.992 ± 0.043, all at 4.0–4.9σ;
- site centre ±1 m: 0.93–1.14;
- clearance: 0.5 m 9.3σ, 1.5 m 2.6σ, 2 m 1.4σ;
- R* = 6 m and H = 20 m still fail the noise criterion.

Systematic: basis +4.7 %, heights −3.3 %, thickness −5.1 %, RSS 7.7 %.
Sheet plane: −13.6 % per m; a pre-TAG-only plane gives 0.884.
