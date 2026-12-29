# Thesis Notes: Findings, Reasons and Talking Points

Running log for the pre-defense slides and the report. Each entry says **what** we found,
**why** it happens and **where** it goes (slide / report section).
Status tags: ✅ verified from our data · 🔶 expected, not yet confirmed · ❓ open question.

_Last updated: 2026-12-24_

---

## 1. Dataset

### 1.1 Only 23% of Fitzpatrick17k could be downloaded ✅
- CSV has 16,577 images; 16,012 have a known skin type (565 are coded `-1` and dropped).
- Images come from two sites: **Atlas Dermatológico** (3,905 URLs) and **DermaAmin** (12,631 URLs).
- Atlas: 3,887 / 3,905 downloaded. DermaAmin: every URL tried returned **HTTP 404** (site removed the images).
- **Usable set: 3,734 images** with known skin type (after removing duplicates).
- **Why it matters:** results are on a single-source subset. Report this number honestly; it is a
  limitation, not a flaw in the method. The conformal guarantee does not depend on dataset size.
- **Where:** slide 8 (setup); report: Dataset section + Limitations.

### 1.2 The subset has relatively MORE dark skin than the full dataset ✅
| Group | Full Fitzpatrick17k (known type) | Our usable subset |
|---|---|---|
| G1 (I–II) | 48.4% | 21.9% |
| G2 (III–IV) | 38.0% | 55.7% |
| G3 (V–VI) | 13.5% | 22.4% |
- **Why:** Atlas Dermatológico is a Brazilian atlas; its patient population is darker on average.
- **Good for us:** G3 has 167 calibration images, which is enough for a stable per-group threshold
  (minimum needed at α = 0.1 is 9).
- **Where:** slide 2/8 bar chart `results/figures/dataset_fitzpatrick.png` (real data, usable now).

### 1.3 Skin group and diagnosis are confounded ✅  ← important
Label mix per group (cal + test):
| Group | non-neoplastic | benign | malignant |
|---|---|---|---|
| G1 | 62.2% | 10.1% | 27.7% |
| G2 | 71.3% | 11.7% | 17.1% |
| G3 | **83.8%** | 5.1% | 11.1% |
- Darker-skin images are mostly the easy majority class; lighter-skin images have ~2.5× more malignant cases.
- **Why it matters:** any per-group accuracy or coverage difference is partly a *label-mix* effect,
  not only a *skin-tone* effect. Must be said explicitly.
- **Where:** slide 8 + backup; report: Dataset analysis.

---

## 2. Design decisions (and why)

| Decision | Reason (say this if asked) |
|---|---|
| 3-class label (non-neoplastic / benign / malignant) | Few images per group; 9- or 114-class labels would leave empty cells in G3. Also clinically meaningful (malignant vs not). |
| Groups G1 = I–II, G2 = III–IV, G3 = V–VI | Lu et al. use all 6 types; we pool pairs (the lighter/medium/darker grouping used in the Fitzpatrick17k paper) because single types are too small here: types I and VI have only ~35–40 calibration images per split, so per-type coverage would swing ±7 points, more than the 2–4-point effects we measure. ITA also cannot tell neighbouring types apart. See Q&A §5. |
| Split 60 / 20 / 20, stratified by group × label, seed 42 | Keeps every group and class in every split. Validation (10% of train) is carved from train so cal/test never influence training. |
| Cal + test merged and re-split 20× (stratified by true group) | Conformal results vary with the split; mean ± sd over 20 splits is the standard protocol (100 planned for final defense). |
| ResNet-50, ImageNet-pretrained, 15 epochs, AdamW 1e-4, cosine, class-weighted CE | Standard strong baseline; conformal prediction does not need a perfect model, only a fixed one. |
| Light colour jitter only (no hue shift) | Heavy colour augmentation would change apparent skin tone, the very variable we study. |
| Randomized APS / RAPS, seeded per split | Randomization gives exact (not conservative) coverage; seeding makes it reproducible. Same random draws for all methods within a split, so comparisons are paired. |
| RAPS k_reg = 1, λ = 0.1 | Fixed a priori, not tuned. With k_reg = 1 the penalty is λ·max(0, rank − 1), so it hits the **2nd and 3rd** labels (λ and 2λ), not only the 3rd (corrected 2026-12-03). ❓ tune later. |
| Mondrian CP written ourselves | It is short; Lu et al. code used only to cross-check. |
| Always evaluate by TRUE group | Core of the thesis: a method calibrated on noisy groups must be judged on the groups patients really belong to. |

---

## 3. Results

### 3.1 Training ✅ (Kaggle T4, best checkpoint = epoch index 8 = the **9th** epoch, val acc 0.906)
| Split | n | Overall | G1 | G2 | G3 |
|---|---|---|---|---|---|
| cal + test | 1494 | **85.9%** | 80.2% | 86.4% | 90.4% |
| cal | 747 | 86.5% | 82.4% | 86.5% | 90.4% |
| test | 747 | 85.4% | 77.9% | 86.3% | 90.4% |

**Finding:** accuracy is *highest* on darker skin (G3) and *lowest* on lighter skin (G1),
the opposite of what most of the literature reports.

**Why (explanation for slides/report):**
- It is mainly the label mix (§1.3), not better performance on dark skin.
- Compare with a "always predict non-neoplastic" baseline, whose accuracy equals the majority share:

  | Group | Majority-class baseline | Our model | Gain over baseline |
  |---|---|---|---|
  | G1 | 62.2% | 80.2% | **+18.0** |
  | G2 | 71.3% | 86.4% | +15.1 |
  | G3 | 83.8% | 90.4% | **+6.6** |

  The model adds the *least* value on darker skin. This is the honest way to present it.
- Cal and test accuracies agree (86.5% vs 85.4%), so there is no leakage or split problem.

**Slide wording (suggested):** _"Raw accuracy looks best on darker skin, but this subset's G3 is 84%
benign-type lesions. Relative to a trivial baseline, the model helps darker skin the least."_

Per-class recall (cal + test) ✅:
| Group | non-neoplastic | benign | malignant | n (nn / b / m) |
|---|---|---|---|---|
| G1 | 85.3% | 48.5% | 80.2% | 204 / 33 / 91 |
| G2 | 91.7% | 64.9% | 78.9% | 593 / 97 / 142 |
| G3 | 94.6% | 47.1% | 78.4% | 280 / 17 / 37 |
- Malignant recall is about the same in every group (78–80%). The higher G3 accuracy comes almost
  entirely from the non-neoplastic class, which supports the label-mix explanation.
- Benign is the weakest class everywhere (small class, visually close to the others).
- The model is also slightly more confident on G3 (mean top probability 0.928 vs 0.900 on G1).

Training curve ✅ (`results/probs/history_resnet50_seed42.csv`): train accuracy reaches ~99% by
epoch 10 while validation plateaus at ~0.90 from epoch 8, i.e. the model overfits after epoch 8;
`best.pt` (epoch 8) avoids this. Validation per-group numbers (G3 ≈ 0.82) disagree with cal/test
(G3 = 0.90) because validation has only 51 G3 images, so ±1 image ≈ ±2 points. Report cal/test numbers.

### 3.2 Base paper reproduction (Marginal vs Mondrian) ✅
20 splits, α = 0.1, mean (sd). Figures: `figures/base_aps.png`, `figures/base_raps.png`;
table: `tables/base_summary.csv`.

| Method | G1 cov | G2 cov | G3 cov | G1 size | G2 size | G3 size |
|---|---|---|---|---|---|---|
| Marginal APS | **0.879** (0.020) | 0.906 | 0.919 | 1.28 | 1.25 | 1.19 |
| Mondrian APS | 0.909 (0.037) | 0.897 | 0.915 | **1.41** | 1.22 | 1.19 |
| Marginal RAPS | **0.861** (0.031) | 0.909 | 0.923 | 1.17 | 1.15 | 1.10 |
| Mondrian RAPS | 0.905 (0.043) | 0.900 | 0.908 | **1.38** | 1.13 | 1.08 |

Overall coverage is 0.902–0.904 for all four methods, so the code is correct (sanity check passed on real data).

**Findings**
1. **Marginal CP is unfair across skin groups:** it under-covers G1 (87.9% APS, 86.1% RAPS) and
   over-covers G3 (~92%). Overall coverage hides this.
2. **Mondrian CP fixes it:** every group is at ~90%.
3. **The price is larger sets for the hardest group:** G1 set size grows 1.28 → 1.41 (APS) and
   1.17 → 1.38 (RAPS). The set-size gap between groups grows from 0.09 → 0.25 (APS) and 0.07 → 0.31 (RAPS).
4. This is the **same qualitative pattern as Lu et al.**: Mondrian closes the coverage gap but widens
   the set-size gap. The difference is *which* group is hardest: G1 here, darker skin in their paper.

**Why**
- Marginal CP uses one threshold. Groups where the model is less sure (G1, more benign/malignant cases)
  need a higher threshold than average, so they fall below 90%; easy groups (G3) end up above.
- Mondrian gives G1 its own higher threshold → more labels per set → bigger sets.
- RAPS shows a bigger marginal gap than APS because its penalty makes sets smaller overall, which
  hurts the hard group most.
- Mondrian's sd is larger (0.037 vs 0.020 for G1) because each group is calibrated on fewer images
  (~164 instead of ~747). Expected; mention it.
- Mondrian G3 at 0.915 is slightly above 0.90: finite-sample conservativeness plus split noise
  (standard error over 20 splits ≈ 0.007), not a bug.

**Slide wording:** _"One threshold for everyone gives 86–88% coverage for lighter skin. Group-wise
calibration restores 90% for every group, but lighter-skin patients get ~10–20% larger prediction sets."_

### 3.3 RQ1: noise audit ✅
Mondrian CP calibrated on corrupted groups, 20 splits. Figures: `figures/noise_{asymmetric,symmetric}_{aps,raps}.png`;
table: `tables/noise_summary.csv`.

True-group coverage of **G1** (the group that loses):
| ρ | 0 | 0.1 | 0.2 | 0.3 | 0.4 | Marginal (reference) |
|---|---|---|---|---|---|---|
| Asymmetric, APS | 0.909 | 0.900 | 0.900 | 0.888 | **0.888** | 0.879 |
| Symmetric, APS | 0.909 | 0.901 | 0.895 | 0.888 | **0.884** | 0.879 |
| Asymmetric, RAPS | 0.905 | 0.896 | 0.889 | 0.877 | **0.873** | 0.861 |
| Symmetric, RAPS | 0.905 | 0.896 | 0.887 | 0.873 | **0.865** | 0.861 |

Reported coverage (by assigned group) stays between 0.90 and 0.91 for every group at every ρ.

**Findings**
1. **Noisy group labels silently break the per-group guarantee.** True G1 coverage falls from ~90.5%
   to 86.5% (RAPS, symmetric, ρ = 0.4), while the standard report still shows ≥ 90% for every group.
2. **Noise pushes Mondrian back toward Marginal.** At ρ = 0.4, G1 coverage (0.865–0.888) is almost
   back at the Marginal level (0.861–0.879). The fairness benefit of Mondrian is mostly lost.
3. **The losing group is G1 (lighter skin), not G3**, because G1 is the hardest group in this data (§3.1).
4. **G3 slightly gains** coverage (0.915 → 0.918–0.921): darker patients mislabelled as lighter get
   a looser threshold than they need.
5. The effect is **gradual and moderate**: little change below ρ = 0.1, clear from ρ = 0.2–0.3.
6. Across splits, the fraction where true G1 coverage < 85% goes from 10% (ρ = 0) to 25% (symmetric, ρ = 0.4).

**Why**
- Mondrian's guarantee holds for the groups it is calibrated on. With noise, the "G1" calibration set
  contains easier G2/G3 images, so G1's threshold drops → real G1 patients get sets that are too small.
- With enough noise every calibration group becomes a mix of all groups, so all thresholds converge to
  the marginal one → coverage converges to Marginal's coverage. **So the maximum harm is bounded by
  how unfair Marginal CP is**: here about 3–4 points, because the groups' score distributions are fairly
  similar under this model.
- The report by assigned group is guaranteed ≈ 90% by construction (that is what was calibrated),
  so a standard audit cannot detect the problem without true labels.
- Asymmetric noise only moves G2/G3 into lighter groups; G1 is never relabelled but still loses,
  because its *calibration set* is contaminated.

**Link to RQ2 (coverage bound):** the observed drop behaves like
(noise rate) × (gap between group-wise and marginal threshold). This is the shape of bound to derive.

**Honest framing (plan's fallback):** the drop is real but moderate on this subset. Larger effects are
expected where groups differ more (finer labels, DDI, models trained on lighter-skewed data) and with
ITA noise, which is not random but depends on lighting and lesion.

**Slide wording:** _"With 40% group-label noise the standard report still shows 90% for every group,
but lighter-skin patients actually get 86.5%, almost as bad as with no fairness correction at all."_

- Note: the `_fake` figures in `results/figures/` assumed G3 was harder, so they show G3 dropping.
  **Do not use them on slides.**

### 3.4 RQ1: ITA estimation audit ✅
Code: `src/ita.py` (own implementation; Kalb et al. code is CC BY-NC-ND so not reused).
ITA = atan2(L* − 50, b*)·180/π in CIELAB. ITA → Fitzpatrick type with Kinyanjui et al. thresholds
(> 55 I, 41–55 II, 28–41 III, 19–28 IV, 10–19 V, ≤ 10 VI), then grouped like the true labels.
Figures: `figures/ita_distribution.png`, `figures/ita_confusion.png`, `figures/ita_coverage_{aps,raps}.png`;
tables: `tables/ita_estimates.csv`, `tables/ita_summary.csv`.

Three estimators:
| Estimator | How | Spearman ρ with Fitzpatrick | Agreement with true group (cal+test) |
|---|---|---|---|
| **Patch** (literature: Kinyanjui / Bevan / Kalb) | 8 border patches, max ITA | **0.01** (none) | 38% |
| **Skin-mask** (ours) | YCrCb skin pixels, median ITA | −0.58 | 46% |
| **Skin-mask, tuned** (best case) | same, 2 cut-points fitted on TRAIN split | −0.58 | 60% |

**Finding A: the literature ITA method does not work on clinical photos.**
- Median patch-ITA for type VI is 89°, *higher* than type I (70°). The method assumes the image border
  is healthy skin (true for dermoscopy, e.g. ISIC). In Fitzpatrick17k clinical photos the border is
  often a white sheet, wall or clothing, and "max ITA" picks the brightest patch → background.
  ITA values > 90° (b* < 0, bluish) are physically not skin, which confirms this.
- Result: 64% of true G3 patients are labelled G1 (lightest group).

**Finding B: even a skin-aware ITA is only a rough proxy.**
- Skin-mask ITA does decrease with skin type (figure `ita_distribution.png`), but the boxes overlap
  heavily between neighbouring types.
- With the fixed literature thresholds it shifts everyone darker: only 29% of G1 are labelled G1, and
  62% of G2 are labelled G3. Why: uncontrolled clinical lighting, camera exposure and redness/inflammation
  lower L* and change b*; the thresholds were defined for controlled colorimeter measurements.
- Tuning the cut-points on our own training data (best case, unrealistic in practice) still gives only
  60% agreement, so the problem is the measurement, not just the thresholds.

**Finding C: Mondrian CP on ITA groups recovers only part of the fairness gain.**
True-group G1 coverage (20 splits):
| Method | APS | RAPS | share of Mondrian's gain recovered (APS / RAPS) |
|---|---|---|---|
| Marginal | 0.879 | 0.861 | 0 |
| Mondrian, ITA patch | 0.887 | 0.870 | 27% / 20% |
| Mondrian, ITA skin-mask | 0.895 | 0.884 | 51% / 53% |
| Mondrian, ITA skin-mask tuned | 0.890 | 0.884 | 37% / 52% |
| Mondrian, true groups | 0.909 | 0.905 | 100% |

Reported coverage by ITA group stays 0.895–0.914 for every estimator: **the standard audit again says
everything is fine.**

**Why does the better-agreeing tuned ITA not help more?**
- Coverage of true G1 depends on how *pure* the calibration set labelled "G1" is, not on overall agreement.
  Precision of the "G1" label: skin-mask fixed 71% (only 135 images, but mostly real G1),
  tuned 55% (285 images, many G2 mixed in), patch 27% (1023 images, mostly not G1).
- So "better skin-tone classifier" ≠ "fairer conformal sets". This is a useful argument for RQ3:
  the correction should use the *noise structure* (confusion matrix), not just a better estimator.

**Consistency with the noise audit (§3.3):** real ITA noise behaves like heavy simulated noise; patch
ITA (~62% wrong) gives G1 coverage close to Marginal, as the noise curves predicted.

**Slide wording:** _"The standard ITA method, built for dermoscopy, labels 64% of the darkest-skin patients
as lightest-skin on clinical photos. Fair conformal prediction calibrated on ITA groups keeps only
20–50% of its fairness benefit, while its own report still shows 90% for every group."_

❓ Open: check a sample of patch locations visually (a figure of 6 images with patches drawn) to
show the committee *why* it fails. ❓ Lesion pixels are not excluded in the skin-mask (no segmentation).

---

### 3.5 Extra checks done while writing the report ✅ (2026-12-03)
- **Empty sets** (randomized scores allow them; counted as misses, size 0): Marginal APS 2.7%,
  Mondrian APS 2.9%, Marginal RAPS 0.5%, Mondrian RAPS 1.0% of test patients (`base_long.csv`).
  **Why:** a very confident top label with small U gives score 1 − U·p > q̂. Plan: non-randomized ablation.
- **Per-split worst-group coverage / gap are NOT better for Mondrian** (worst group APS 0.878 marginal vs
  0.879 Mondrian; gap 0.048 vs 0.056). **Why:** equalized coverage is a guarantee in expectation; with
  164 G1 test images the sampling sd alone is √(0.09/164) ≈ 0.023, so one split is noisy. Means per group
  are corrected. Say this if asked "why is the gap not smaller?". Report: §4.5.3.
- **Splits with true G1 coverage < 85%** (symmetric noise, ρ 0 → 0.4): APS 10% → 25%, RAPS 5% → 35%
  (the old "10% → 25%" in §3.3 is the APS number).
- **Coverage decomposition (report Prop. 3.1):** for non-differential noise,
  cov_g = Σ_h M_gh F_g(q_h); loss = M_gg[F_g(q*_g) − F_g(q_g)] (own threshold contaminated)
  + Σ_{h≠g} M_gh[F_g(q*_g) − F_g(q_h)] (other groups' thresholds) ≤ (1−α) − F_g(min q*).
  Explains: hardest group loses; G1 loses under asymmetric noise via the first term only;
  heavy noise → marginal (symmetric, 3 groups: exactly at ρ = 2/3). Starting point for RQ2.
- **Qualitative examples** (`src/qualitative.py`, figures `qual_sets`, `qual_ita_patches`):
  a G1 malignant lesion with p(malignant) = 0.04 is missed by Marginal ({non-neo.}) but covered by
  Mondrian ({non-neo., malignant}); patch-ITA on type V images samples a blue sheet (ITA 176°), white
  cloth, a white bed sheet → all assigned G1. Resolves the ❓ in §3.4 about showing patch locations.
  (2026-12-08) Third panel replaced at the user's request: `a468181a…` (torso, patch 88°, skin-mask
  17°) excluded via `EXCLUDE` in `ita_patch_examples`; next-ranked `d95bb616…` (lower legs on white
  sheet, patch 88°, skin-mask −29°) used instead. Skin-mask range in the figure is now −29° to 9°.
  Copied to `report/figures/`. Slide deck rebuilt the same day (`node build_deck.js` with
  NODE_PATH → pptxgenjs + jszip, APPLY_THEME → pptx skill's `scripts/apply_theme.js`); theme kept,
  30 slides, validator passed, new figure confirmed embedded.
- Split-0 APS thresholds: marginal 0.953; Mondrian G1 0.964, G2 0.948, G3 0.951 (G1 highest, as expected).

## 4. Limitations to state

- Single-source subset (Atlas only, 23% of Fitzpatrick17k); DermaAmin images unavailable.
- Group and diagnosis are confounded (§1.3).
- "True" Fitzpatrick labels are themselves annotator estimates (Groh et al. 2022), not ground truth.
- One model, one training seed, 20 splits (pre-defense scope).
- Small cells: G3 benign has only ~8–9 images per cal/test split.

---

## 5. Likely questions & answers

- **"Why is your model better on dark skin?"** → §3.1: label mix; show the baseline-gain table.
- **"Is 3,734 images enough?"** → The guarantee is finite-sample; G3 has 167 calibration images
  (≥ 9 needed at α = 0.1). Variability is reported as sd over 20 splits.
- **"Are Fitzpatrick17k labels reliable enough to call 'true'?"** → No label is perfect; we treat
  them as reference and study *additional* noise. DDI (dermatologist-confirmed) is planned for next semester.
- **"Doesn't fixing coverage just make sets bigger?"** → Yes, and we report set size for every group
  (Cresswell et al. 2025 show coverage alone is not enough).
- **"Why not Kaur et al. (no group labels needed)?"** → It improves conditional coverage without a
  per-group guarantee; it is a baseline for RQ3.
- **"Lu et al. use 6 Fitzpatrick types, why do you use 3 groups?"** → Data size. Cal + test per type:
  I 69, II 259, III 415, IV 417, V 256, VI 78. After the 50/50 re-split, types I and VI have ~35–40
  calibration and ~35–40 test images. Split-to-split sd of coverage is then about ±5–7 points, which
  hides the 2–4-point effects we study (with pairs, G1 has ~164 calibration images). Lu et al. (verified
  in the paper, 2026-11-29) describe Fitzpatrick17k as 16,577 images and use each type 1–6 plus a
  "missing" type as groups. They do not report how many images they used or the per-group calibration
  sizes. They wrote in 2021, when the image links presumably still worked; we have 3,734 usable images (§1.1).
  The 3-group pooling (1–2 / 3–4 / 5–6) is the one used in the Fitzpatrick17k paper itself
  (Groh et al. 2021: 7,755 / 6,089 / 2,168 images). Second reason: ITA cannot separate
  neighbouring types (§3.4), so a 6-way ITA grouping would be mostly noise. The method itself works for
  any number of groups; a 6-group run is a cheap ablation (`n_groups` is a parameter).

---

## 6. Slide / report map

| Slide | Content | Source | Status |
|---|---|---|---|
| 2 Motivation | Fitzpatrick distribution | `figures/dataset_fitzpatrick.png` | ✅ |
| 8 Setup | dataset numbers, label mix, accuracy + baseline table | §1, §3.1 | ✅ |
| 9 Base paper | Marginal vs Mondrian | `figures/base_aps.png` (RAPS → backup), `tables/base_summary.csv` | ✅ |
| 10 Coverage loss | reported vs true coverage vs ρ | `figures/noise_symmetric_raps.png` (clearest) + `noise_asymmetric_aps.png` | ✅ |
| 11 ITA | ITA vs type + confusion matrix + coverage | `figures/ita_distribution.png`, `ita_confusion.png`, `ita_coverage_aps.png` | ✅ |
| Backup | training curve, per-class recall, hyperparameters | `probs/history_resnet50_seed42.csv`, §3.1 | ✅ (no figure yet) |

---

## 7. Change log

- **2026-11-28** Data pipeline finished (3,887 images resized; splits rebuilt: 2,016 / 224 / 747 / 747).
  Conformal code written and passes 23 sanity checks on fake data. Model trained on Kaggle
  (85.9% cal+test accuracy). Found group–label confound and reversed accuracy order.
- **2026-11-28** Base reproduction + noise audit run on real softmax (20 splits). Marginal under-covers
  G1; Mondrian fixes it at the cost of larger G1 sets. Group noise silently drops true G1 coverage
  toward the Marginal level (to 86.5% at ρ = 0.4, RAPS symmetric) while reported coverage stays ≥ 90%.
- **2026-11-28** ITA audit done. Literature patch-ITA fails on clinical photos (no correlation with skin
  type); skin-mask ITA is a rough proxy (46–60% agreement). Mondrian on ITA groups keeps only 20–53% of
  the G1 coverage gain; reported coverage still ≈ 90%. **All RQ1 pre-defense experiments are complete.**
- **2026-11-29** Corrected §2: Lu et al. use 6 Fitzpatrick types, not 3 groups. Added the justification for
  3 groups (per-type counts too small) to Q&A. Checked against the papers: Lu et al. use types 1–6 plus
  "missing", ResNet-18, 5 model initializations (no repeated cal/test re-splits), α from 0.1 to 0.5, and give
  no split sizes. Groh et al. use the 1–2 / 3–4 / 5–6 pooling.
- **2026-11-29** Data availability: Fitzpatrick17k is public (CC BY-NC-SA 3.0). The repo has only the CSV with
  URLs, and its README says some links are broken and offers the **full image set via a request form**
  (https://forms.gle/4fS35Kg8x9pkG2Bn9). Lu et al.'s repo (clu5/AAAI-22) links to the Fitzpatrick17k repo for
  data and puts predictions and weights on Google Drive (no license, so use them as a reference check only). ❓ Request
  the full set: with about 16k images, the 6-type analysis and a stronger G3 become possible.
- **2026-11-29** CSV check ✅. Our `data/raw/fitzpatrick17k.csv` is byte-for-byte identical to upstream (16,577 rows).
  Lu et al.'s `skin-info.csv` has the same rows minus 48 (41 have no URL), and on the rows both files share the
  skin type, labels, URL and qc fields are identical. All 3,734 images we use are in their CSV, so this is the same
  dataset. Their CSV marks 3,898 Atlas rows and 12,631 DermaAmin rows, and we got 3,887 of the 3,898 Atlas images.
  So the losses are the DermaAmin links, not ours.
  ❓ Their CSV's integer `label` column has 9 classes (`nine_partition_label`), and their `dataset.py` reads
  `example['label']`. Their code may have trained a 9-class model even though the paper says 3 categories.
  This is not settled; our 3-class choice follows the paper text.
- **2026-12-03** Pre-defense report written in LaTeX following `report/CSE_4000_Report_Template.pdf`
  (`report/main.tex`, chapters in `report/chapters/`, 64 pages, builds with `latexmk -pdf`). Placeholders
  in red: thesis no., supervisor, date, KUET logo (`report/figures/kuet_logo.png`), two budget estimates.
  Added `src/qualitative.py` (§3.5). Corrected the RAPS-penalty note (§2) and best epoch (§3.1).
- **2026-12-04** Report open issues (Gantt timing, thesis no., budget, reference check, …) are
  tracked in `report/note.md`; left as they are for now.
- **2026-12-05** Pre-defense deck built: `presentation/Predefense_FairCP_SkinTone.pptx` (generator
  `presentation/build_deck.js`). 22 main slides + 8 backup (B1 why 3 groups, B2 RAPS base, B3 training/recall,
  B4 asymmetric noise, B5 ITA distribution, B6 empty sets/per-split gap, B7 design decisions, B8 references).
  Main map: 3 motivation · 4 CP primer · 5 hidden problem · 6 gap table · 7 RQs · 8 pipeline · 9 dataset ·
  10 RQ1 design · 11 classifier · 12 base repro · 13 example sets · 14 RQ1a noise · 15–17 RQ1b ITA · 18 Prop. 3.1 ·
  19 limitations · 20 RQ2–RQ4 · 21 conclusion · 22 Q&A. Interactive: clickable outline cards, footer section
  chips on every slide, Q&A tiles → backups with "Back to Q&A"; click-reveal of the "actual coverage" on slides 5
  and 14; speaker notes on every slide. New number used on B6 (from `base_summary.csv`): per-split worst-group
  coverage RAPS 0.861 marginal vs 0.873 Mondrian, gap 0.067 vs 0.062 (§3.5 only gave APS).
- **2026-12-05** Reference cheat sheet + online reference check: `report/references_cheatsheet.md`.
  All 35 papers exist and the metadata is right. Completed bib details for Einbinder, Sesia, Bairaktari.
  **Open (not yet fixed in the report):** (1) ch2 overstates Kalb 2023: it compares 4 ITA methods with each other on
  ISIC18, not against annotated skin types; (2) Groh 2022 "on Fitzpatrick17k" is not confirmed; (3) ch2 leaves out Cresswell
  2025's key finding that equalized coverage *increased* disparate impact in user studies (likely committee question:
  answer with our own set-size results); (4) Gibbs 2023 is now in JRSS-B 2025, confirm and update. Suggested
  rewrites are in the cheat sheet.
- **2026-12-08** Deck restyled to match `presentation/Reference_PhD-defense-slide-final-HOSSAIN.pptx`
  (Beamer look): black section strip with clickable progress dots (Introduction / Method / Results /
  Conclusion), teal full-width title bar with title + subtitle, Montserrat, framed figures with numbered
  "Fig. N" / "Table N" captions, navy/lavender blocks, date · short title · n/N footer. **Why:** the user asked
  for the reference deck's look, kept clean. Content unchanged; new "Results: key points" slide (19);
  references moved into the main deck (23); "Thank you for your attention" slide (24) with links to the
  appendix A1–A7 (old B1–B7). 24 main + 7 appendix slides; validator passed; checked in PowerPoint renders.
  Old generator and deck kept in `presentation/_old/`. Build: `NODE_PATH` → pptxgenjs + jszip,
  `APPLY_THEME` → pptx skill's `scripts/apply_theme.js`, then `node presentation/build_deck.js`.
- **2026-12-08** Added a **Background** section (slides 3–9) for a general audience, right after Contents:
  prediction sets (toy softmax 0.55 / 0.10 / 0.35), split conformal prediction + coverage guarantee, APS/RAPS
  nonconformity scores (toy q̂ = 0.92), Marginal CP (illustration, not our data), Mondrian CP (ends on the
  key assumption "group known and correct" → leads into the problem), Fitzpatrick scale + G1–G3 pooling, ITA
  (L*–b* diagram, formula, Kinyanjui thresholds as in `src/ita.py`). **Why:** the user wants attendees to
  learn the terms before the problem. The old "Conformal prediction" primer slide in Introduction was removed
  (now covered). References +4: Vovk et al. 2005, Shafer & Vovk 2008, Fitzpatrick 1988, Chardon et al. 1991.
  Deck: 30 main + 7 appendix slides. `DECK_OUT` env var sets the output path.
- **2026-12-10** Report Ch. 4: Tables 4.14 (objectives) and 4.15 (budget) now sit in one `table[p]` float,
  each followed by a short explanatory paragraph (all 5 pre-defense objectives met, RQ1 answered, RQ2–RQ4
  next; every item free, printing is the only cost). **Why:** the report standard needs text with every table,
  and the user wanted it on the same page without overflow. Verified: page 26 (PDF p. 37) holds both tables
  and both paragraphs.
- **2026-12-10** Report Ch. 6 (p. 29): added a paragraph under 6.1 (explains P1–P4, P7 in prose) and under 6.2
  (A1–A4) to fill the half-empty chapter-opening page. **Why:** report standard wants text with every table;
  the tables float to p. 30. Verified: both paragraphs on p. 29, tables unchanged on p. 30.
- **2026-12-24** Requested the full Fitzpatrick17k image set through the official request form
  (resolves the ❓ in the 2026-11-29 entry; waiting for the link). **Why:** the full set (~16k images)
  allows the 6-type analysis and a stronger G3, and removes the "23% single-source subset" limitation
  reviewers would attack. Next: request DDI (Stanford AIMI research-use agreement) as the RQ3 gold
  set and external test; follow up by email if no reply by ~2026-12-31. Publication target:
  MICCAI 2027 (deadline 2027-02-25, 23:59 PT); results to be frozen by ~2027-01-28.
- **2026-12-24** Read DDI's official loader code (from their GitHub; data not downloaded yet, 🔶 until
  `ddi_metadata.csv` is checked). Download page: Stanford AIMI
  (https://stanfordaimi.azurewebsites.net/datasets/35866158-8196-48d8-87bf-50dca81df965).
  (1) Skin tone is given only as **12 / 34 / 56**, the same pooling as our G1/G2/G3, which is a
  further reason for 3 groups (add to Q&A §5). (2) Diagnosis is **binary benign / malignant**, with no
  non-neoplastic class, so our 3-class model needs a binary mapping on DDI
  (p_mal vs p_nn + p_benign). For RQ3's gold set only the true skin tone is needed, so DDI works there
  directly. ❓ The DDI clinic's photos differ from Fitzpatrick17k's, so M estimated on DDI may not transfer;
  state this as a limitation or test it. Do not reuse their loader as-is: `path.split("/")` fails on
  Windows paths, and `subset()` assumes the CSV row order matches the sorted file order. Write our own
  `src/ddi.py`.
- **2026-12-24** DDI downloaded ✅. The Stanford AIMI download came as `.circ`, but it is a normal ZIP
  (starts with `PK`), so it was renamed to `.zip` and extracted to `data/raw/DDI/`
  (656 PNGs in a flat folder plus `ddi_metadata.csv`). Columns: `DDI_ID, DDI_file, skin_tone (12/34/56),
  malignant (True/False), disease` (78 diseases). Counts (benign / malignant):
  G1 159 / 49 (208), G2 167 / 74 (241), G3 159 / 48 (207).
  **Finding:** groups are almost balanced and the malignant share is similar (24% / 31% / 23%), so
  DDI largely **removes the group–label confound** of our Fitzpatrick17k subset (§1.3). That makes it
  useful for a cleaner skin-tone effect. ❓ Some of the 78 diseases may be non-neoplastic: check this
  by mapping disease names to the Fitzpatrick17k `three_partition_label`.
- **2026-12-24** `src/ddi.py` written ✅ (run with `.venv\Scripts\python.exe src/ddi.py [--map-fitz]`;
  `--ckpt … --out …` exports softmax to `results/probs/ddi_*.npz`, same idea as `export_probs.py`).
  Encoding: skin_tone 12/34/56 → G1/G2/G3 (`group_idx` as in `data.py`), y = 1 if malignant.
  `DDIDataset` returns the same (img, y, group_idx, i) as `SkinDataset`, with the same eval transform.
  The 3-class output is collapsed by `to_binary_probs` → [1 − p_mal, p_mal]. Files are matched by
  name only, so Windows paths work (the official loader's bug is avoided).
  **Disease check** (`results/tables/ddi_disease_map.csv`): exact names match Fitzpatrick17k for only
  210 / 656 images (DDI uses finer names, e.g. melanocytic-nevi, squamous-cell-carcinoma-in-situ).
  (1) DDI's "benign" includes **non-neoplastic** conditions (dermatomyositis, keloid, folliculitis,
  eczema, verruca vulgaris, molluscum, abrasions …), so a 3-class evaluation on DDI is not possible
  without manual relabelling. **Use the binary mapping** (non-neoplastic + benign vs malignant).
  (2) **Actinic keratosis** (4 images) is *malignant* in Fitzpatrick17k but *benign* in DDI, a
  label-definition mismatch; mention it if DDI malignant-vs-benign errors are discussed.
- **2026-12-30** Full Fitzpatrick17k found on Kaggle (`asosenge/fitzpatrick17k`). 🔶 Not downloaded yet. From the
  file list: the first 13,199 images (sorted by name) have none missing, and 3,131 / 3,131 shared with our Atlas
  copies have the same byte size. `nazmusresan/fitzpatrick17k` was rejected: folder "background removed", 0 / 3,887 sizes match.
  ❓ Check near-duplicates across splits before reporting final numbers.
- **2026-12-30** **Decision (before any full-data result): use the 6 Fitzpatrick types only; the 3 merged groups are dropped.**
  Replaces the 3-group choice in §2 for the full data; pre-defense results stay 3-group.
  **Why:** (1) calibration images per type are now 590 / 961 / 661 / 556 / 307 / 127, so the "types too small" reason is gone;
  (2) Lu et al. use 6 types; (3) type VI is only 29% of G3, so merging can hide it.
  Exception: DDI only records 12 / 34 / 56, so it keeps 3 groups (defined inside `src/ddi.py`).
  **Finding ✅:** the CSV's two skin-type labels (`fitzpatrick_scale`, `fitzpatrick_centaur`; 15,230 images with both) agree exactly on
  47.9%, within one type on 91.0%, and on the 3 groups for 76.8%. Centaur is lighter on 39.8%, darker on 12.3%.
  So call the label a *reference*, not truth. Idea: use the second label as real (not simulated) noise; ❓ check novelty.
  **Code ✅:** `GROUPS` / `FITZ_TO_GROUP` in `src/data.py` now define I–VI, so splits, training, export and Mondrian follow.
  `src/ita.py` tunes 5 cut-points instead of 2 (same answer as the old search when run on 3 groups).
  The pre-defense 3-group splits and results need the old code (commit f77e116).
  **To do:** plots and qualitative figures for 6 types, and a "neighbouring type" noise model.
  **Where:** report Dataset + Method (grouping); paper motivation (label disagreement).
- **2026-12-30** Full dataset verified on Kaggle ✅ (run by the user): 16,577 / 16,577 images resized, 0 failed; all 16,012 with a
  known skin type usable. Splits: train 8,646 / val 961 / cal 3,202 / test 3,203, balanced by 6 types × label.
  Smallest cells: type VI has 9 benign and 12 malignant images in cal (same in test). Always predicting
  non-neoplastic would score 73.0%, so accuracy must be compared with that. **Where:** report Dataset section.
- **2026-12-30** Full-data model trained ✅ (Kaggle GPU, ResNet-50, 15 epochs; best = 13th epoch, val acc 0.830; train acc 0.984 there, so it overfits).
  Accuracy on cal + test (n = 6,405): **82.4%**; I 78.0, II 81.3, III 82.9, IV 85.3, V 85.2, VI 88.6. Cal 82.1 vs test 82.7: they agree.
  Gain over always answering non-neoplastic (73.0% overall): I +8.5, II +10.7, III +11.0, IV +9.4, **V +5.2, VI +5.1**.
  **Finding:** raw accuracy is highest on type VI, but the gain is smallest on V and VI (label mix, as in §3.1).
  **ITA vs reference type (exact match, 16,012 images):** patch 27.2%, skin-mask 24.8%, tuned patch 29.8%, tuned skin-mask 34.6%.
  Always guessing type II would match 30.0%, so untuned ITA is worse than that. The reference labels are themselves uncertain.
  **Where:** report Results (accuracy table, ITA table).
- **2026-12-30** Base experiment on the full data, 6 types ✅ (20 splits, α = 0.1; `results/tables/base_summary_full.csv`).
  Marginal APS coverage I–VI: 88.2 / 88.4 / 89.6 / 92.1 / 90.5 / 92.8 (all 89.6). Mondrian APS: 90.0 / 89.6 / 89.0 / 89.8 / 90.4 / 91.8 (all 89.7).
  Highest minus lowest mean coverage: APS 4.6 → 2.8 points, RAPS 5.7 → 1.9.
  **Finding:** marginal CP under-covers the *lightest* types (I, II), by about 2 points, and over-covers IV and VI. Same direction as
  the pre-defense result. Mondrian fixes I and II at the cost of larger sets (type I 1.43 → 1.52, II 1.36 → 1.42) and smaller sets for IV and VI.
  **Why (likely):** types I and II have the lowest accuracy (78.0, 81.3); VI is 83.5% non-neoplastic, the easy class.
  **Caution:** the gap is small; type VI varies by ±3 points between splits. Do not claim that dark skin is under-covered.
  **Where:** report Results (base reproduction).
  **Important:** *within one split* the best-minus-worst gap is NOT clearly smaller with Mondrian: APS 5.5 → 5.6 points (smaller in 11 / 20
  splits), RAPS 6.4 → 5.7 (14 / 20). Mondrian removes the systematic error (types I and II are below 90% in 18–20 of 20 splits with marginal), but its
  per-type thresholds use fewer images, so they are noisier. Report both views; do not claim "Mondrian halves the gap" from the averages alone.
- **2026-12-30** Old 3-group model data deleted; the full-data model now uses the normal file names (no `_full`): `results/probs/*resnet50_seed42*`,
  `data/splits/`, `ita_estimates.csv`, `base_*.csv`, `dataset_stats.csv`, `checkpoints/resnet50_seed42/best.pt`.
  To be made again with 6 types: `noise_*.csv`, `ita_long/summary.csv`, `qual_*.csv` and all of `results/figures/`.
  Old versions are in git: commit f77e116 (branch `main`).
