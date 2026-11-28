# Thesis Notes: Findings, Reasons and Talking Points

Running log for the pre-defense slides and the report. Each entry says **what** we found,
**why** it happens and **where** it goes (slide / report section).
Status tags: ✅ verified from our data · 🔶 expected, not yet confirmed · ❓ open question.

_Last updated: 2026-11-28_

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
| RAPS k_reg = 1, λ = 0.1 | With K = 3 the penalty only affects the 3rd label; fixed a priori, not tuned. ❓ tune later. |
| Mondrian CP written ourselves | It is short; Lu et al. code used only to cross-check. |
| Always evaluate by TRUE group | Core of the thesis: a method calibrated on noisy groups must be judged on the groups patients really belong to. |

---

## 3. Results

### 3.1 Training ✅ (Kaggle T4, best checkpoint = epoch 8, val acc 0.906)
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
