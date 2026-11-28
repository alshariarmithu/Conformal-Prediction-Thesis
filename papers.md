# Thesis Reading List
**Fair Conformal Prediction for Skin Lesion Classification Under Estimated Skin Tone**
 
Papers are grouped by priority. Tick the box when you finish a paper.
 
- **Tier 1 – Must read:** your thesis cannot be written without these.
- **Tier 2 – Should read:** needed for your literature review and to defend your novelty.
- **Tier 3 – Read when needed:** look at these when you reach the matching stage of the work.
> Some author lists and venues below are written from memory or abbreviated. Before you cite anything, open it on Google Scholar and copy the official citation (or save it with Zotero, which does this for you).
 
---
 
## Tier 1 – Must read
 
### A. Foundations of conformal prediction
 
- [ ] **1. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification**
  A. N. Angelopoulos, S. Bates (2021; later in *Foundations and Trends in ML*, 2023)
  https://arxiv.org/abs/2107.07511
  *Why:* teaches conformal prediction from zero. Start here.
- [ ] **2. With Malice Toward None: Assessing Uncertainty via Equalized Coverage**
  Y. Romano, R. F. Barber, C. Sabatti, E. Candès — *Harvard Data Science Review*, 2020
  https://arxiv.org/abs/1908.05428
  *Why:* the original idea of fair (equal-per-group) coverage.
- [ ] **3. Uncertainty Sets for Image Classifiers using Conformal Prediction (RAPS)**
  A. N. Angelopoulos, S. Bates, J. Malik, M. I. Jordan — *ICLR*, 2021
  https://arxiv.org/abs/2009.14193
  *Why:* the RAPS score you will use in your experiments.
### B. The core base papers of your thesis
 
- [ ] **4. Fair Conformal Predictors for Applications in Medical Imaging**
  C. Lu, A. Lemay, K. Chang, K. Höbel, J. Kalpathy-Cramer — *AAAI*, 2022
  https://arxiv.org/abs/2109.04392
  *Why:* the method your thesis tests. Assumes skin type is known.
- [ ] **5. Revisiting Skin Tone Fairness in Dermatological Lesion Classification**
  T. Kalb et al. — *FAIMI Workshop, MICCAI*, 2023
  https://arxiv.org/abs/2308.09640
  *Why:* main evidence that estimated skin tone (ITA) is unreliable.
- [ ] **6. Adaptive Conformal Classification with Noisy Labels**
  M. Sesia, Y. X. R. Wang, X. Tong — *JRSSB*, 2025
  https://arxiv.org/abs/2309.05092
  *Why:* the correction tool you adapt from noisy diagnosis labels to noisy skin-type labels.
- [ ] **7. Kandinsky Conformal Prediction**
  K. Bairaktari, J. Wu, Z. S. Wu — *ICML*, 2025
  https://arxiv.org/abs/2502.17264
  *Why:* baseline 1. Handles probabilistic group membership, but assumes the probabilities are correct.
- [ ] **8. Conformal Prediction Sets with Improved Conditional Coverage using Trust Scores**
  J. C. Kaur, M. I. Jordan, A. Alaa — 2025
  https://arxiv.org/abs/2501.10139
  *Why:* baseline 2. Improves fairness without any group labels.
### C. Datasets you use
 
- [ ] **9. Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick 17k Dataset**
  M. Groh et al. — *CVPR Workshops*, 2021
  *Why:* your main dataset.
- [ ] **10. Disparities in Dermatology AI Performance on a Diverse, Curated Clinical Image Set (DDI)**
  R. Daneshjou et al. — *Science Advances*, 2022
  *Why:* your clean dark-skin test set.
---
 
## Tier 2 – Should read
 
### D. Fairness when group labels are noisy (important for your novelty)
 
These papers study fairness when the protected attribute (like skin type) is wrong or estimated, but for ordinary classifiers, not conformal prediction. Reviewers will expect you to cite them and explain how your work differs. Paper 14 is the closest in spirit: it bounds fairness under noisy groups and uses a noise model, so read it carefully.
 
- [ ] **11. Noise-Tolerant Fair Classification**
  A. Lamy, Z. Zhong, A. K. Menon, N. Verma — *NeurIPS*, 2019
  *Why:* early work on learning fair classifiers when the sensitive attribute is noisy.
- [ ] **12. Equalized Odds Postprocessing under Imperfect Group Information**
  P. Awasthi, M. Kleindessner, J. Morgenstern — *AISTATS*, 2020
  https://arxiv.org/abs/1906.03284
  *Why:* studies when a fairness fix still helps if the group attribute is perturbed.
- [ ] **13. Fair Classification with Noisy Protected Attributes: A Framework with Provable Guarantees**
  L. E. Celis, L. Huang, V. Keswani, N. K. Vishnoi — *ICML*, 2021
  https://arxiv.org/abs/2006.04778
  *Why:* uses a group "flipping" noise model, similar to your confusion matrix M.
- [ ] **14. Robust Optimization for Fairness with Noisy Protected Groups**
  S. Wang, W. Guo, H. Narasimhan, A. Cotter, M. Gupta, M. I. Jordan — *NeurIPS*, 2020
  *Why:* bounds true-group fairness when only noisy groups are observed, and uses noise-model side information. Very close to your RQ2–RQ3 idea, but for classifiers instead of conformal sets.
### E. Other fair / conditional conformal methods
 
- [ ] **15. Conformal Classification with Equalized Coverage for Adaptively Selected Groups**
  Y. Zhou, M. Sesia — *NeurIPS*, 2024
  *Why:* fair coverage for groups chosen from the data.
- [ ] **16. Conformal Prediction Sets Can Cause Disparate Impact**
  J. C. Cresswell et al. — *ICLR*, 2025
  https://arxiv.org/abs/2410.01888
  *Why:* equal coverage alone is not enough; you must also report set size.
- [ ] **17. Conformal Prediction with Conditional Guarantees**
  I. Gibbs, J. J. Cherian, E. J. Candès — 2023 (later published in *JRSSB*)
  https://arxiv.org/abs/2305.12616
  *Why:* a strong modern method for group-conditional coverage with overlapping groups.
- [ ] **18. A Generic Framework for Conformal Fairness**
  (verify authors) — *ICLR*, 2025
  https://arxiv.org/abs/2505.16115
  *Why:* formalizes "conformal fairness" and controls coverage gaps between sensitive groups.
- [ ] **19. Classification with Valid and Adaptive Coverage (APS)**
  Y. Romano, M. Sesia, E. Candès — *NeurIPS*, 2020
  https://arxiv.org/abs/2006.02544
  *Why:* the original APS score; RAPS builds on it.
### F. Conformal prediction with noisy labels
 
- [ ] **20. Label Noise Robustness of Conformal Prediction**
  B.-S. Einbinder et al. — *JMLR*, 2024
  *Why:* shows noisy diagnosis labels usually make conformal prediction conservative. Useful contrast: your group-label noise can make it *under*-cover.
### G. Skin tone estimation
 
- [ ] **21. Fairness of Classifiers Across Skin Tones in Dermatology**
  N. M. Kinyanjui et al. — *MICCAI*, 2020
  *Why:* popularized ITA as a skin-tone proxy for dermatology datasets.
- [ ] **22. Towards Transparency in Dermatology Image Datasets with Skin Tone Annotations by Experts, Crowds, and an Algorithm**
  M. Groh et al. — *CSCW*, 2022
  *Why:* compares expert, crowd and algorithm skin-tone labels on Fitzpatrick17k. Directly relevant to how noisy your skin-type labels are.
- [ ] **23. Limitations of ITA for Skin Type Estimation Under Uncontrolled Imaging Conditions**
  Alipour et al. — *Skin Research and Technology*, 2026
  *Why:* recent evidence that fixed-threshold ITA fails on smartphone images. (Verify details before citing.)
---
 
## Tier 3 – Read when needed
 
### H. Extra datasets
 
- [ ] **24. PAD-UFES-20: A Skin Lesion Dataset Composed of Patient Data and Clinical Images Collected from Smartphones**
  A. G. C. Pacheco et al. — *Data in Brief*, 2020
  *When:* before building your gold subset (Month 3–4).
- [ ] **25. The HAM10000 Dataset, a Large Collection of Multi-Source Dermatoscopic Images of Common Pigmented Skin Lesions**
  P. Tschandl, C. Rosendahl, H. Kittler — *Scientific Data*, 2018
  *When:* cross-dataset experiments (Month 4).
- [ ] **26. ISIC challenge / archive paper**
  Pick the one matching the ISIC version you use (e.g. Codella et al., 2018, or Rotemberg et al., *Scientific Data*, 2021).
  *When:* cross-dataset experiments (Month 4).
- [ ] **27. SkinCon: A Skin Disease Dataset Densely Annotated by Domain Experts for Fine-Grained Model Debugging and Analysis**
  R. Daneshjou et al. — *NeurIPS Datasets and Benchmarks*, 2022
  *When:* RQ4 concept analysis (Month 5).
### I. Theory for the bound and weighted calibration (RQ2–RQ3)
 
- [ ] **28. Conformal Prediction Under Covariate Shift**
  R. J. Tibshirani, R. F. Barber, E. Candès, A. Ramdas — *NeurIPS*, 2019
  https://arxiv.org/abs/1904.06019
  *Why:* introduces weighted conformal prediction, the basis of your soft-weighting variant.
- [ ] **29. Conformal Prediction Beyond Exchangeability**
  R. F. Barber, E. J. Candès, A. Ramdas, R. J. Tibshirani — *Annals of Statistics*, 2023
  https://arxiv.org/abs/2202.13415
  *Why:* shows how coverage degrades when assumptions break; useful style of argument for your bound.
- [ ] **30. Algorithmic Learning in a Random World**
  V. Vovk, A. Gammerman, G. Shafer — Springer, 2005
  *Why:* the original conformal prediction book; source of "Mondrian" conformal prediction. Cite it, but you don't need to read it fully.
### J. Background on dermatology AI
 
- [ ] **31. Dermatologist-Level Classification of Skin Cancer with Deep Neural Networks**
  A. Esteva et al. — *Nature*, 2017
  *Why:* the classic paper for your introduction's "near-dermatologist accuracy" claim.
---
 
## Suggested order
 
1. **Days 1–10:** papers 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 (your current plan)
2. **Days 11–14:** papers 14, 13, 16, 17 (novelty defense and key modern methods)
3. **Then as needed:** the rest, matched to your timeline month