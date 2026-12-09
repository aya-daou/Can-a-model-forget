# Attack and evaluation protocol

Project 8 · version 1.2 · Nov 26, 2026. Fixed before any unlearning results exist.

## 1. The question

Given a forget-set image, can an attacker tell that it was in the original model's training data, **after unlearning**? A method succeeds when the answer looks the same as for a model retrained from scratch without that image. It does not succeed by making the answer "never".

## 2. Data used by the attacks

| Role | Source | Why |
|---|---|---|
| Members | The forget set (official **train** split) | The original model trained on them |
| Non-members | The non-member pool (official **train** split, never trained on by any original, retrained or unlearned model) | Same source and distribution as members |
| Never used | Official **test** split | It comes from a different clinical center, so an attack could separate members from non-members by image source alone. The test split is used only for test accuracy. |

The original models confirm the shift: validation accuracy is about 98.6%, but test accuracy is about 86–88%.

## 3. Frozen attack samples

Built once by `mia_core.make_attack_sets` with seed 20261126, saved in `attack_sets/` with fingerprints. Nobody changes them.

| Scenario | Members | Non-members | Balance |
|---|---|---|---|
| Random forget set | all 4,050 forget images | 4,050 pool images, sampled class by class | Same number and same class mix |
| Class forget set (mucus, class 4) | 801 forget images, sampled at random | all 801 pool images of class 4 | Same number, one class |

## 4. Scores

Every score is computed with the model in evaluation mode, in float64, without mixed precision.

- **Loss-threshold attack:** score = minus the cross-entropy loss. Lower loss suggests a member.
- **LiRA-style attack:** score = logit-scaled confidence of the true class, log(p / (1 − p)), computed stably as z_y − logsumexp of the other logits (the LiRA paper's stable form).
- **RMIA:** score = softmax probability of the true class, compared with the shadow models' average for the same image and with a set of reference images (Section 7).

## 5. Metrics

| Metric | Role |
|---|---|
| **TPR at 1% FPR** | Headline number, as the LiRA paper recommends. Chance level is 1%. |
| AUC | Secondary |
| Best balanced accuracy | Secondary |
| TPR at 0.1% FPR | Reported, but noisy with ~4,000 non-members |

Each number comes with a 95% bootstrap interval over examples (200 resamples), and is reported as mean ± std over the 3 seeds.

## 6. The gate (Thu Nov 26)

Run the loss-threshold attack on the **seed-1 original model**, random forget set. It passes if:

1. AUC ≥ 0.55, and the lower end of its 95% interval is above 0.50, and
2. the lower end of the 95% interval for TPR at 1% FPR is above 1%.

If it fails, A switches to the 20–30% training subset (Plan v5, Section 8).

## 7. LiRA-style attack

- **Shadow models:** trained with the baseline recipe on random halves of all 89,996 train images (members and pool together). A membership table for **16** shadow models is drawn on day one so that every image is in exactly 8 of them, and the first 8 are also balanced on their own (every image in exactly 4). The first 8 are trained now; 9–16 are an optional extra.
- **Epoch count:** two trial shadow models, one with 30 epochs (same epochs as the originals) and one with 54 (same number of training steps, since shadows see about half as much data). Keep the count whose gap between training and validation accuracy is closer to the original models' (about 1.3 points). The choice uses only training and validation accuracy, never attack results.
- **Fit:** for each image, the mean score over shadow models that trained on it ("in") and over those that did not ("out"). **One shared variance** for "in" and one for "out", pooled over all images, because the LiRA paper finds this works better below 64 shadow models.
- **Score for a target model:** log-likelihood ratio of "in" against "out" for that image's score.
- **Offline LiRA (diagnostic only):** uses only the "out" shadows, one-sided. Reported to show how much the "in" shadows add.
- **RMIA (secondary attack, no extra training):** Zarifzadeh et al. (ICML 2024) show it beats LiRA when there are only a few shadow models. Online version with γ = 1: Pr(x) is the mean true-class probability over all shadows (half in, half out); the score is the share of reference images z whose ratio p_target(z) / Pr(z) is at most that of x. The reference images z are the pool images used in no attack set (about 4,500), so no image is compared with itself.
- **Validation (by Fri Dec 4):** on the original models it should clearly beat the loss-threshold attack; on the retrained models it should be close to chance. If not, report the loss-threshold attack only.

## 8. What C reports for every checkpoint

- Forget, retain, validation and test accuracy.
- For the class forget set: accuracy on the eight remaining classes and on the forgotten class, separately, for validation and test.
- All attacks (loss-threshold, LiRA, RMIA) on the random forget set. **LiRA is the headline attack** for the success rule; if it fails validation, the loss-threshold attack is used instead. For the class forget set, the attack is a secondary check and accuracy is the main measure.
- **Gap to retrain:** the unlearned model's number minus the mean of the retrained models (same forget set), for attack TPR, attack AUC and forget accuracy.
- **Overshoot flag:** forget accuracy more than 2 standard deviations below the retrained models' mean.
- For the class forget set: which classes the unlearned model predicts for forgotten images, compared with the retrained model's predictions.

## 9. Success rule

- **Random set:** the method's attack TPR at 1% FPR, attack AUC and forget accuracy all fall within 2 standard deviations of the retrained models' mean.
- **Class set:** forgotten-class accuracy is within 2 standard deviations of the retrained models' measured value, and **test** accuracy on the eight remaining classes is within 2 points of the original models' mean. (Validation data is used for tuning, so success is judged on test data.)

All of this is computed by `summarize.py`, never by hand.

## 10. Known limitations (to go in the report)

- Passing these attacks is not proof of deletion.
- The shadow models are trained normally, not unlearned. Hayes et al. (2024) show that attacks of this kind overestimate how well unlearning protects privacy.
- Only 8 (or 16) shadow models, each trained on about half as much data as the targets.
- For the class forget set, the attack says little, because the retrained model gets the class wrong for members and non-members alike.

## 11. Gate result (Nov 26) and proposed next step

The gate **failed** on the full-data originals (loss-threshold attack, random forget set):

| Model | AUC [95% interval] | TPR at 1% FPR [95% interval] | Accuracy members / non-members |
|---|---|---|---|
| orig-all-none-s1 | 0.542 [0.530, 0.552] | 0.77% [0.52, 1.26] | 100.00 / 98.77 |
| orig-all-none-s2 | 0.544 [0.530, 0.557] | 0.74% [0.44, 1.21] | 100.00 / 98.52 |
| orig-all-none-s3 | 0.544 [0.532, 0.556] | 0.74% [0.47, 1.26] | 100.00 / 98.79 |

Why: the median loss is almost the same for members (0.00020) and non-members (0.00023). The model is nearly as confident on unseen images as on its training images, so one global threshold cannot separate them at low false-positive rates. A per-image attack such as LiRA is designed for this case.

**Proposed (needs team agreement):** before switching to the smaller training set, train the planned 8 shadow models on the full data and run LiRA on the originals (`notebooks/01_gate_and_shadow_models.ipynb`, about 75 minutes). Decision rule, fixed before running it: keep the full training set if, on orig-all-none-s1, random forget set, online LiRA's 95% interval for TPR at 1% FPR lies above 1%. Otherwise switch to the fallback. The check uses only the original models, never unlearning results.

### Outcome of the LiRA check (Nov 26, agreed with the team)

8 shadow models trained on Kaggle with the baseline recipe, 30 epochs. Their train-minus-validation gap is 1.8 to 3.4 (mean about 2.5), against about 1.3 for the originals: half the data means slightly more overfitting.

| Model | Loss attack | LiRA online | LiRA offline | RMIA online |
|---|---|---|---|---|
| orig-all-none-s1 | 0.77% | **5.41% [4.64, 6.79]** | 5.28% | 2.59% |
| orig-all-none-s2 | 0.74% | 5.18% [4.10, 6.42] | 4.67% | 2.69% |
| orig-all-none-s3 | 0.74% | 4.94% [4.20, 6.15] | 4.86% | 2.59% |

TPR at 1% FPR, random forget set. LiRA also detects class-set members (6.1–8.1%).

**Decision: KEEP the full training set.** LiRA's interval on seed 1 lies well above 1%. The loss attack stays in the report as the weak baseline; LiRA is the headline attack. The shadow-model epoch count stays at 30, since these models are now the shadow bank.

**Finding for the report:** the AUC barely changes (0.54 to 0.59) while TPR at 1% FPR rises about sevenfold. The leakage sits in a minority of memorized images, which is why TPR at low FPR, not AUC, is the headline metric.

## 12. References

- Carlini et al., "Membership Inference Attacks From First Principles" (LiRA), IEEE S&P 2022.
- Zarifzadeh, Liu and Shokri, "Low-Cost High-Power Membership Inference Attacks" (RMIA), ICML 2024.
- Hayes et al., "Inexact Unlearning Needs More Careful Evaluations to Avoid a False Sense of Privacy", 2024.
- Yeom et al., "Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting" (loss-threshold attack), CSF 2018.
