# Limitations

This page states what the results do **not** show. It is meant to be read with the
[model card](model_card.md).

## Evaluation

- **The official test split shares designs with training.**
  - 88 % of official test parts (4,699 / 5,327) share a source design with a train or
    validation part, so official-test scores may be optimistic.
  - The stricter estimate is the **unseen-design subset**: 596 parts and 11,165 faces, with
    macro-F1 0.719 ± 0.022 against 0.735 ± 0.002 on the official split. That subset is
    small, and its uncertainty is larger.
- **Validation and test are different things.**
  - The architecture and checkpoint were chosen on validation only.
  - Test numbers were measured once, afterwards, under a frozen plan.
  - Validation figures (macro-F1 0.742 ± 0.010) must not be quoted as test results.
- **Only three seeds.** Means ± SD over 3 seeds describe training variability coarsely. They
  are not confidence intervals. Part-level bootstrap intervals are reported separately in
  [final_evaluation.md](final_evaluation.md).
- **Stage 06 disclosure.** Two geometry-validation rules in label alignment were added after
  inspecting geometry runs that included official test parts:
  - the strict-residual tier for colour collisions;
  - the 100k-triangle budget with coarse re-meshing.

  No operation labels were used for these decisions, the thresholds were calibrated on
  training parts, and every part was re-aligned with the final code. It is still a
  departure from a fully blind test split.

## Model behaviour

- **RevolveEnd is rare:** 320 training faces and 69 test faces. Its test F1 is 0.403 ± 0.022
  and unstable.
- **Complex parts are harder.** Macro-F1 falls from about 0.71–0.74 for parts with up to
  80 faces to 0.615 ± 0.020 for parts with 81 or more faces (63 test parts).
- **Extrude and cut faces are often geometrically identical.** CutSide (0.685) and CutEnd
  (0.663) are the weakest frequent classes.
- **Softmax scores are not calibrated.** No calibration was fitted or measured. The
  confidence map and score-based queries rank faces; they do not give probabilities of
  correctness.
- **Geometry does not determine history.** The final B-Rep does not uniquely determine the
  modelling operations that produced it. A prediction is a plausible explanation of a face,
  not a reconstruction of the designer's feature tree or parameters.
- **Orientation.** Some input features rotate with the part, so predictions are not
  guaranteed to be rotation-invariant.

## Scope

- **One data source.** Training used Fusion 360 Gallery parts only: single bodies, user
  designs, and Fusion's operation semantics. Other CAD systems, assemblies, imported
  meshes, sheet metal and industrial libraries were not evaluated.
- **No verified accuracy on the bracket.** The custom mounting bracket has no face-level
  ground truth, so its predictions are shown qualitatively only. A heuristic comparison
  with the construction intent is described in [mounting_bracket.md](mounting_bracket.md).
- **Queries are deterministic rules.** The natural-language bar is a fixed grammar. It does
  not understand free language, and it rejects ambiguous requests.
- **Latency depends on hardware and part.** The reported timings were measured on one
  development machine:
  - model forward pass: about 1–2 ms;
  - STEP to prediction: 17–655 ms on the curated examples and 211 ms on the bracket.

  Feature extraction grows with part complexity.
- **Platform.** Only Windows 11 with Python 3.11 was tested.

## Status

This is a research prototype. It is not production-certified, not validated for
safety-critical, manufacturing or commercial decisions, and not shown to generalise beyond
the evaluated data.
