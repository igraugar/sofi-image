# Changelog

## 2.0.0

This release corrects twelve defects, replaces every fallback with an explicit error, completes the bundled data and adds a test suite. It is a major release because inputs that were silently adjusted before are now refused, as listed under "Errors instead of fallbacks".

### Defects corrected

1. `lowneg` excluded the explained class only when the training set held no more than `max_candidates` images. The class filter now runs before the subsample.
2. SLIC inside a region of interest dropped the first segment of that region. The outside is set to minus one explicitly, the inside is renumbered from zero, and the run stops with an error should any pixel of the region remain outside every segment.
3. A label map given under `segmentation="mask"` was read as a boolean region of interest and collapsed into one segment. It now stays a label map, and a region of interest given beside it confines it.
4. A region of interest passed beside a ready segmentation was ignored by `explain`, `inspect`, `score_ranking`, `build_objective` and the studies of `Experiment`. The segmentation is now confined to it on every route.
5. The channel layout was probed channels first for every framework, so a scikit-learn model or a plain callable trained on color images read its pixels in the wrong order.
6. `road` drew fresh noise on every call, which made the objective random. The noise is drawn once per segment and replica.
7. `load_dataset("pneumonia")` failed because the repository held masks for 299 of the 3,166 images.
8. Tracking a class other than the predicted one reported a class change at the first step. The change is measured against the class predicted before any perturbation.
9. `aggregate_explanations` compared segment counts alone. It compares the label maps.
10. Without a seed, `explain` and `score_ranking` fitted randomized operators on different draws, so `Experiment.rankings` rescored SOFI under another substitution. Every explanation records `random_state`, which `score_ranking`, `feature_occlusion` and `compare_rankings` accept.
11. `robustness_score` compared segment positions across images without checking that they share a partition.
12. `score_ranking` raised `NameError` when no segmentation was given.

### Errors instead of fallbacks

- `channels_first="auto"` uses the convention of the framework and never retries the other layout. A scikit-learn estimator is offered images, then rows, once, on the probe, and the choice is fixed.
- A model output with several elements, scores that are not finite, `output="proba"` on scores that are not probabilities, and a class list whose length differs from the model are errors.
- Labels are read by one rule, in every operator, in `Experiment` and in `select_reliable_instances`, and checked at construction. A label names a class or gives the integer position of its column. Labels that fit neither reading, or fit both in disagreement, are refused. They were previously guessed as integers or as alphabetically sorted codes.
- A region of interest must be binary. Soft masks, masks whose channels disagree and a region given twice are refused.
- Segmentation arguments the procedure would not read, a label map shaped unlike the image or holding non-integer values, and `convert2lab=True` on a grayscale image are refused.
- `lowneg` requires training labels unless a reference is given, and refuses a pool larger than the images of other classes. `background` refuses more replicas than eligible images. Constants refuse a channel count that differs from the training data.
- `taper` wider than the smallest segment is refused.
- `admissible_line_search` without an admissible constant, `stable_constant` when no constant avoids the surge, and a substitution that never moves the response raise `InadmissibleOperatorError`.
- `marginalization="auto"` records an inadmissible candidate in its trials and stops with `InadmissibleOperatorError` when no candidate is admissible, instead of keeping a substitute winner. Any other error of a candidate stops the run.
- `robustness_score` refuses bare orders unless their partitions are passed or declared shared with `shared_partition=True`.
- `load_dataset` reads the masks whole or not at all, and a non-binary mask file is an error. Classes passed by the caller keep the caller's order.
- The normalization anchors are always the extremes of the reference sweep, and `Objective.normalize` no longer clips.
- `plot_animation` requires IPython and a GIF among the formats, and images with two or more than three channels must be drawn through `display`.
- `tqdm` and `seaborn`, both declared dependencies, are imported directly instead of being skipped when missing.

### Additions

- The `stable_constant` operator described in the README, and the `InadmissibleOperatorError` exception.
- `ClassifierWrapper.label_positions`, the single mapping from labels to probability columns.
- `random_state` on every explanation and on `score_ranking`, `feature_occlusion` and `compare_rankings`.
- `shared_partition` and `segmentations` on `robustness_score`.
- A `status` column in `Experiment.operators`.
- A test suite under `tests`.

### Data and demonstration

- The bundled mask tree is complete, one binary mask for each of the 3,166 images.
- `SOFI_demo.ipynb` was executed from start to end against this release. Every partition confined to the lungs holds one more segment than before, since masked SLIC no longer drops one, so the results differ from the previous run, and the figures the README quotes were updated to match.
- The README describes raw curves, the actual candidates of `marginalization="auto"`, the `road` operator, the layout rule and the error policy.
