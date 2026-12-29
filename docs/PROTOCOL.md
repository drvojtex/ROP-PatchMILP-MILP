# Study protocol

## Cohorts and selection

The binary target is normal versus ROP stages 1–3. Only ROP-VL image diagnoses supervise training. Five patient-disjoint bins preserve the four diagnosis strata as closely as possible using `StratifiedGroupKFold` with seed 20261124. Bins 0–3 rotate through validation, leaving three training bins. Bin 4 is the shared test set for all eight models. The four fold results therefore share patients.

Within each fold the best epoch maximises validation image AUROC, with a minimum improvement of 1e-6. The threshold maximises validation balanced accuracy over the observed probabilities and endpoints 0 and 1, breaking ties by proximity to 0.5. For each architecture, the highest ROP-VL test AUROC selects the external checkpoint. Ties favour the lower fold. This makes the selected checkpoint's ROP-VL test result conditional on selection. Fold means and standard deviations describe repeated training on the same test patients.

Timkovic DG0 is an external normal-only cohort. A patient is a false positive if any DG0 image crosses the selected validation threshold. The report also separates device groups and patients with only DG0 records.

ROP350 supplies expert masks for external localisation evaluation. Both original source partitions are external to classifier training. The initial evaluation used 40 line and ridge images to reduce computation. The full evaluation checks and processes all 350 images. The primary cohort contains the 300 line, ridge and fiber images. The analysis also reports line and ridge together (200) and fiber separately (100). Retinal detachment is outside the target stages. The evaluation generates masks for the positive logit even when the predicted class is normal.

## Models

The loader resizes RGB to 720 × 720 using area interpolation. It calculates an undecimated B3-spline decomposition on the green channel. The fourth channel is the equal-weight mean of the clipped dark response (levels 2–4) and unsigned coarse response (levels 3–4), each normalised by the field's 99th percentile. A 30-pixel guard limits border artefacts. The full-image map is cached as float16 before cropping.

RGB receives ImageNet normalisation. Training rotates all channels together in multiples of 90 degrees and varies RGB gains independently from 0.9 to 1.1. Both models initialise from the same ImageNet weights and add a zero-initialised fourth filter. The first four blocks are frozen except the stem convolution. Batch-normalisation layers use evaluation mode. Average and maximum pooling feed a 128-unit head with layer normalisation, GELU and dropout 0.2.

Patch MIL evaluates a staggered lattice of up to 85 visible centres with 76 × 67 pixel spacing and 112 × 112 crops. The image logit is a learned bias plus a temperature-scaled log-mean-exp of the strongest min(8, number of patches) logits, with temperature 0.2. Softmax weights describe sensitivity to those logits. A patch score is not a pixel annotation.

Both models minimise binary cross-entropy with logits and positive weight equal to the negative-to-positive training count ratio. AdamW uses backbone and head learning rates of 5e-5 and 3e-4, weight decay 1e-4 and gradient clipping at norm 2. The seed is 42 plus fold. Training runs for at most 40 epochs with patience 10. Batch sizes are 4 global images or 2 MIL bags.

## Localisation and controls

The graph joins patch centres within 80 pixels. A mixed-integer linear programme (MILP) selects one simple path. Start/end constraints, flow balance and increasing node order exclude disconnected paths and cycles. Each visible 28-pixel cell earns its strongest selected patch reward once. The objective penalises selected patches and links, discounting the latter according to wavelet continuity and border alignment. The solver has a two-second time limit. If no incumbent is available, a single patch supplies the fallback.

The pixel renderer uses a joint shortest-path trace through the selected corridor. A single patch can support a local trace. The base mask thresholds a mixture of proximity to the trace and wavelet response at 96/255. The extended method adds a soft bonus to the top-eight MIL patches, allows limited geodesic continuation and can add a corroborating component for a singleton path.

Controls include raw top-eight footprints, thresholded wavelet within those footprints, layer-12 Grad-CAM, and SSplain-0 on both models. Grad-CAM uses either a 96/255 threshold or a 5% field-area cap. SSplain uses a 5% cap. A separate path comparison uses the same renderer and pixel ranking for MILP and greedy endpoint expansion, with either a matched length target or an eight-patch limit. Area caps of 1.5%, 2.5% and 4% are upper bounds. The primary comparison uses 2.5%.

## Statistics

IoU, pixel F1, lesion coverage and field specificity are averaged over images. A complete miss has zero overlap. The analysis uses 200,000 resamples and seed 20261127. ROP-VL pairs patient clusters across models and all folds. Timkovic pairs patients for specificity. ROP350 comparisons use paired images because patient identifiers are unavailable. Classification contrasts are Patch MIL minus Global MobileNet. The localisation contrasts specify their reference in each report.

The statistical report contains percentile 95% intervals, raw and Holm-adjusted p-values, and discordant counts for exact McNemar tests. The ROP350 stream restarts at the study seed. The exploratory extended-versus-greedy analysis restarts again and reports both endpoint-wise and joint multiplicity adjustments. The separate descriptive ablation summaries in the localisation report use 30,000 bootstraps and 100,000 sign flips. Use the statistical report for the manuscript comparisons.
