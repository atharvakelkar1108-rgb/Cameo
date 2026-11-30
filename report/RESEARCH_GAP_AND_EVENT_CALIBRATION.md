# Research review and implemented software novelty

**Review date:** 30 November 2026  
**Scope:** event-triggered camera/VLM software, resource-aware video inference,
and openly documented camera-review systems. This is a targeted comparison,
not a systematic literature review.

## Executive finding

Event-triggered video analysis, adaptive frame selection, local camera AI, and
VLM-generated camera summaries are established directions. CAMEO should not
claim to be the first event-driven VLM camera system, the first adaptive frame
selector, or the first local camera summarizer.

The narrower project-level gap was that CAMEO's live gate started from a
fixed threshold and adapted it heuristically from caption-word overlap, while
its annotated benchmark measured event coverage only after a policy was
chosen. There was no built-in, model-free workflow to select an initial gate
threshold against an explicit event-recall/call-rate target and check that
choice on different clips.

The software now includes that workflow: an offline threshold sweep reuses
CAMEO's production `VideoSession`, reports a recall-versus-inference-rate
Pareto frontier, selects an operating point under user-specified constraints,
and optionally evaluates the selected point and the default threshold on a
disjoint held-out manifest. A workspace control applies the selected threshold
to later live or uploaded-video sessions. This is a reproducible engineering
and evaluation contribution, not a new VLM or a claim that threshold tuning is
itself novel.

## Related systems and what they establish

| Source | Relevant capability | Boundary relative to CAMEO |
|---|---|---|
| [Frigate NVR](https://github.com/blakeblackshear/frigate) and its [GenAI configuration](https://github.com/blakeblackshear/frigate/blob/dev/docs/docs/configuration/genai/config.md) | Open-source local NVR; uses low-overhead motion to reduce object-detection work. GenAI providers can produce descriptions and review summaries. Its docs explicitly warn that CPU-only GenAI can have impractical latency. | A mature camera/NVR system with provider integrations and event review, not a benchmark of a 256M local VLM on a 1 GB Pi or a labeled threshold-calibration workflow. Its objectives and supported hardware differ. |
| [Home Assistant LLM Vision](https://github.com/valentinfrlch/ha-llmvision) | An open integration that analyzes images, videos, live camera feeds, and Frigate events; supports multiple hosted and local-compatible providers and an event timeline. | A broad home-automation integration. Its public README does not present CAMEO's constrained-device model-compression comparison or a held-out, event-recall-constrained threshold selection procedure. |
| Li et al., [MemoVAD](https://arxiv.org/abs/2606.07669), IJCAI 2026 | Edge-cloud video anomaly detection with an uncertainty-aware gate and dynamic semantic memory; queries a cloud VLM for uncertain or novel clips. | Strong evidence that uncertainty-aware selective VLM use is already researched. It is an edge-cloud, trained anomaly-detection framework, rather than a tiny fully local captioning pipeline with an operator-calibrated fixed initial gate. |
| Huang et al., [GHR-VLM](https://arxiv.org/abs/2607.13569), SEC 2026 | Segments passenger clips with a lightweight edge monitor, then sends grounded evidence to a backend VLM; evaluated on real transit video. | Shows that edge-triggered clip selection for VLM analysis is not a new concept. Its transit domain and edge-cloud reasoning pipeline differ from CAMEO's general scene descriptions and local Pi deployment. |
| Zou et al., [A.I.R.](https://arxiv.org/abs/2510.04428), ICLR 2026 | Training-free, iterative, question-conditioned frame selection for VideoQA to reduce expensive VLM frame processing. | Adaptive VLM frame selection already exists. It is a question-answering selection method, not a continuous-camera threshold calibration procedure under annotated event-recall and calls/minute constraints. |
| Zou et al., [VideoBrain](https://arxiv.org/abs/2602.04094) | Learned adaptive frame acquisition for long-video understanding; reports accuracy gains while using fewer frames. | Demonstrates learned sampling and cost/quality tradeoffs. It is a learned long-video QA approach, not the small, interpretable gate used on the Raspberry Pi 3-class target. |

These comparisons support a deliberately narrow gap. They do not prove that no
other paper or project has ever calibrated a trigger threshold; a broader
systematic review would be needed for such a claim.

## Codebase gap analysis

Before this addition:

- [`VideoSession`](../utils/video_pipeline.py) already combined frame-change
  value, presence events, optional audio RMS, an energy budget, recovery
  buffering, and caption-feedback threshold updates.
- [`video_pipeline_benchmark.py`](../scripts/video_pipeline_benchmark.py)
  already compared adaptive and frame-by-frame inference on annotated clips.
- The project did not sweep the initial threshold, report its event-recall
  versus estimated-call-rate tradeoff, choose a threshold under a stated
  operating constraint, or isolate that choice from held-out evaluation.

Therefore the gap is **not** “CAMEO has event detection while other systems do
not.” It is: **CAMEO needed a reproducible way to tune and evaluate the initial
operating point of its own resource-constrained event gate.**

## Implemented novelty: annotated event-gate calibration

[`scripts/calibrate_event_gate.py`](../scripts/calibrate_event_gate.py):

1. Reads the existing local video-manifest format and requires an exhaustive
   event-timestamp list for each clip.
2. Replays the production gate across a configurable sweep of supported initial
   thresholds. It does not load or call a VLM.
3. Matches inference timestamps to annotated event times one-to-one within the
   configured tolerance.
4. Reports event precision/recall/F1, missed events, false-positive
   inferences/minute, estimated VLM calls/minute, invocation reduction, and
   host-measured gate CPU time.
5. Reports the Pareto frontier and can choose the lowest-call threshold meeting
   a minimum recall, optionally subject to a maximum calls/minute budget.
6. Accepts a separate held-out manifest. Calibration and holdout are checked
   for shared explicit clip IDs or image paths and must use the same event
   matching tolerance. On holdout, the selected value is compared with CAMEO's
   default threshold of 1.0; holdout results do not select the value.
7. Adds a **Video event sensitivity** control to the AI Workspace and validates
   the configured value at the video-session API boundary.

Example:

```powershell
python scripts/calibrate_event_gate.py .\data\calibration_manifest.json `
  --test-manifest .\data\holdout_manifest.json `
  --min-event-recall 0.90 `
  --max-vlm-calls-per-minute 4 `
  --output .\results\event_gate_calibration.json
```

The selected threshold is an **initial** setting. CAMEO's existing caption
feedback can still adjust it during production sessions.

## What to measure for the semester review

Use clips disjoint by video (and preferably by recording session/camera scene),
not randomly split frames from the same recording. Annotate event times and
include explicit no-event clips; ensure the labels are exhaustive for the
claimed scope.

Report, for the default threshold and calibrated threshold on the held-out
clips:

- annotated event recall and missed-event rate at the stated timestamp
  tolerance;
- false-positive inference calls per observed minute and estimated VLM
  calls/minute;
- VLM invocation reduction relative to the sampled frames;
- gate-only CPU milliseconds per frame on the named machine;
- separately, caption quality and actual model latency from
  [`video_pipeline_benchmark.py`](../scripts/video_pipeline_benchmark.py).

Do not treat the tool's estimated call count as measured VLM energy or actual
inference time. Its gate CPU timing excludes image-file decoding, browser work,
and VLM inference. Calls/minute uses the first-to-last supplied frame timestamps
because the manifest does not require full video duration. Temporal event
coverage does not prove that a generated caption is semantically correct.
Caption-feedback adaptation is inactive during the offline fixed-threshold
sweep, but active in live use.

If no threshold satisfies both constraints, the report returns no
recommendation; it does not silently weaken the recall target. If calibration
and test clips are unavailable, present the sweep as an in-sample demonstration,
not evidence of generalization.

## Safe claim for a project presentation

> CAMEO adds a model-free operating-point calibration workflow for its
> event-triggered edge-video gate. It selects an initial visual threshold from
> annotated calibration clips under an explicit event-recall and inference
> budget, then supports comparison against the default on separate held-out
> clips. The gate continues to use lightweight visual/presence/audio
> heuristics; the workflow does not claim semantic event detection or prove
> caption correctness.

Avoid claims that CAMEO is the first event-driven VLM system, that threshold
calibration is a new algorithm, that BLEU/event recall guarantees per-scene
accuracy, or that Pi performance is real-time. Report the actual Pi latency
and the hardware conditions when measured.

## Sources

Sources were checked on 30 November 2026. Project descriptions above are
summaries of their own README/docs or paper abstracts.

1. Frigate project README (MIT; motion-gated local object detection):
   <https://github.com/blakeblackshear/frigate>
2. Frigate, “Configuring Generative AI”:
   <https://github.com/blakeblackshear/frigate/blob/dev/docs/docs/configuration/genai/config.md>
3. Frigate, “Review Summaries”:
   <https://github.com/blakeblackshear/frigate/blob/dev/docs/docs/configuration/genai/review_summaries.md>
4. Home Assistant LLM Vision README (Apache-2.0):
   <https://github.com/valentinfrlch/ha-llmvision>
5. Li et al., “MemoVAD: Resource-Efficient Video Anomaly Detection via
   Dynamic Semantic Memory in Edge Computing Scenarios,” arXiv:2606.07669,
   accepted IJCAI 2026:
   <https://arxiv.org/abs/2606.07669>
6. Huang et al., “GHR-VLM: Making Zero-Shot Transit Video Analytics
   Realizable with Grounded Hybrid Reasoning,” arXiv:2607.13569, accepted
   IEEE/ACM SEC 2026:
   <https://arxiv.org/abs/2607.13569>
7. Zou et al., “A.I.R.: Enabling Adaptive, Iterative, and Reasoning-based
   Frame Selection For Video Question Answering,” arXiv:2510.04428, ICLR 2026:
   <https://arxiv.org/abs/2510.04428>
8. Zou et al., “VideoBrain: Learning Adaptive Frame Sampling for Long Video
   Understanding,” arXiv:2602.04094:
   <https://arxiv.org/abs/2602.04094>
