# Detecting what's missing: how should a safety camera decide a worker has no helmet?

![The direct system tracking workers on a real factory clip](figures/ppe_demo.gif)

*The direct system with ByteTrack tracking on a real factory clip. Every worker here wears a helmet, so no alarm should fire.*

**In short:** I trained two YOLO26 systems that differ only in whether they learn what a missing helmet looks like. On their own data they are equally accurate, but they fail in opposite ways: under motion blur one goes quiet, and on distant workers or hidden heads the other raises false alarms. Exported to TensorRT FP16, the pipeline runs 11× faster with no loss in accuracy.

I made this project entirely for my own learning, to get used to the tools behind real vision systems. I wanted to practise building a vision system the way a production team would, and to measure it carefully enough that I could defend every number.

I picked construction-site safety (helmet detection), because the standard demo of it is easy to build and easy to fool yourself with. Most PPE repositories fine-tune YOLO on a `no_helmet` class, report one mAP number and show a GIF. I wanted to ask a question instead.

## The question

There are two ways to make a detector say *"this worker is not wearing a helmet"*:

| | What the model learns | When it raises an alarm |
|---|---|---|
| **Direct** | person, helmet, **no_helmet** | it sees a `no_helmet` box on the worker |
| **Compositional** | person, helmet | it sees **no** helmet in the top third of the worker |

Both use the same images, splits, model (YOLO26n) and training settings. The only difference is whether the model is taught what *absence* looks like. I compared them where it matters for a site manager: **per worker** (compliant / violation / head not visible), not per box.

## What I did

1. **Audited the data before training** (Construction-PPE + SH17):
   - checked label sanity and class IDs;
   - measured object size *as the model sees it* (more than half of the helmets are under 32×32 px at 640 px input);
   - searched for duplicate images with perceptual hashing.

   I found the same camera scene with different workers in both train and val, so I re-split both datasets **by scene group**.
2. **Turned box labels into worker-level ground truth.** SH17 has no `no_helmet` class, so I derived "bare head" from the overlap of head and helmet boxes. I let a histogram choose the overlap rule, then froze it.

   On the way, I found that SH17 is mostly manufacturing scenes where helmets aren't required: 94% of its workers are bare-headed. There, a bare head is a visual fact, not a violation.

3. **Tested the evaluator before trusting it.** I fed the ground-truth boxes in as if they were perfect predictions:
   - direct scored a perfect 1.0;
   - compositional also scored 1.0 on known workers, but **alarmed on 100% of workers whose head wasn't visible**. That weakness is built into its rule; a perfect detector can't fix it.
4. **Ran the experiments:**
   - 3 seeds per setting, thresholds tuned on validation only;
   - paired bootstrap confidence intervals over test images;
   - a difference counts only if its interval excludes zero.
5. **Took it toward deployment:**
   - exported to ONNX, OpenVINO (FP32 and INT8) and TensorRT FP16, and checked worker-level accuracy after every export;
   - built a video pipeline with ByteTrack tracking and a persistence filter against alarm flicker.
6. **Put the whole study into MLflow** (notebook 07): experiment tracking, a model registry and live monitoring of the video pipeline.

## What I found

**1. On the dataset they were trained on, the two are equally accurate.** Violation F1 is 0.83 (direct) vs 0.81 (compositional); the difference is not significant.

**2. They differ in how they fail.**
- **Compositional raises far more false alarms on workers whose head is not visible:** 0.67 vs 0.23 on SH17 (393 such workers), and 2–6× higher in every train/test setting.
- **It also alarms on detections that are not workers** (about 2× more).
- In exchange, it **keeps violation recall somewhat better on a new dataset.** Trained on Construction-PPE and tested on SH17, its recall dropped 0.18 vs 0.25 for direct. The interval only just excludes zero, and the other direction showed the same tendency without significance, so I count this as a modest tendency.

**3. Under bad camera conditions, they fail in opposite directions.** I predicted this before running the stress test.

![Stress test](figures/stress_degradation_curves.png)

- **Motion blur:** direct **goes quiet**. Recall falls from 0.76 to 0.29 while its precision *rises*.
- **Distance (workers far away):** compositional **gets noisy**. Precision falls from 0.91 to 0.59, while direct stays at 0.86.
- **H.264 compression** barely matters at realistic streaming quality. Very low light breaks both.

The lesson I'll keep: **a system that has gone quiet looks great on precision.** You can't judge an alarm system on precision alone, and in deployment, a sudden change in the alarm rate is an early warning that the camera image has degraded.

**4. Speed.** Accuracy is measured per worker after export; latency is per frame, batch 1.

![Speed vs accuracy](figures/speed_vs_accuracy.png)

| Format | Latency p50 | Speed-up | Violation F1 |
|---|---|---|---|
| PyTorch (CPU) | 56.7 ms | 1.0× | 0.829 |
| ONNX / OpenVINO FP32 (CPU) | ~45 ms | 1.25× | 0.829 |
| OpenVINO INT8 (CPU) | 37.6 ms | 1.5× | 0.821 |
| TensorRT FP16 (T4 GPU) | **5.0 ms** | **11.4×** | **0.829** |

TensorRT FP16 gave an 11× speed-up with no loss in accuracy. INT8 was faster on CPU, but it cost precision (0.910 → 0.891): quantizing made the system slightly noisier.

**5. Video.** I ran both systems on a real 4K, 50 FPS factory clip in which every visible worker wears a helmet, so any alarm is a false one.

![Video stills](figures/video_stills.png)

- **Direct:** 33 raw alarm switches per minute, and **0** after the persistence filter.
- **Compositional:** 246 → **40** per minute. The filter removed most of the flicker, but compositional still raised false alarms on a clip without a single violation.
- **The bottleneck was writing the annotated 4K video** (60 ms per frame), not the model (16 ms for detection + tracking on a T4).

**6. MLflow: tracking, registry and live monitoring.** Notebook 07 puts every run of the study into one MLflow store (SQLite backend, so the Model Registry works):

| Experiment | Runs | What each run holds |
|---|---|---|
| `ppe-training` | 12 | training parameters, per-epoch curves, test AP, worker-level F1 / recall / false-alarm rate on both test sets, the alarm threshold chosen on val, plots and `best.pt` |
| `ppe-stress-test` | 109 | one parent run per model with a nested child run per condition and level |
| `ppe-deployment` | 7 | one run per export format: latency p50/p95, FPS and worker-level F1 |
| `ppe-video-monitoring` | 2 | the video pipeline logging live, once per second of video |
| `ppe-live-training` | 1 | a short training run logged by Ultralytics' own MLflow callback |

The 12 training runs, the stress test and the speed benchmark ran before I added MLflow, so they are back-filled from the saved outputs of notebooks 03–06 (same files, same numbers) and tagged `source = backfilled`. The video-monitoring and live-training runs logged to MLflow as they ran.

![Training curves read back from MLflow](figures/mlflow_training_curves.png)

- **Queries instead of CSV files.** The H1/H2 comparison (12 models × 2 test sets) now comes out of one `mlflow.search_runs` call, filtered with a SQL-like string.
- **Model Registry.** The alarm rule and its threshold live in code, so a weights file alone is not a deployable model. I wrapped weights + rule + threshold in an MLflow pyfunc model and registered both formulations: `ppe-helmet-alarm-direct` as `@champion` (threshold 0.05) and `ppe-helmet-alarm-compositional` as `@challenger` (threshold 0.10). The champion loads back from `models:/ppe-helmet-alarm-direct@champion` and returns one row per worker with its alarm decision.
- **Live monitoring.** The video pipeline calls a hook once per second, and the hook logs the raw alarm rate, confirmed alarms, workers in view and pipeline FPS. From the middle of the clip I degraded the frames with motion blur (16 px at 640-px input), and a drift rule watched for the alarm rate rising above normal.

![Live monitoring logged to MLflow](figures/mlflow_monitoring.png)

The monitor raised **no alert**, and that is the interesting result. Compositional's false-alarm rate on this all-helmet clip **fell** from 0.19 to 0.02 after the blur started, reaching zero from second 10. That fits finding 3: a degraded image makes a system go quiet. Most likely the detector stopped finding the workers at all. (The "workers in view" series is logged in the store; I haven't checked it yet.) A monitor that only watches for *more* alarms can't see a camera that has gone quiet. The rule needs to watch for drops too, and the workers-in-view count is the more direct signal.

To browse the store yourself, download `mlflow_store.zip` from the notebook 07 output and run:

```bash
pip install mlflow==3.18.1
python scripts/mlflow_relocate.py mlflow   # rewrites the absolute Kaggle paths once
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```

## What went wrong along the way

- **I made two analysis mistakes and corrected them in the open:**
  - one per-image count was summed over seeds, which made it 3× too large;
  - the chosen thresholds sat on the floor of my search grid.

  Neither changed the conclusions.
- **My first SH17 training runs took 8.5 hours each.** Profiling showed the GPU sitting idle while the CPU decoded 17.7-megapixel photos four times per sample (mosaic augmentation) in every epoch. Caching the resized images brought a run down to about 1.1 hours, with identical inputs to the model.

## Limitations

- **The Construction-PPE test set has only 200 images.** Some questions (e.g. false alarms on workers whose head isn't visible) needed SH17 to be answered at all.
- **Construction-PPE mixes real and generated images.**
- **SH17 helmet detection is weak** (AP50 ≈ 0.65), because it has few helmet examples.
- **SH17 models trained for 50 epochs**, and their validation scores were still rising slightly at the end.
- **Some things I didn't do:** a test of higher input resolution (960 px), a hand-labelled event-level video evaluation, and a benchmark on my own laptop CPU.

## Repository

```
ppe_study.py     shared code: splits, label conversion, worker-level evaluation, stress tests, video pipeline
notebooks/       00 setup · 01 data audit · 02 splits · 03 H1 · 04a/04b H2 · 05 stress test · 06 speed + video · 07 MLflow
scripts/         run_video.py: run the alarm pipeline on any video · mlflow_relocate.py: open the MLflow store on another computer
weights/         direct and compositional models (Construction-PPE, seed 0)
figures/         figures used above
```

All notebooks ran on Kaggle (Tesla T4), and each one is public there with its outputs:

| Notebook | Kaggle |
|---|---|
| 00 · Setup and first inference | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-00-setup-and-first-inference) |
| 01 · Data audit | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-01-data-audit) |
| 02 · Splits and first training | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-02-splits-and-first-training) |
| 03 · Direct vs compositional (H1) | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-03-direct-vs-compositional-h1) |
| 04a · Train on SH17 | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-04a-train-on-sh17) |
| 04b · Cross-dataset transfer (H2) | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-04b-cross-dataset-transfer-h2) |
| 05 · Stress test (H4) | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-05-stress-test-h4) |
| 06 · Speed and video | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-06-speed-and-video) |
| 07 · MLflow tracking, registry and monitoring | [open](https://www.kaggle.com/code/ahmedanan17/ppe-study-07-mlflow-tracking) |

The notebooks load `ppe_study.py` from a Kaggle dataset ([study code](https://www.kaggle.com/datasets/ahmedanan17/ppe-study-code)), and notebook 06 uses the [factory test clip](https://www.kaggle.com/datasets/ahmedanan17/site-video).

To run the video pipeline yourself:

```bash
pip install -r requirements.txt
python scripts/run_video.py --video your_clip.mp4 --formulation direct --out annotated.mp4
```

## Credits

- **Datasets:**
  - [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) by Ultralytics (CC BY 4.0)
  - [SH17](https://github.com/ahmadmughees/SH17dataset) by H. M. Ahmad and A. Rahimi (CC BY-NC-SA 4.0)
- **Model and tracking:** [Ultralytics YOLO26](https://docs.ultralytics.com) with ByteTrack.
- **Video:** [Usman AbdulrasheedGambo on Pexels](https://www.pexels.com/video/industrial-factory-workers-operating-machinery-32243444/).
- **License:** AGPL-3.0, following Ultralytics.
