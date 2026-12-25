# RoadAI Live: Solution design decisions and trade-offs

Dec 20, 2026 · Shobhit

## How to read this doc

RoadAI Live has taken 21 design decisions so far: 17 are decided, 3 are provisional until a named test confirms them, and 1 is open. Every choice gains something and gives something up; this doc makes both sides visible so the system stays realistic, not just buildable.

Each decision follows the same layout:

- **Choice**: what we picked, and its status.
- **Options compared**: each option, what you gain with it, and what you give up.
- **In plain words**: the trade-off in one or two sentences, without jargon.
- **Evidence**: the measurement or fact behind the choice.
- **Revisit if**: the signal that would make us change it.

Status meanings:

| Status | Meaning |
| --- | --- |
| Decided | Backed by evidence or a firm requirement. Change only when new evidence arrives. |
| Provisional | Chosen for the MVP so work can continue. A specific test will confirm or overturn it. |
| Open | Proposed, not yet chosen. |

Numbers come from the project’s own tests: the Galaxy M35 speed check (84 configurations plus a 10-minute sustained run) and the RDD2022 India data preparation. Each figure names its source.

## Decision summary

Five decisions shape the MVP most: phone first (D1), the model runs on the phone (D5), YOLO11n in FP32 at 416 px (D9, D10, D17), human review before action (D3), and RDD2022 India as training data (D13). The least certain is the training data mix (D13, D14).

| # | Decision | Choice | Status | Confidence | Revisit if |
| --- | --- | --- | --- | --- | --- |
| D1 | Scope | Phone MVP first; CCTV and laptops later | Decided | High | The MVP works end to end on the phone |
| D2 | Damage classes | 4 RDD2022 classes: D00, D10, D20, D40 | Decided | High | Users need edge cracks, patches or other types |
| D3 | Acting on detections | Human review before any maintenance action | Decided | High | Measured precision supports a written auto-approval policy |
| D4 | Capture device | Android smartphone | Decided | High | Coverage needs fixed cameras or vehicle-fitted units |
| D5 | Where the model runs | On the phone | Decided | High | The model we need no longer fits on a phone |
| D6 | Reference phone | Samsung Galaxy M35 (mid-range) | Decided | High | Field teams carry weaker phones |
| D7 | Model family | YOLO11n and YOLO26n (Ultralytics, AGPL-3.0) | Decided | Medium | The AGPL licence is unacceptable for the product: switch to YOLOX-Nano |
| D8 | Model size | Nano | Decided | High | Accuracy is too low and the phone has spare speed |
| D9 | Input size | Train at 640 px, run at 416 px | Decided | High | The full app in the car drops below 8 FPS |
| D10 | Number precision | FP32; INT8 failed the accuracy test | Decided | High | INT8 with its sensitive layers kept in FP32 comes within 2 mAP points of FP32 |
| D11 | Phone runtime | ONNX Runtime, CPU, 4 threads | Decided | High | CPU is too slow or too hot: try LiteRT with the GPU |
| D12 | Detection rate | Cap at about 8 frames per second | Open | Medium | Decided in P3, once the camera app exists |
| D13 | Training data | RDD2022 India only, for the baseline | Provisional | Medium | The baseline misses the target road types, or D10 stays too weak |
| D14 | Images without damage | Keep all 4,483 (58% of images) | Provisional | Low | A run with fewer of them gets clearly better recall |
| D15 | Train/test split | Whole blocks of 100 consecutive images | Decided | High | A new dataset version is created |
| D16 | Training compute | Free Colab T4 GPU, checkpoints on Google Drive | Decided | Medium | Disconnections cost more than a day per model |
| D17 | Choosing the model | YOLO11n; pick on classes with 30+ validation boxes | Decided | Medium | One model wins clearly for several rounds |
| D18 | Damage location | Phone GPS records where the phone was, not the defect | Decided | High | Merging duplicate reports fails in practice |
| D19 | Connectivity | Works offline; sync never duplicates | Decided | High | Never expected: core requirement |
| D20 | Evidence kept | Selected frames, not continuous video | Decided | High | Reviewers cannot judge damage from frames alone |
| D21 | Backend stack | FastAPI, PostgreSQL with PostGIS, Streamlit; no Kafka yet | Provisional | Medium | The dashboard outgrows Streamlit, or event volume grows sharply |

## Product scope

The MVP is a phone that finds four kinds of road damage and sends them for human review; everything wider waits until that works.

### D1. Build the phone MVP first; CCTV and laptops later

**Choice:** one device type (Android phone) for the MVP. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Phone only first (chosen)** | One codebase, one camera view, one set of tests. Faster to a working system. | CCTV and laptop users wait. Some design work is redone later. |
| All devices from the start | Wider reach from day one. | Three capture paths, three camera views to train for, and much slower delivery. CCTV needs its own labelled data. |

**In plain words:** doing one thing well beats doing three things badly. A phone in a car sees roads the way the training data does; CCTV does not.

**Evidence:** RDD2022 images come from vehicle-mounted phones, so a phone matches the training data. CCTV views (high, angled, night infrared) would need new labelled data.

**Kept cheap for later:** device-neutral event format (capture source, device type, location method); the recorded-video tool (P1) built as a reusable agent that can later read webcams and CCTV streams.

**Revisit if:** the MVP works end to end on the phone.

### D2. Detect four damage classes: D00, D10, D20, D40

**Choice:** the four RDD2022 classes: longitudinal crack, transverse crack, alligator crack, pothole. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **4 RDD2022 classes (chosen)** | Public labelled data exists. Results compare with published work. | Misses edge cracks, ravelling, patches and rutting. |
| Add more classes now | Closer to what road engineers track. | Each new class needs hundreds to 1,000+ labelled examples that we do not have yet. |
| Single “damage” class | Easiest to train, highest recall. | Loses the difference between a crack and a pothole, which drives priority. |

**In plain words:** we start with the damage types we have data for. New types are added once we have labelled examples, without changing the meaning of existing codes.

**Evidence:** RDD2022 India has 1,555 D00, 68 D10, 2,021 D20 and 3,187 D40 boxes. D10 is very scarce.

**Can data augmentation replace the missing examples?** No. Augmentation changes how existing examples look; it cannot create a damage type that has no real examples. With zero real edge cracks, augmentation gives zero.

| Technique | You gain | You give up |
| --- | --- | --- |
| Standard augmentation (flips, zoom, brightness, mosaic): **on by default in training** | Robustness to lighting, angle and position, at no cost. | Adds no new defects: the model sees the same cracks in disguise. |
| Copy-paste (real defects pasted onto other road photos) | More examples of a rare class that already has some, such as D10. | Pasted defects can look fake; the model may learn the paste marks. Needs outline masks, not just boxes. |
| AI-generated defects (image inpainting) | Variety once real examples exist. | Plausible but wrong images; every one needs checking. Experimental. |
| More real labelled data | Real variety: the only option that adds new information. | Time to collect and label. |

**Rule that keeps scores honest:** augmented and synthetic images go only into training. Validation and test sets stay 100% real photos, and any synthetic data is judged by training with and without it on the same real test set.

**Revisit if:** users need edge cracks, patches or other damage types.

### D3. Human review before any maintenance action

**Choice:** the AI only proposes damage candidates; an authorised reviewer confirms them before any work is requested. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Human review gate (chosen)** | Trust: false alarms never reach repair crews. Clear accountability. | Slower. Reviewer time is a running cost. |
| Automatic work orders | Fastest response, no reviewer cost. | Every false alarm wastes a crew visit and erodes trust. Hard to defend publicly. |

**In plain words:** the model will make mistakes. A person checking each candidate costs time, but a wasted repair visit costs far more.

**Evidence:** ontology rule BR-12. Model confidence is not severity or priority (BR-11).

**Revisit if:** measured precision on real drives supports a written, auditable auto-approval policy for clear cases.

## Device and deployment

The model runs on an ordinary mid-range Android phone, with no network needed during a drive; the cost is a small model and a warm phone.

### D4. Capture with an Android smartphone

**Choice:** a standard Android phone mounted on the windscreen. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Android phone (chosen)** | Cheap, already owned, has camera, GPS, storage and mobile data in one device. Matches the training data’s camera view. | Heats up, drains battery, varies by model. Mounting is less consistent than fitted hardware. |
| Dedicated dashcam or edge box (for example NVIDIA Jetson) | Stable mount, stronger compute, no heat or battery worries. | Cost per vehicle, installation, separate GPS and connectivity. Slower to roll out. |
| iPhone | Strong on-device AI hardware. | Smaller share of field teams’ phones in India; a second app codebase. |

**In plain words:** a phone is good enough and almost free to deploy. Fitted hardware is better, but every vehicle then needs a purchase and an installer.

**Evidence:** the M35 runs the chosen model (YOLO11n, FP32, 416 px) at 15.8 FPS through a 10-minute test, about twice the 8 FPS target.

**Revisit if:** coverage needs fixed cameras or vehicle-fitted units, or phones prove too unreliable in daily use.

### D5. Run the model on the phone, not in the cloud

**Choice:** on-device inference; only detections and selected evidence are uploaded. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **On the phone (chosen)** | Works with no signal. No video upload costs. Less personal data leaves the phone. Instant results. | Limited to small models. Phone heat and battery use (about 18% per hour). |
| Stream video to a server | Any model size, easy updates, phone stays cool. | Needs constant mobile data (roughly 1 GB per hour at 720p, approximate). Fails in poor coverage. Faces and number plates leave the phone. |
| Hybrid: record on phone, analyse on server later | No phone limits on the model. | No live results during the drive. Large uploads afterwards. |

**In plain words:** sending video to the cloud is simpler for the model but expensive and unreliable on Indian roads with patchy signal. Running on the phone means a smaller model, but it always works.

**Evidence:** sustained test: 13.9 FPS at the start, steady 11.2 FPS after 5 minutes; battery 56% to 53% in 10 minutes.

**Revisit if:** the accuracy we need requires a model the phone cannot run at 8 FPS or more.

### D6. Use a mid-range phone, the Galaxy M35, as the reference device

**Choice:** every speed decision is measured on a Samsung Galaxy M35 (Exynos 1380, 4 fast cores). Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Mid-range phone (chosen)** | Results hold for the phones field teams actually carry. | Less headroom than a flagship; some ideas (bigger models) are ruled out. |
| Flagship phone | Much faster; larger models fit. | Results would not hold on typical phones: the app would be too slow in the field. |
| Low-end phone | Works on almost any phone. | Forces a weaker model for everyone. |

**In plain words:** if it runs well on an average phone, it runs well for most users. Testing on a top phone would hide problems until launch.

**Evidence:** an earlier candidate, the Galaxy A34, has only 2 fast cores; the M35 was chosen for its 4 fast cores, vapour-chamber cooling and 6,000 mAh battery.

**Revisit if:** the field teams’ actual phones are weaker than the M35. Then re-run the speed check on one of them.

## Model and runtime

YOLO11n in FP32 at 416 px holds 15.8 FPS on the M35 over 10 minutes and is the most accurate option the phone can run at 8 FPS or more; INT8 failed the accuracy test (D10), and the main open risk is the AGPL licence.

### D7. Use YOLO11n and YOLO26n (Ultralytics)

**Choice:** train both; keep the more accurate one. Decided for the MVP; licence review needed before any commercial release.

| Option | You gain | You give up |
| --- | --- | --- |
| **YOLO11n / YOLO26n (chosen)** | Best accuracy for their size, phone-friendly, one-command export, mature tooling. | **AGPL-3.0 licence:** a closed-source commercial product needs a paid Ultralytics licence or a switch. |
| YOLOX-Nano | Apache-2.0: free for commercial use. Very small. | Lower accuracy (about 26 vs 40 COCO mAP). More export work. |
| Faster R-CNN with ResNet-50 | Strong accuracy on small objects. | About 41 million parameters vs 2.6 million: seconds per frame on a phone. |
| SSD-MobileNet / EfficientDet-Lite | Permissive licence, built for phones. | Lower accuracy; built for TFLite, not our ONNX path. |

**In plain words:** YOLO gives the best speed and accuracy today, but its licence has a price if the product is sold closed-source. YOLOX-Nano is the free fallback, at some cost in accuracy.

**Evidence:** both models run at the same speed on the M35; YOLO26n skips the NMS step on the phone (0.1 ms vs about 3 ms post-processing).

**Revisit if:** the business model needs closed-source distribution and a commercial licence is not acceptable.

### D8. Use the nano model size

**Choice:** “n” (nano) models, about 2.5 million parameters. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Nano (chosen)** | Fits the 8 FPS target at 416 px with room to spare (15.8 FPS sustained). | Lower accuracy than larger sizes, especially on thin cracks. |
| Small | Noticeably better accuracy. | About 3x the compute: roughly 4 FPS on the M35 (estimate), below the floor. |

**In plain words:** a bigger brain would see more, but too slowly. On this phone, the nano model is the largest that keeps up with the road.

**Revisit if:** accuracy is too low and later phone tests show spare speed (for example after the frame-rate cap in D12).

### D9. Train at 640 px, run the model at 416 px

**Choice:** train at 640 px; feed the phone model 416 px images. Decided: a 10-minute test on the M35 held 15.8 FPS.

| Input size | Speed on M35 (FP32, fresh) | You gain | You give up |
| --- | --- | --- | --- |
| 320 px | about 30 FPS | Very fast, cool phone. | Small and distant damage disappears; accuracy not measured. |
| **416 px (chosen)** | 18.3 FPS | The fastest size that keeps most of the accuracy; more accurate than 640 px in INT8 (D10). | About 3 AP50 points below 640 px; alligator cracks lose most (D20 AP50 70.0 to 62.8). |
| 640 px | 7.9 FPS | Sees thin cracks and distant potholes best. | Below the 8 FPS floor once the phone warms up. |

**In plain words:** a sharper picture finds more damage but takes longer to process. In full precision this phone cannot keep up at 640 px, so the model sees a slightly smaller picture.

**Evidence:** on all 786 test images, YOLO11n FP32 scores 43.4 AP50 on D00, D20 and D40 at 416 px against 46.2 at 640 px. In a 10-minute run on the M35, unplugged, it started at 19.0 FPS and held 15.8 FPS from minute 6 (17% slower once warm), with the battery at 28.7 °C and thermal status LIGHT.

**Revisit if:** the full app in the car drops below 8 FPS: try INT8 with its sensitive layers kept in FP32, then 320 px. Retraining at 416 px may win back part of the 3 points.

### D10. Run the model in FP32, not INT8

**Choice:** keep full-precision (FP32) model numbers; INT8 failed its accuracy test. Decided.

| Option (YOLO11n) | AP50 / AP50-95, D00 D20 D40 | Recall at the app’s 0.25 confidence | Speed on M35 (fresh) | You gain | You give up |
| --- | --- | --- | --- | --- | --- |
| **FP32 at 416 px (chosen)** | 43.4 / 18.8 | 40.4% | 18.3 FPS | More accurate and faster than INT8 at 640 px. | A larger file (10.6 MB vs 3.3 MB); about 3 AP50 points below FP32 at 640 px. |
| INT8 at 640 px | 42.2 / 16.9 | 37.7% | 14.1 FPS | Twice as fast as FP32 at the same size; smaller file. | Loses 4.0 AP50 and 2.6 AP50-95 points against FP32, and 7 points of recall. |
| FP32 at 640 px | 46.2 / 19.5 | 44.9% | 7.9 FPS | The most accurate. | Below the 8 FPS floor. |

**In plain words:** INT8 stores the model’s numbers in 8 bits instead of 32. For this model that cost more accuracy than shrinking the picture to 416 px, so the phone keeps full precision and a smaller picture.

**Evidence:** scored on all 786 test images with the phone’s own image preparation (ml/eval/evaluate_onnx.py, 25 Dec 2026). The limit was a loss of at most 2 mAP points. YOLO11n INT8 lost 4.0 AP50 and 2.6 AP50-95 points; YOLO26n INT8 lost 7.6 and 3.4. Scores average D00, D20 and D40 only: D10 has 5 test boxes, and one box found or missed moves its score by 10 points or more. With D10 counted, YOLO11n INT8 appeared to pass.

**Revisit if:** INT8 with its sensitive layers kept in FP32, or quantization-aware training, comes within 2 mAP points of FP32. That would allow 640 px at about 14 FPS.

### D11. Use ONNX Runtime on the CPU with 4 threads

**Choice:** ONNX Runtime, default CPU backend, 4 threads. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **CPU, 4 threads (chosen)** | Fastest and steadiest in our tests. Works on any Android phone. | Leaves the GPU and AI chip idle, so more heat per frame. |
| XNNPACK backend | Same speed. | More slow frames (jitter) with YOLO26n. |
| NNAPI (phone AI chip) | In theory faster and cooler. | In practice 3 to 4x slower in FP32 and no gain in INT8. Deprecated since Android 15. |
| 8 threads | Uses all cores. | 30 to 50% slower: work spills onto slow cores. |
| LiteRT with GPU (fallback) | Uses the phone’s GPU. | A second model format and runtime to maintain. |

**In plain words:** the phone’s “AI chip” sounds faster, but for our model it was slower. Four threads on the fast CPU cores won.

**Evidence:** full matrix of 84 configurations on the M35.

**Revisit if:** the CPU is too slow or too hot in the full app. Try LiteRT with the GPU next.

### D12. Limit detection to about 8 frames per second

**Choice:** not yet made. Proposed for P3 (camera app). Open.

| Option | You gain | You give up |
| --- | --- | --- |
| Analyse every frame | Most chances to see each defect. | Phone runs hot all the time; more battery use. |
| **Cap at about 8 FPS (proposed)** | Cooler phone, longer battery life, steady speed. | Fewer frames for tracking at high speed. |

**In plain words:** at 50 km/h a pothole stays in view for about 1 to 2 seconds. Looking 8 times a second still sees it 8 to 16 times, so analysing more frames mostly adds heat.

**Revisit if:** tracking (P2) needs more frames to link sightings of the same defect reliably.

## Data and training

The baseline trains on 7,706 labelled RDD2022 India images on a free Colab GPU; the data choices are provisional because D10 has only 68 examples and 58% of images contain no damage.

### D13. Train the baseline on RDD2022 India only

**Choice:** India images only for the first model. Provisional.

| Option | You gain | You give up |
| --- | --- | --- |
| **India only (chosen)** | Indian roads, vehicles and lighting. Small download (527 MB of the 13 GB release). | Only 7,706 images; just 68 transverse cracks (D10). |
| India plus other RDD2022 countries | Many more examples, especially for D10. | Roads, markings and cameras look different; can confuse the model on Indian roads. |
| Our own labelled phone footage | Exactly the camera, mount and roads the app will see. | Takes weeks of driving and labelling; only possible once the camera app exists (P3). |

**In plain words:** we start with the closest public data to Indian roads. Later, our own footage is the most valuable data because it is exactly what the app sees.

**Evidence:** box counts: D00 1,555, D10 68, D20 2,021, D40 3,187.

**Revisit if:** the baseline misses the road types RoadAI Live targets, or D10 stays too weak to be useful. First step then: add D10 examples from other countries. Copy-paste augmentation can stretch them further, but cannot replace them (see D2).

### D14. Keep the images that contain no damage

**Choice:** keep all 4,483 images (58%) whose only labels are non-damage (faded lines, manholes, construction joints) or none. Provisional.

| Option | You gain | You give up |
| --- | --- | --- |
| **Keep all (chosen)** | Teaches the model what is *not* damage: fewer false alarms on markings and manholes. | May make the model too cautious (lower recall). Longer training. |
| Keep a share (for example 10 to 25%) | Common practice; balances caution and recall. | More false alarms on look-alikes. |
| Drop them | Fastest training. | Most false alarms. |

**In plain words:** showing the model clean roads makes it less jumpy, but too many clean roads can make it hesitate on real damage.

**Evidence:** none yet. This is the least certain data choice.

**Revisit if:** a second run with fewer background images gets clearly better recall at the same precision.

### D15. Split train, validation and test by blocks of 100 consecutive images

**Choice:** 80/10/10 split of whole blocks, fixed seed, saved lists. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Block split (chosen)** | Honest test scores: near-identical video frames never sit in both training and test. | Scores look lower. Class counts per split are uneven (D10: 6 in validation, 5 in test). |
| Random split | Even class counts; higher-looking scores. | Inflated scores: the model is tested on near-copies of training images. |

**In plain words:** the photos come from driving videos, so neighbouring photos are almost the same. A random split lets the model “see the answers” before the test.

**Revisit if:** a new dataset version is created; the split never changes within a version.

### D16. Train on a free Colab T4 GPU with checkpoints on Google Drive

**Choice:** free Colab, everything important saved to Drive, automatic resume. Decided for P0.

| Option | You gain | You give up |
| --- | --- | --- |
| **Free Colab T4 (chosen)** | No cost; fine for nano models (about 2 to 3 hours each). | Sessions can end without warning; GPU not always available. |
| Paid Colab or Kaggle | Longer, more reliable sessions. | Monthly cost or weekly quotas. |
| Cloud GPU (for example AWS SageMaker) | Reliable, scales, repeatable pipelines. | Cost and setup effort. |
| Own GPU machine | No limits after purchase. | Up-front hardware cost. |

**In plain words:** free GPUs are good enough for small models if work is saved often. The notebook resumes from the last epoch after a disconnection.

**Evidence:** tested resume in three cases (interrupted, finished but unmarked, done). Found and blocked an Ultralytics behaviour that silently restarts a finished run as a new training.

**Revisit if:** disconnections cost more than a day per model, or training moves to larger models and datasets.

### D17. Choose YOLO11n; pick models on classes with enough examples

**Choice:** train YOLO11n and YOLO26n, pick on validation mAP50-95 averaged over classes with at least 30 validation boxes, and report the test score once. YOLO11n is chosen. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Two models, pick on classes with 30+ validation boxes (chosen)** | The choice reflects the damage types with enough examples to measure. | Double the training time (4 to 6 hours); the rarest class (D10) does not sway the choice. |
| Two models, pick on all four classes | The standard Ultralytics score. | D10 has 6 validation boxes, so luck on one box can decide. In the first run this picked YOLO26n. |
| One model | Half the training time. | No way to know if the other would do better on Indian roads. |

**In plain words:** both models run equally fast on the phone, so accuracy decides. An average that includes a class with only 6 examples is partly luck, so the choice uses the classes with enough examples.

**Evidence:** first run, validation mAP50-95 on D00, D20 and D40: YOLO11n 20.2, YOLO26n 20.0, effectively a tie. YOLO26n’s lead over all four classes (18.0 vs 16.1) came from D10 (12.1 vs 3.9, on 6 boxes). On the phone YOLO11n is ahead in every option that meets 8 FPS: at 416 px in FP32 it scores 43.4 AP50 on D00, D20 and D40 against 42.4, and in INT8 YOLO26n loses 7.6 AP50 points against 4.0 (D10).

**Revisit if:** one model wins clearly for several rounds; then train only that one.

## Location, data platform and operations

The system records where the phone was, keeps working without signal, and stores chosen frames rather than video; this keeps it cheap and private at the cost of precise defect coordinates and full video context.

### D18. Treat phone GPS as where the phone was, not where the defect is

**Choice:** store the GPS fix, its accuracy and the time gap to each frame; never present it as the defect’s exact position. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Phone position, labelled honestly (chosen)** | Simple, uses existing hardware, never overstates accuracy. | Defects are placed several metres off (the camera looks ahead); merging repeat reports of the same pothole is harder. |
| Compute the defect’s position from camera geometry | Closer to the real spot. | Needs camera calibration, mount height and heading per vehicle. A later phase. |
| Survey-grade GPS receiver | Centimetre-level position. | Expensive add-on hardware per vehicle. |

**In plain words:** the phone knows where the car is, not exactly where the pothole is. We say so in the data, so nobody sends a crew to the wrong spot believing it is exact.

**Evidence:** ontology rules BR-09 and BR-10; typical phone GPS error is a few metres in open sky (approximate) and worse near tall buildings.

**Revisit if:** merging duplicate reports fails in practice. Then prioritise the camera-geometry method.

### D19. Work offline first; sync without duplicates

**Choice:** every event is saved on the phone first, then uploaded when there is signal; repeated uploads never create duplicates. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Offline-first, idempotent sync (chosen)** | No lost inspections in poor coverage; no duplicate records from retries. | More engineering: local database, upload queue, retries, unique IDs. |
| Online only | Simpler app and server. | Data lost wherever signal drops, which is common on rural roads. |

**In plain words:** the phone keeps a notebook of everything it finds and hands it over when it can. Each entry has a unique number, so handing it over twice does no harm.

**Evidence:** ontology §12 and rules BR-13, BR-14.

**Revisit if:** never expected; this is a core requirement.

### D20. Keep selected frames as evidence, not continuous video

**Choice:** save the frames where damage was detected (and small context), not the whole drive. Decided.

| Option | You gain | You give up |
| --- | --- | --- |
| **Selected frames (chosen)** | Low storage and upload cost. Far less personal data (faces, number plates). | Reviewers see snapshots, not the full approach to the defect. |
| Continuous video | Full context for reviewers and future training. | Large storage and upload costs; serious privacy load. |
| No images | Cheapest, most private. | Reviewers cannot verify anything. |

**In plain words:** we keep the photos that matter, not hours of footage. That is cheaper and protects bystanders, but reviewers get less context.

**Evidence:** ontology principle 10 (privacy and data minimisation) and BR-20. Faces and plates still need blurring before evidence is shared widely.

**Revisit if:** reviewers cannot judge damage from frames alone. Then keep short clips around each detection.

### D21. Backend: FastAPI, PostgreSQL with PostGIS, Streamlit; no Kafka yet

**Choice:** a simple, single-database backend with a quick dashboard. Provisional (planned, not yet built).

| Option | You gain | You give up |
| --- | --- | --- |
| **FastAPI + PostgreSQL/PostGIS + object storage + Streamlit (chosen)** | Fast to build, one database with map queries, few moving parts. | Streamlit is limited for a polished public dashboard; one database must scale. |
| Event streaming (Kafka) and microservices from day one | Handles very large fleets. | Much more to build and run before there is any load to justify it. |
| Managed low-code platform | Fastest first version. | Hard to meet the provenance and audit rules; vendor lock-in. |

**In plain words:** build the simplest backend that meets the rules now, and add heavy machinery only when traffic proves it is needed.

**Evidence:** ontology §20 implementation mapping.

**Revisit if:** the dashboard outgrows Streamlit, or event volume grows sharply with a multi-vehicle fleet.

## Open questions and the evidence that settles them

Six questions are still open; three are answered by work already planned (the next training run, the camera app), and three need a decision from the project owner.

| Question | Affects | What settles it | When |
| --- | --- | --- | --- |
| Is India-only data enough, and how many no-damage images should stay? | D13, D14 | Baseline per-class results, then one run with fewer no-damage images | Next training run |
| Does the full app hold 8 FPS in a hot car? | D9, D12 | 15-minute in-car test with camera, preview, tracking and GPS running | P3 (camera app) |
| Should detection be capped at about 8 FPS? | D12 | Tracking quality at 8 FPS vs every frame | P2 to P3 |
| Which roads will RoadAI Live mainly inspect: city, rural, highway? | D2, D13 | Project owner’s decision | Now: it decides what extra data to collect |
| Will the product be sold closed-source? | D7 | Business model decision; then Ultralytics licence or switch to YOLOX-Nano | Before any paid deployment |
| What phones do field teams actually carry? | D6 | Short survey of the pilot team’s phones | Before the field pilot |

## Biggest risks

The risk most likely to sink the MVP is not speed, which is measured and adequate, but accuracy on real Indian roads: too many false alarms would bury reviewers and erode trust.

| Risk | What happens | Mitigation | Early warning sign |
| --- | --- | --- | --- |
| Too many false alarms on real drives | Reviewers drown in bad candidates and stop trusting the app. | Human review gate (D3); tune the confidence threshold for precision; collect and label the app’s own mistakes. | Reviewer rejection rate rising week on week |
| Transverse cracks (D10) barely detected | One damage type is effectively missing. | Tell users D10 is weak; add D10 examples from other RDD2022 countries. | D10 recall far below the other classes in the first test results |
| Phone overheats in summer | Speed falls below 8 FPS; Android may throttle or stop the app. | Frame-rate cap (D12); smaller input or mixed-precision INT8 (D9); avoid charging while running; shade the mount. | FPS falling after 10+ minutes in the car; thermal status above LIGHT |
| AGPL licence blocks a commercial launch | Must pay for a licence or retrain on another model late in the project. | Decide the business model early (D7); YOLOX-Nano kept as a tested fallback. | A commercial pilot is planned without a licence decision |
| GPS error places defects wrongly | Duplicate records; crews sent to the wrong spot. | Store accuracy with every fix (D18); merge rules use time, place and images; camera-geometry location later. | Many near-duplicate candidates on the same stretch |
| Personal data in evidence frames | Faces and number plates stored or shared. | Selected frames only (D20); blur before wide sharing; retention limits. | Evidence requested by people outside the review team |
| Model does worse on other phones, mounts, night or rain | Accuracy drops outside test conditions. | Benchmark on the team’s phones (D6); label own footage by condition; report results per condition. | Scores on own footage well below the RDD2022 test score |
| Dataset licence unclear | Commercial use of RDD2022-trained models may be restricted. | Check the RDD2022 licence and citation terms on the figshare page before commercial use. | Not yet checked |
