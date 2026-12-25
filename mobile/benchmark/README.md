# On-device speed check (Galaxy M35)

Step 1 of the RoadAI Live build. Before training anything, measure how fast small detectors run on the
target phone, so the training resolution and model size are chosen from real numbers.

COCO-pretrained weights are enough here: speed depends on the architecture and input size, not on what the
model learned. The RDD2022 model will have 4 classes instead of 80, which slightly *reduces* post-processing time.

| What | Where |
|------|-------|
| Export + verify script (Mac) | [`ml/speed_check/export_models.py`](../../ml/speed_check/export_models.py) |
| Android benchmark app | this folder (`mobile/benchmark/`) |
| Results on the phone | `/sdcard/Android/data/com.roadai.live.benchmark/files/results/` |

## Models tested

| Model | Why | Output | License |
|-------|-----|--------|---------|
| **YOLO11n** | The baseline we plan to train | `[1, 84, A]`, needs NMS on the phone | AGPL-3.0 |
| **YOLO26n** | Newer, lighter, NMS-free head | `[1, 1000, 6]`, no NMS needed | AGPL-3.0 |

Each comes at **320 / 416 / 640 px** and in **FP32 / INT8**, giving 12 files. (YOLOX-Nano, the Apache-2.0
fallback, is only worth adding if the AGPL license becomes a problem.)

---

## 1. Export the models (Mac, ~2 min)

From the repo root:

```bash
python3 -m venv ml/.venv                                  # first time only
ml/.venv/bin/pip install -r ml/speed_check/requirements.txt
ml/.venv/bin/python ml/speed_check/export_models.py
```

This writes the `.onnx` files, `manifest.json` (checksums and versions) and two test images into
`mobile/benchmark/app/src/main/assets/`. Every row in the final table should say `OK`. The `Mac ms` column is
only a sanity check on your laptop, not the phone result.

> The INT8 files are calibrated on the sample images only. That is fine for **speed**. For the trained
> RDD2022 model, re-export with `--calib-dir <folder of real road images>`.

## 2. Install Android Studio (Mac, one time)

1. Install **Android Studio** from developer.android.com/studio and finish the setup wizard (it installs the Android SDK).
2. **File → Open** → choose `road-ai-live/mobile/benchmark`. Wait for the Gradle sync to finish.
3. **Build → Select Build Variant** → set `app` to **release**.
   Debug builds run the Kotlin pre/post-processing much slower and would distort the numbers.
   (The release build is signed with the local debug key: fine for testing, not for distribution.)

**Without Android Studio (command line).** This Mac builds the app with JDK 17 from Homebrew and the Android
SDK in `~/Library/Android/sdk` (build-tools 35, platform 36, platform-tools), set in `local.properties`. Git
ignores that file. To rebuild after new models are exported, from this folder:

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
./gradlew assembleRelease     # -> app/build/outputs/apk/release/app-release.apk
```

On a new Mac, create `local.properties` with `sdk.dir=/Users/<you>/Library/Android/sdk` first. Install the SDK
with Google's command-line tools (`sdkmanager --licenses`, then `sdkmanager "build-tools;35.0.0"
"platforms;android-36" "platform-tools"`).

## 3. Prepare the Galaxy M35

1. **Settings → About phone → Software information**: note the One UI and Android versions.
2. Tap **Build number** 7 times, then **Settings → Developer options → USB debugging: on**.
3. Connect by USB, accept the "Allow USB debugging" prompt, then check `adb devices` on the Mac lists it.
4. For fair numbers:
   - **Power saving: off**. After installing, set **Apps → RoadAI Benchmark → Battery → Unrestricted**.
   - **Unplug the charger** during runs (charging adds heat). Start with the battery at ≥ 60%.
   - Close other apps. Start with the phone at room temperature, not straight out of a pocket or the sun.

## 4. Install and run

Press **Run ▶** in Android Studio (release variant), or from this folder:

```bash
./gradlew installRelease
```

**Shortcut:** if `app/build/outputs/apk/release/app-release.apk` already exists, you don't need Android Studio
to install it. With the phone connected:

```bash
adb install -r mobile/benchmark/app/build/outputs/apk/release/app-release.apk
```

Then run the tests in this order:

| # | Button | Time | What it tells you |
|---|--------|------|-------------------|
| 1 | **Quick** | ~5–10 min | All 12 models on CPU, 4 threads: the first overview |
| 2 | **Full matrix** | ~45–60 min | CPU vs XNNPACK, 2/4/8 threads, plus NNAPI at the end |
| 3 | **Sustained**, on the best config from #2 | 10 min | How much it slows down as the phone heats up |
| 4 | **Sustained** in the car, mounted on the windscreen | 15 min | Real-world heat (sun, mount, no airflow) |

You can watch the log live on the Mac with `adb logcat -s RoadAIBench`.

If the app crashes during the NNAPI rows, the CPU/XNNPACK rows are already saved. Re-run with
"Include NNAPI" unticked.

## 5. Pull the results to the Mac

```bash
adb pull /sdcard/Android/data/com.roadai.live.benchmark/files/results mobile/benchmark/
```

This creates or updates `mobile/benchmark/results/`. (Pulling into `.../results/` itself would nest a second
`results/` folder inside it.)

## 6. Read the results

Key CSV columns (one row per model × backend × threads):

| Column | Meaning |
|--------|---------|
| `infer_p50_ms` / `infer_p95_ms` | Model time only (median / slow frames) |
| `pre_p50_ms` | Letterbox resize + RGB→float conversion in Kotlin |
| `post_p50_ms` | Copying the output + threshold + NMS (near 0 for YOLO26n) |
| `total_p50_ms`, `fps_p50` | Everything per frame: **the number that decides the choice** |
| `battery_temp_*`, `thermal_end` | Heat context. Compare rows only at similar temperatures |
| `dets_per_frame` | Sanity check: FP32 and INT8 of the same model should be similar |

How to decide (from the plan we agreed):

1. A pothole stays in view for about 1–2 s at 50 km/h, so **≥ 5 FPS sustained** gives tracking 5–10 sightings of it.
2. Pick the **largest input size** that still gives ≥ 5–8 FPS in the **sustained** test (not just the quick test).
   Bigger inputs see small cracks and distant potholes better.
3. Prefer INT8 if its `dets_per_frame` stays close to FP32.
4. If nothing reaches 5 FPS even at 320 px INT8, the fallback is LiteRT with the Mali GPU delegate. Talk it through before switching.

Bring the `results/` CSVs back to this project; the chosen input size becomes the training `imgsz` for the
RDD2022 baseline.

## What this does *not* measure (yet)

- Camera capture and YUV→RGB conversion (that arrives with CameraX in phase P3).
- GPS, tracking, storage and sync running at the same time.
- Accuracy on road damage. That comes from training on RDD2022 (P0).

Expect the real app to be somewhat slower than these numbers, so leave headroom.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "No models found" in the app | Run step 1, then rebuild the app (the models are packed into the APK) |
| `adb devices` shows `unauthorized` | Unlock the phone and accept the USB-debugging prompt |
| Gradle sync fails on JDK | Android Studio → Settings → Build Tools → Gradle → Gradle JDK: use the bundled JDK (17 or newer) |
| Android Studio offers to upgrade AGP | Optional. The project uses AGP 8.13 / Gradle 8.14 on purpose (stable); upgrading is fine later |
| Numbers jump around a lot | The phone is probably hot or charging: let it cool, unplug, and re-run |
