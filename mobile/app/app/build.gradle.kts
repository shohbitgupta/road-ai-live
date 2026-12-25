import groovy.json.JsonOutput
import groovy.json.JsonSlurper
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val onnxRuntimeVersion = "1.32.0"
val cameraxVersion = "1.7.0"
val modelFile = "rdd_yolo11n_416_fp32.onnx" // the MVP model (decisions D9, D10, D17)

// The model is exported once, by ml/speed_check/export_models.py, into the benchmark app's assets.
// This app takes it from there, so both apps always run the same file.
val modelSource = rootDir.resolve("../benchmark/app/src/main/assets/models")
val modelAssets = layout.buildDirectory.dir("generated/modelAssets").get().asFile

android {
    namespace = "com.roadai.live"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.roadai.live"
        minSdk = 29 // thermal status API
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        buildConfigField("String", "ORT_VERSION", "\"$onnxRuntimeVersion\"")
        buildConfigField("String", "MODEL_FILE", "\"$modelFile\"")
        ndk { abiFilters += listOf("arm64-v8a") } // Galaxy M35 and all current phones
    }

    buildTypes {
        // Test with the release variant: debuggable builds run the Kotlin pre/post-processing slower.
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug") // local testing only
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { buildConfig = true }

    androidResources { noCompress += "onnx" }

    sourceSets["main"].assets.srcDir(modelAssets)
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

/**
 * Copies the model into the app and writes models/model_info.json: the provenance fields of
 * export_models.py's manifest.json and of the notebook's model card, without local file paths.
 */
val syncModel by tasks.registering {
    val source = modelSource
    val out = modelAssets.resolve("models")
    inputs.dir(source)
    outputs.dir(out)
    doLast {
        val onnx = source.resolve(modelFile)
        require(onnx.exists()) {
            "Model not found: $onnx\nExport it first (ml/training/README.md, 'After training'):\n" +
                "  ml/.venv/bin/python ml/speed_check/export_models.py --clean --sizes 416 --no-int8 " +
                "--models rdd_yolo11n=~/Downloads/roadai/export/yolo11n_best.pt"
        }
        out.deleteRecursively()
        out.mkdirs()
        onnx.copyTo(out.resolve(modelFile))

        val manifest = JsonSlurper().parse(source.resolve("manifest.json")) as Map<*, *>
        val entry = (manifest["models"] as List<*>).map { it as Map<*, *> }.first { it["file"] == modelFile }
        val weights = (entry["weights"] as String?)?.let { File(it) }
        val cardFile = weights?.let { it.resolveSibling(it.nameWithoutExtension.removeSuffix("_best") + "_model_card.json") }
        val card = if (cardFile != null && cardFile.exists()) JsonSlurper().parse(cardFile) as Map<*, *> else emptyMap<String, Any?>()
        if (card.isEmpty()) logger.warn("Model card not found next to the weights: model_info.json will lack training details")
        val info = linkedMapOf(
            "file" to modelFile,
            "model" to entry["model"],
            "precision" to entry["precision"],
            "input_size" to entry["input_size"],
            "opset" to entry["opset"],
            "sha256" to entry["sha256"],
            "size_bytes" to onnx.length(),
            "weights_sha256" to entry["weights_sha256"],
            "ultralytics" to entry["ultralytics"],
            "created_utc" to manifest["created_utc"],
            "architecture" to card["architecture"],
            "derived_from_model_version" to card["model_version_id"],
            "training_dataset_version" to card["training_dataset_version"],
            "class_taxonomy_version" to card["class_taxonomy_version"],
            "approval_status" to card["approval_status"],
        )
        out.resolve("model_info.json").writeText(JsonOutput.prettyPrint(JsonOutput.toJson(info)) + "\n")
    }
}
tasks.named("preBuild") { dependsOn(syncModel) }

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$onnxRuntimeVersion")
    implementation("androidx.activity:activity:1.13.1")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    testImplementation("junit:junit:4.13.2")
}
