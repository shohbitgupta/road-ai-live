import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val onnxRuntimeVersion = "1.32.0"

android {
    namespace = "com.roadai.live.benchmark"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.roadai.live.benchmark"
        minSdk = 29 // thermal status API
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        buildConfigField("String", "ORT_VERSION", "\"$onnxRuntimeVersion\"")
        ndk { abiFilters += listOf("arm64-v8a") } // Galaxy M35 and all current phones
    }

    buildTypes {
        // Benchmark with the release variant: debuggable builds run the Kotlin pre/post-processing slower.
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug") // local benchmarking only
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { buildConfig = true }

    androidResources { noCompress += "onnx" }
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$onnxRuntimeVersion")
}
