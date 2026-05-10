# 🎙️ Post-Dialysis Vocal Strain Quantifier

## Overview
The Post-Dialysis Vocal Strain Quantifier is a clinical informatics Streamlit application designed to detect metabolic exhaustion in nephrology patients. By analyzing acoustic biomarkers—specifically Fundamental Frequency (F0), Jitter, and Shimmer—from a 5-second voice recording before and after dialysis, the tool provides objective, quantifiable data. This helps clinicians assess "Post-Dialysis Fatigue Syndrome" and optimize future ultrafiltration prescriptions.

## Clinical Significance
"Post-Dialysis Fatigue" is a major clinical metric currently measured subjectively (e.g., "How tired are you on a scale of 1-10?"). This tool bridges acoustic phonetics and nephrology based on the physiological principle that systemic muscle fatigue inevitably affects the tension and fine neuromuscular control of the vocal cords.

* **Fundamental Frequency (F0):** Tracks resting laryngeal muscle tone.
* **Jitter:** Measures cycle-to-cycle frequency variation. Spikes indicate a loss of fine neuromuscular control.
* **Shimmer:** Measures cycle-to-cycle amplitude variation. Spikes indicate respiratory or laryngeal instability.

## Features
* **Dual Input Modes:** Upload custom `.wav`, `.mp3`, `.m4a`, etc., or select demonstration audio from a built-in local database.
* **Advanced Signal Processing:** Utilizes Fast Fourier Transform (FFT) and Zero-Phase Low-Pass Filtering (`filtfilt`) to accurately extract glottal pulses and isolate the fundamental wave from complex harmonics.
* **Dynamic Clinical Interpretation:** Automatically generates a tailored clinical summary based on the specific calculated deltas of the patient's session.
* **Safety Guardrails:** Includes a biological vocal profile estimation (F0-based gender/age inference) to warn providers if the pre- and post-dialysis files appear to belong to different individuals.

## Tech Stack
* **Frontend/UI:** Streamlit
* **Data Processing & Signal Math:** NumPy, SciPy (`scipy.fft`, `scipy.signal`)
* **Audio Handling:** PyDub (`ffmpeg` required)
* **Visualization:** Matplotlib
