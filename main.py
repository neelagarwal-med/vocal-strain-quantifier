import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks
from scipy.signal import butter, filtfilt
from pydub import AudioSegment
import io
import os
from pathlib import Path

# --- Page Configuration ---
st.set_page_config(page_title="Vocal Strain Quantifier", layout="wide")

# --- Core Logic Functions ---
@st.cache_data
def butter_lowpass_filter(data, cutoff, fs, order=5):
    """Applies a zero-phase low-pass filter to strip out harmonics."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data) 
    return y

@st.cache_data
def extract_vocal_metrics(file_object):
    """
    Extracts Fundamental Frequency (F0), Jitter, and Shimmer from an uploaded audio file.
    Includes low-pass filtering for accurate glottal pulse tracking.
    """
    file_extension = file_object.name.split('.')[-1].lower()
    audio = AudioSegment.from_file(file_object, format=file_extension if file_extension != 'nsp' else None)
    
    wav_io = io.BytesIO()
    audio.export(wav_io, format="wav")
    wav_io.seek(0)
    
    sample_rate, data = wavfile.read(wav_io)
    if len(data.shape) > 1:
        data = data[:, 0]
        
    n = len(data)
    yf = rfft(data)
    xf = rfftfreq(n, 1 / sample_rate)
    
    idx = np.argmax(np.abs(yf))
    f0 = xf[idx]
    if f0 == 0:
        f0 = 1e-5 

    cutoff_freq = f0 * 1.5 
    filtered_data = butter_lowpass_filter(data, cutoff_freq, sample_rate)

    distance = max(1, int(sample_rate / f0 * 0.85))
    peaks, _ = find_peaks(filtered_data, distance=distance)
    
    if len(peaks) < 2:
        return None 
        
    amplitudes = np.abs(data[peaks])
    periods = np.diff(peaks) / sample_rate
    
    mean_period = np.mean(periods)
    jitter = (np.mean(np.abs(np.diff(periods))) / mean_period) if mean_period != 0 else 0
    
    mean_amp = np.mean(amplitudes)
    shimmer = (np.mean(np.abs(np.diff(amplitudes))) / mean_amp) if mean_amp != 0 else 0
    
    return {
        "f0": f0,
        "jitter": jitter,
        "shimmer": shimmer,
        "xf": xf,
        "yf": np.abs(yf)
    }

def estimate_gender(f0):
    """Estimates biological vocal characteristics based on Fundamental Frequency."""
    if 80 <= f0 <= 175:
        return "Adult Male"
    elif 175 < f0 <= 260:
        return "Adult Female"
    elif f0 > 260:
        return "Pediatric / High Vocal Range"
    else:
        return "Atypical Range"

def get_db_files(category_name):
    """Helper function to find all relevant audio files in the database directory structure."""
    # Tell the script to look inside the 'demo' folder first
    base_path = Path("demo") / category_name
    
    if not base_path.exists():
        return []
    # Recursively searches for files in the format: category / # / vowels / file
    return list(base_path.rglob("vowels/*.*"))

# --- UI Setup ---
st.title("🎙️ Post-Dialysis Vocal Strain Quantifier")
st.markdown("A clinical tool to detect metabolic exhaustion through acoustic voice frequency analysis.")
st.info("🔄 **Note for Clinicians:** Please refresh the page before uploading audio clips for a new patient to clear the cache.")

# Create Tabs
tab_analysis, tab_methodology, tab_author = st.tabs([
    "📊 Clinical Analysis", 
    "📖 Methodology Explanation", 
    "👤 Author Info"
])

# --- Tab 1: Clinical Analysis ---
with tab_analysis:
    st.header("Patient Audio Input")
    st.markdown("Select a 5-second recording of the patient holding an 'Ahhh' sound before and after their dialysis session.")
    
    # Toggle between Upload and Database Selection
    input_method = st.radio("Input Method:", ["Upload Custom Files", "Select from Local Database"], horizontal=True)
    st.divider()
    
    col1, col2 = st.columns(2)
    accepted_formats = ["wav", "mp3", "nsp", "flac", "ogg", "m4a", "aac"]
    
    pre_file = None
    post_file = None

    if input_method == "Upload Custom Files":
        with col1:
            pre_file = st.file_uploader("Upload Pre-Dialysis Audio", type=accepted_formats, key="pre")
        with col2:
            post_file = st.file_uploader("Upload Post-Dialysis Audio", type=accepted_formats, key="post")
            
    else:
        with col1:
            st.subheader("Pre-Dialysis (Baseline)")
            healthy_files = get_db_files("healthy")
            if healthy_files:
                # Format the dropdown to show "Patient 92 (92-a_n.nsp)"
                pre_choice = st.selectbox("Select Healthy Patient", healthy_files, format_func=lambda x: f"Patient {x.parent.parent.name} ({x.name})")
                if pre_choice:
                    pre_file = open(pre_choice, 'rb')
            else:
                st.warning("Could not locate 'healthy' directory.")

        with col2:
            st.subheader("Post-Dialysis (Fatigued)")
            pathology_type = st.selectbox("Select Pathology Type", ["Hypofunktionelle Dysphonie", "Hyperfunktionelle Dysphonie"])
            pathology_files = get_db_files(pathology_type)
            if pathology_files:
                post_choice = st.selectbox("Select Fatigued Patient", pathology_files, format_func=lambda x: f"Patient {x.parent.parent.name} ({x.name})")
                if post_choice:
                    post_file = open(post_choice, 'rb')
            else:
                st.warning(f"Could not locate '{pathology_type}' directory.")
        
    if pre_file and post_file:
        if st.button("Run Vocal Analysis", type="primary"):
            with st.spinner("Analyzing audio frequencies..."):
                pre_metrics = extract_vocal_metrics(pre_file)
                post_metrics = extract_vocal_metrics(post_file)
                
                if not pre_metrics or not post_metrics:
                    st.error("Audio files too short or invalid to extract glottal pulses. Please use clear, 5-second audio clips.")
                else:
                    # Calculate Deltas
                    f0_delta = ((post_metrics['f0'] - pre_metrics['f0']) / pre_metrics['f0']) * 100
                    jitter_delta = ((post_metrics['jitter'] - pre_metrics['jitter']) / pre_metrics['jitter']) * 100
                    shimmer_delta = ((post_metrics['shimmer'] - pre_metrics['shimmer']) / pre_metrics['shimmer']) * 100
                    
                    # Patient Identity & Gender Check
                    pre_gender = estimate_gender(pre_metrics['f0'])
                    post_gender = estimate_gender(post_metrics['f0'])
                    
                    st.divider()
                    
                    if abs(f0_delta) > 40 or pre_gender != post_gender:
                        st.error(f"⚠️ **PATIENT MISMATCH WARNING:** The system detected a massive pitch shift ({f0_delta:.1f}%). "
                                 f"The pre-dialysis voice profile matches '{pre_gender}' ({pre_metrics['f0']:.1f} Hz) "
                                 f"while the post-dialysis profile matches '{post_gender}' ({post_metrics['f0']:.1f} Hz). "
                                 "These files appear to belong to different individuals. Are you sure you selected the correct files?")
                        st.warning("Please verify your inputs. The analysis below may be clinically invalid.")
                    
                    st.header("Analysis Results")
                    st.markdown(f"**Estimated Patient Vocal Profile (Pre-Dialysis Baseline):** {pre_gender} (~{pre_metrics['f0']:.1f} Hz)")
                    
                    # Display Metrics
                    m_col1, m_col2, m_col3 = st.columns(3)
                    m_col1.metric("F0 (Fundamental Frequency) Shift", f"{post_metrics['f0']:.1f} Hz", f"{f0_delta:.2f}%", delta_color="inverse")
                    m_col2.metric("Jitter (Pitch Instability)", f"{post_metrics['jitter']:.4f}", f"{jitter_delta:.2f}%", delta_color="inverse")
                    m_col3.metric("Shimmer (Amplitude Instability)", f"{post_metrics['shimmer']:.4f}", f"{shimmer_delta:.2f}%", delta_color="inverse")
                    
                    # Visualizations
                    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
                    
                    # FFT Plot
                    ax[0].plot(pre_metrics['xf'], pre_metrics['yf'], label='Pre-Dialysis', alpha=0.7, color='blue')
                    ax[0].plot(post_metrics['xf'], post_metrics['yf'], label='Post-Dialysis', alpha=0.7, color='orange')
                    ax[0].set_xlim(50, 400)
                    ax[0].set_title("Frequency Spectrum (F0 Tracking)")
                    ax[0].set_xlabel("Frequency (Hz)")
                    ax[0].set_ylabel("Magnitude")
                    ax[0].legend()
                    ax[0].grid(True, alpha=0.3)
                    
                    # Bar Chart
                    metrics = ['Jitter', 'Shimmer']
                    pre_vals = [pre_metrics['jitter'], pre_metrics['shimmer']]
                    post_vals = [post_metrics['jitter'], post_metrics['shimmer']]
                    
                    x = np.arange(len(metrics))
                    width = 0.35
                    
                    ax[1].bar(x - width/2, pre_vals, width, label='Pre-Dialysis', color='blue', alpha=0.7)
                    ax[1].bar(x + width/2, post_vals, width, label='Post-Dialysis', color='orange', alpha=0.7)
                    ax[1].set_xticks(x)
                    ax[1].set_xticklabels(metrics)
                    ax[1].set_title("Vocal Perturbation Comparison")
                    ax[1].legend()
                    ax[1].grid(axis='y', alpha=0.3)
                    
                    st.pyplot(fig)

                    # --- Dynamic Clinical Significance Explanation ---
                    st.divider()
                    st.subheader("📋 In-Depth Clinical Interpretation")
                    
                    interpretation = []
                    
                    # Analyze F0
                    if f0_delta <= -10:
                        interpretation.append(f"**Fundamental Frequency (F0) Drop ({f0_delta:.1f}%):** A substantial drop in pitch signifies a significant loss of resting laryngeal muscle tone. In nephrology, this frequently correlates with acute systemic myopathy, electrolyte imbalances (such as shifts in calcium or potassium), or profound metabolic exhaustion post-dialysis. It may indicate that the ultrafiltration rate was overly aggressive, draining the patient's energetic reserves.")
                    elif f0_delta >= 10:
                        interpretation.append(f"**Fundamental Frequency (F0) Spike ({f0_delta:.1f}%):** An unnatural increase in pitch points to heightened vocal cord tension and muscular rigidity. Clinically, this can manifest if the patient is experiencing intravascular volume depletion leading to sympathetic nervous system hyperarousal, severe cramping, or acute physical stress following fluid removal.")
                    else:
                        interpretation.append(f"**Stable Fundamental Frequency ({f0_delta:.1f}%):** The patient's baseline laryngeal muscle tension remained relatively stable. This suggests good metabolic tolerance of the dialysis session, implying the fluid pull was well-matched to the patient's current dry weight and physiological limits.")

                    # Analyze Jitter & Shimmer
                    if jitter_delta > 15 or shimmer_delta > 15:
                        interpretation.append(f"**Increased Vocal Perturbation (Jitter $\Delta$ {jitter_delta:.1f}%, Shimmer $\Delta$ {shimmer_delta:.1f}%):** A pronounced spike in frequency and amplitude instability is a high-confidence proxy for neuromuscular exhaustion. The patient is exhibiting a measurable loss of fine motor control over glottal closures and respiratory breath support. This points heavily toward 'Post-Dialysis Fatigue Syndrome,' suggesting an extended recovery period will be required before the patient returns to functional baseline.")
                    elif jitter_delta < -15 and shimmer_delta < -15:
                        interpretation.append(f"**Decreased Vocal Perturbation (Improved Stability):** The patient's voice actually stabilized following treatment. This is a highly positive indicator. If the patient arrived with fluid overload causing respiratory strain, pulmonary edema, or diaphragmatic pressure, the dialysis session successfully cleared that burden, resulting in measurably improved breath control and vocal clarity.")
                    else:
                        interpretation.append("**Stable Vocal Perturbation:** Micro-fluctuations in pitch and amplitude remained tightly within the patient's normal baseline limits. There is no acoustic evidence of profound neuromuscular disruption or acute fatigue.")

                    # Display the dynamically generated text
                    for text in interpretation:
                        st.markdown(text)

# --- Tab 2: Methodology Explanation ---
with tab_methodology:
    st.header("The Science Behind the Tool")
    st.markdown("""
    **"Post-Dialysis Fatigue"** is a major clinical metric, but it is currently measured subjectively (e.g., using a 1-10 scale). This tool detects systemic metabolic exhaustion through objective acoustic analysis. It relies on the physiological principle that systemic muscle fatigue inevitably affects the tension and fine neuromuscular control of the vocal cords.

    ### Key Metrics Analyzed:
    * **Fundamental Frequency (F0):** The primary vibration rate of the vocal cords. A significant drop in F0 post-dialysis can indicate a loss of laryngeal muscle tension, often a proxy for general systemic fatigue.
    * **Jitter:** The cycle-to-cycle variation in the pitch (frequency). An increase in jitter indicates a lack of fine neuromuscular control over the vocal cords, suggesting exhaustion.
    * **Shimmer:** The cycle-to-cycle variation in the amplitude (volume) of the voice. Increased shimmer points to respiratory or laryngeal instability.

    ### Clinical Application:
    By tracking these specific vocal biomarkers, nephrologists can gain an objective, quantifiable data point to assess a patient's exact recovery profile, aiding in the fine-tuning of future ultrafiltration goals and dialysis prescriptions.
    
    ### Data Source Acknowledgment
    The acoustic samples used in the local database demonstration mode are sourced from the **Saarbruecken Voice Database (SVD)**. The SVD is a comprehensive collection of voice recordings from over 2000 healthy individuals and patients with various voice pathologies, published by the Institute of Phonetics at Saarland University.
    """)

# --- Tab 3: Author Info ---
with tab_author:
    st.header("About the Author")
    st.markdown("""
    **Author:** Neel Agarwal  
    **Role:** Medical Student (MS3) / Clinical Researcher  
    **Institution:** The Ohio State University College of Medicine  
    
    *This tool is a clinical informatics proof-of-concept designed to bridge acoustic phonetics and nephrology. It is intended for research and educational purposes and should not supersede standard clinical judgment.*
    """)