import numpy as np
import librosa
import librosa.display
import pandas as pd
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import scipy.stats
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings('ignore')

# Optional imports for advanced features
try:
    import opensmile
    OPENSMILE_AVAILABLE = True
except ImportError:
    OPENSMILE_AVAILABLE = False
    print("⚠️ openSMILE not available. Using librosa fallback.")

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("⚠️ Whisper not available. Audio-only sentiment analysis.")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("⚠️ VADER sentiment not available.")

class ComprehensiveAudioAnalyzer:
    """
    Fast, comprehensive audio analysis for emotions, lie detection, confidence,
    sentiment, and other psychological/behavioral cues from speech.
    
    Implements state-of-the-art fast techniques for real-time audio analysis.
    """
    
    def __init__(self, sample_rate=22050):
        self.sr = sample_rate
        self.hop_length = 512
        self.frame_length = 2048
        self.window_size = 2.0  # 2-second analysis windows
        
        # Initialize models
        self.emotion_model = self._init_emotion_model()
        self.lie_detector = self._init_lie_detector()
        self.confidence_analyzer = self._init_confidence_analyzer()
        self.sentiment_analyzer = self._init_sentiment_analyzer()
        
        # Initialize openSMILE if available
        if OPENSMILE_AVAILABLE:
            self.smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
        
        # Initialize Whisper if available
        if WHISPER_AVAILABLE:
            self.whisper_model = whisper.load_model("small")  # Fast model
        
        # Initialize VADER if available
        if VADER_AVAILABLE:
            self.vader = SentimentIntensityAnalyzer()
    
    def _init_emotion_model(self):
        """Initialize emotion detection model (SVM for speed)"""
        return {
            'model': SVC(kernel='rbf', probability=True, random_state=42),
            'scaler': StandardScaler(),
            'emotions': ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised', 'calm']
        }
    
    def _init_lie_detector(self):
        """Initialize lie detection components"""
        return {
            'model': SVC(kernel='rbf', probability=True, random_state=42),
            'scaler': StandardScaler(),
            'thresholds': {
                'f0_elevation': 1.2,  # 20% above baseline
                'jitter_high': 1.0,   # 1% jitter threshold
                'shimmer_high': 3.0,  # 3% shimmer threshold
                'hnr_low': 12.0,      # HNR below 12 dB
                'pause_rate_high': 8  # More than 8 pauses per minute
            }
        }
    
    def _init_confidence_analyzer(self):
        """Initialize confidence analysis"""
        return {
            'model': MLPClassifier(hidden_layer_sizes=(50,), random_state=42),
            'scaler': StandardScaler()
        }
    
    def _init_sentiment_analyzer(self):
        """Initialize sentiment analysis"""
        return {
            'model': LogisticRegression(random_state=42),
            'scaler': StandardScaler()
        }
    
    def extract_fast_features(self, audio_data, sr=None):
        """
        Extract comprehensive features optimized for speed
        Uses eGeMAPS-like feature set when openSMILE available, librosa fallback otherwise
        """
        if sr is None:
            sr = self.sr
            
        features = {}
        
        # Use openSMILE if available (fastest)
        if OPENSMILE_AVAILABLE:
            try:
                # Convert to pandas Series for openSMILE
                audio_series = pd.Series(audio_data)
                smile_features = self.smile.process_signal(audio_series, sr)
                
                # Extract key features
                smile_dict = smile_features.to_dict('records')[0]
                features.update(smile_dict)
                
            except Exception as e:
                print(f"⚠️ openSMILE extraction failed: {e}. Using librosa fallback.")
                features.update(self._extract_librosa_features(audio_data, sr))
        else:
            features.update(self._extract_librosa_features(audio_data, sr))
        
        return features
    
    def _extract_librosa_features(self, audio_data, sr):
        """Fast feature extraction using librosa (fallback)"""
        features = {}
        
        # 1. Fundamental Frequency (F0) - Critical for emotion/lie detection
        try:
            f0 = librosa.yin(audio_data, fmin=50, fmax=400, frame_length=1024)
            f0_clean = f0[f0 > 0]
            
            if len(f0_clean) > 0:
                features.update({
                    'F0semitoneFrom27.5Hz_sma3nz_amean': np.mean(f0_clean),
                    'F0semitoneFrom27.5Hz_sma3nz_stddevNorm': np.std(f0_clean) / (np.mean(f0_clean) + 1e-8),
                    'F0semitoneFrom27.5Hz_sma3nz_percentile20.0': np.percentile(f0_clean, 20),
                    'F0semitoneFrom27.5Hz_sma3nz_percentile80.0': np.percentile(f0_clean, 80),
                    'F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2': np.percentile(f0_clean, 80) - np.percentile(f0_clean, 20),
                    'voicingFinalUnclipped_sma3nz_amean': len(f0_clean) / len(f0) * 100
                })
            else:
                features.update({
                    'F0semitoneFrom27.5Hz_sma3nz_amean': 0,
                    'F0semitoneFrom27.5Hz_sma3nz_stddevNorm': 0,
                    'F0semitoneFrom27.5Hz_sma3nz_percentile20.0': 0,
                    'F0semitoneFrom27.5Hz_sma3nz_percentile80.0': 0,
                    'F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2': 0,
                    'voicingFinalUnclipped_sma3nz_amean': 0
                })
        except:
            # Default values if F0 extraction fails
            features.update({
                'F0semitoneFrom27.5Hz_sma3nz_amean': 150,
                'F0semitoneFrom27.5Hz_sma3nz_stddevNorm': 0.1,
                'F0semitoneFrom27.5Hz_sma3nz_percentile20.0': 130,
                'F0semitoneFrom27.5Hz_sma3nz_percentile80.0': 170,
                'F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2': 40,
                'voicingFinalUnclipped_sma3nz_amean': 80
            })
        
        # 2. Energy/Loudness Features
        energy = librosa.feature.rms(y=audio_data, hop_length=self.hop_length)[0]
        features.update({
            'loudness_sma3_amean': np.mean(energy),
            'loudness_sma3_stddevNorm': np.std(energy) / (np.mean(energy) + 1e-8),
            'loudness_sma3_percentile20.0': np.percentile(energy, 20),
            'loudness_sma3_percentile80.0': np.percentile(energy, 80),
            'loudness_sma3_pctlrange0-2': np.percentile(energy, 80) - np.percentile(energy, 20)
        })
        
        # 3. Spectral Features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio_data, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sr)
        
        features.update({
            'spectralCentroid_sma3_amean': np.mean(spectral_centroids),
            'spectralCentroid_sma3_stddevNorm': np.std(spectral_centroids) / (np.mean(spectral_centroids) + 1e-8),
            'spectralBandwidth_sma3_amean': np.mean(spectral_bandwidth),
            'spectralRollOff75.0_sma3_amean': np.mean(spectral_rolloff)
        })
        
        # 4. MFCCs (first 4 coefficients for speed)
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=4)
        for i in range(4):
            features[f'mfcc{i+1}_sma3_amean'] = np.mean(mfccs[i])
            features[f'mfcc{i+1}_sma3_stddevNorm'] = np.std(mfccs[i]) / (np.abs(np.mean(mfccs[i])) + 1e-8)
        
        # 5. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(audio_data)[0]
        features.update({
            'zcr_sma3_amean': np.mean(zcr),
            'zcr_sma3_stddevNorm': np.std(zcr) / (np.mean(zcr) + 1e-8)
        })
        
        # 6. Jitter and Shimmer (simplified)
        jitter, shimmer = self._calculate_jitter_shimmer_fast(audio_data, f0_clean if 'f0_clean' in locals() else [])
        features.update({
            'jitterLocal_sma3nz_amean': jitter,
            'shimmerLocaldB_sma3nz_amean': shimmer
        })
        
        # 7. Harmonics-to-Noise Ratio (HNR)
        hnr = self._calculate_hnr_fast(audio_data, f0_clean if 'f0_clean' in locals() else [])
        features['HNRdBACF_sma3nz_amean'] = hnr
        
        return features
    
    def _calculate_jitter_shimmer_fast(self, audio_data, f0_values):
        """Fast jitter and shimmer calculation"""
        try:
            if len(f0_values) < 3:
                return 0.0, 0.0
            
            # Jitter (period variability)
            periods = 1.0 / (f0_values + 1e-8)
            period_diffs = np.abs(np.diff(periods))
            jitter = np.mean(period_diffs) / (np.mean(periods) + 1e-8) * 100
            
            # Shimmer (amplitude variability) - simplified
            energy = librosa.feature.rms(y=audio_data)[0]
            if len(energy) > 1:
                amp_diffs = np.abs(np.diff(energy))
                shimmer = np.mean(amp_diffs) / (np.mean(energy) + 1e-8) * 100
            else:
                shimmer = 0.0
                
            return min(jitter, 10.0), min(shimmer, 20.0)  # Cap extreme values
        except:
            return 1.0, 3.0  # Default normal values
    
    def _calculate_hnr_fast(self, audio_data, f0_values):
        """Fast HNR calculation"""
        try:
            if len(f0_values) == 0:
                return 15.0  # Default good HNR
            
            f0_mean = np.mean(f0_values)
            
            # Simplified HNR using autocorrelation
            autocorr = np.correlate(audio_data, audio_data, mode='full')
            autocorr = autocorr[autocorr.size // 2:]
            
            if len(autocorr) > int(self.sr / f0_mean):
                period_samples = int(self.sr / f0_mean)
                if period_samples < len(autocorr):
                    signal_power = autocorr[period_samples]
                    noise_power = np.mean(autocorr[1:period_samples])
                    
                    if noise_power > 0:
                        hnr = 10 * np.log10(abs(signal_power) / noise_power)
                        return max(0, min(30, hnr))  # Clamp between 0-30 dB
            
            return 15.0  # Default
        except:
            return 15.0
    
    def analyze_emotions(self, audio_data, sr=None):
        """Fast emotion detection using feature-based approach"""
        if sr is None:
            sr = self.sr
        
        # Extract features
        features = self.extract_fast_features(audio_data, sr)
        feature_vector = np.array(list(features.values())).reshape(1, -1)
        
        # Handle missing/invalid features
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # Heuristic emotion detection (fast, no training needed)
        emotion_result = self._detect_emotion_heuristic(features)
        
        return emotion_result
    
    def _detect_emotion_heuristic(self, features):
        """Fast heuristic emotion detection based on acoustic features"""
        # Extract key features with fallbacks
        f0_mean = features.get('F0semitoneFrom27.5Hz_sma3nz_amean', 150)
        f0_std_norm = features.get('F0semitoneFrom27.5Hz_sma3nz_stddevNorm', 0.1)
        energy_mean = features.get('loudness_sma3_amean', 0.01)
        energy_std_norm = features.get('loudness_sma3_stddevNorm', 0.5)
        spectral_centroid = features.get('spectralCentroid_sma3_amean', 1500)
        
        # Emotion classification rules based on research
        emotion_scores = {}
        
        # Happy: higher F0, high energy, high variability
        happy_score = 0.0
        if f0_mean > 160: happy_score += 0.3
        if energy_mean > 0.03: happy_score += 0.2
        if f0_std_norm > 0.15: happy_score += 0.2
        if spectral_centroid > 1800: happy_score += 0.1
        emotion_scores['happy'] = min(1.0, happy_score)
        
        # Sad: lower F0, low energy, low variability
        sad_score = 0.0
        if f0_mean < 130: sad_score += 0.3
        if energy_mean < 0.02: sad_score += 0.3
        if f0_std_norm < 0.08: sad_score += 0.2
        emotion_scores['sad'] = min(1.0, sad_score)
        
        # Angry: high F0, high energy, high variability
        angry_score = 0.0
        if f0_mean > 180: angry_score += 0.3
        if energy_mean > 0.05: angry_score += 0.3
        if f0_std_norm > 0.2: angry_score += 0.2
        emotion_scores['angry'] = min(1.0, angry_score)
        
        # Fearful: very high F0, moderate energy, high variability
        fearful_score = 0.0
        if f0_mean > 200: fearful_score += 0.4
        if 0.02 < energy_mean < 0.04: fearful_score += 0.2
        if f0_std_norm > 0.25: fearful_score += 0.2
        emotion_scores['fearful'] = min(1.0, fearful_score)
        
        # Calm: moderate F0, low-moderate energy, low variability
        calm_score = 0.0
        if 120 < f0_mean < 160: calm_score += 0.3
        if 0.015 < energy_mean < 0.035: calm_score += 0.2
        if f0_std_norm < 0.12: calm_score += 0.3
        emotion_scores['calm'] = min(1.0, calm_score)
        
        # Neutral: moderate values across the board
        neutral_score = 0.0
        if 130 < f0_mean < 170: neutral_score += 0.2
        if 0.02 < energy_mean < 0.04: neutral_score += 0.2
        if 0.08 < f0_std_norm < 0.15: neutral_score += 0.2
        neutral_score += 0.1  # Base neutral probability
        emotion_scores['neutral'] = min(1.0, neutral_score)
        
        # Surprised: high F0, sudden energy changes
        surprised_score = 0.0
        if f0_mean > 170: surprised_score += 0.2
        if energy_std_norm > 0.8: surprised_score += 0.3
        emotion_scores['surprised'] = min(1.0, surprised_score)
        
        # Disgust: lower F0, specific spectral characteristics
        disgust_score = 0.0
        if f0_mean < 140: disgust_score += 0.2
        if spectral_centroid < 1200: disgust_score += 0.2
        emotion_scores['disgust'] = min(1.0, disgust_score)
        
        # Ensure all emotions have some score
        for emotion in ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised', 'calm']:
            if emotion not in emotion_scores:
                emotion_scores[emotion] = 0.0
        
        # Normalize scores
        total_score = sum(emotion_scores.values()) + 1e-8
        emotion_scores = {k: v/total_score for k, v in emotion_scores.items()}
        
        # Determine primary emotion
        primary_emotion = max(emotion_scores.keys(), key=lambda k: emotion_scores[k])
        confidence = emotion_scores[primary_emotion]
        
        # Calculate valence and arousal
        valence = self._calculate_valence(emotion_scores)
        arousal = self._calculate_arousal(emotion_scores)
        
        return {
            'primary_emotion': primary_emotion,
            'confidence': confidence,
            'emotion_scores': emotion_scores,
            'valence': valence,  # -1 (negative) to +1 (positive)
            'arousal': arousal,  # 0 (calm) to 1 (excited)
            'features': features
        }
    
    def _calculate_valence(self, emotion_scores):
        """Calculate valence from emotion scores"""
        positive_emotions = ['happy', 'surprised', 'calm']
        negative_emotions = ['sad', 'angry', 'fearful', 'disgust']
        
        positive_score = sum(emotion_scores[e] for e in positive_emotions)
        negative_score = sum(emotion_scores[e] for e in negative_emotions)
        
        valence = (positive_score - negative_score) / max(positive_score + negative_score, 1e-8)
        return max(-1.0, min(1.0, valence))
    
    def _calculate_arousal(self, emotion_scores):
        """Calculate arousal from emotion scores"""
        high_arousal = ['angry', 'fearful', 'surprised', 'happy']
        low_arousal = ['sad', 'calm', 'neutral']
        
        high_arousal_score = sum(emotion_scores[e] for e in high_arousal)
        total_score = sum(emotion_scores.values())
        
        arousal = high_arousal_score / max(total_score, 1e-8)
        return max(0.0, min(1.0, arousal))
    
    def detect_deception(self, audio_data, sr=None, baseline_features=None):
        """Fast lie/deception detection using rule-based approach"""
        if sr is None:
            sr = self.sr
        
        features = self.extract_fast_features(audio_data, sr)
        
        deception_indicators = []
        deception_score = 0.0
        
        # Extract key features
        f0_mean = features.get('F0semitoneFrom27.5Hz_sma3nz_amean', 150)
        f0_std = features.get('F0semitoneFrom27.5Hz_sma3nz_stddevNorm', 0.1)
        jitter = features.get('jitterLocal_sma3nz_amean', 1.0)
        shimmer = features.get('shimmerLocaldB_sma3nz_amean', 3.0)
        hnr = features.get('HNRdBACF_sma3nz_amean', 15.0)
        energy_std = features.get('loudness_sma3_stddevNorm', 0.5)
        
        # Estimate speaking rate and pauses
        speaking_rate = self._estimate_speaking_rate(audio_data, sr)
        pause_count = self._count_pauses_fast(audio_data)
        
        # Deception indicators based on research
        
        # 1. Vocal tension (pitch elevation)
        if baseline_features:
            baseline_f0 = baseline_features.get('F0semitoneFrom27.5Hz_sma3nz_amean', 150)
            if f0_mean > baseline_f0 * self.lie_detector['thresholds']['f0_elevation']:
                deception_score += 0.15
                deception_indicators.append(f"Pitch elevation: {f0_mean:.1f}Hz vs baseline {baseline_f0:.1f}Hz")
        elif f0_mean > 170:  # Absolute threshold
            deception_score += 0.12
            deception_indicators.append(f"High pitch: {f0_mean:.1f}Hz (stress indicator)")
        
        # 2. Voice quality degradation
        if jitter > self.lie_detector['thresholds']['jitter_high']:
            deception_score += 0.12
            deception_indicators.append(f"High jitter: {jitter:.2f}% (vocal tension)")
        
        if shimmer > self.lie_detector['thresholds']['shimmer_high']:
            deception_score += 0.12
            deception_indicators.append(f"High shimmer: {shimmer:.2f}% (vocal instability)")
        
        if hnr < self.lie_detector['thresholds']['hnr_low']:
            deception_score += 0.10
            deception_indicators.append(f"Low HNR: {hnr:.1f}dB (poor voice quality)")
        
        # 3. Speech disfluencies
        if pause_count > self.lie_detector['thresholds']['pause_rate_high']:
            deception_score += 0.10
            deception_indicators.append(f"Excessive pauses: {pause_count} (hesitation)")
        
        # 4. Speaking rate deviations
        if speaking_rate < 1.5:  # Very slow
            deception_score += 0.08
            deception_indicators.append(f"Slow speech rate: {speaking_rate:.1f} (cognitive load)")
        elif speaking_rate > 4.0:  # Very fast
            deception_score += 0.08
            deception_indicators.append(f"Rapid speech rate: {speaking_rate:.1f} (nervousness)")
        
        # 5. High variability (inconsistent patterns)
        if f0_std > 0.25:
            deception_score += 0.08
            deception_indicators.append(f"High pitch variability: {f0_std:.2f} (emotional stress)")
        
        if energy_std > 0.8:
            deception_score += 0.07
            deception_indicators.append(f"Inconsistent energy levels: {energy_std:.2f}")
        
        # Normalize score
        deception_score = min(1.0, deception_score)
        
        return {
            'deception_probability': deception_score,
            'is_deceptive': deception_score > 0.5,
            'confidence': max(deception_score, 1 - deception_score),
            'indicators': deception_indicators,
            'explanation': self._generate_deception_explanation(deception_score, deception_indicators),
            'features': features
        }
    
    def _estimate_speaking_rate(self, audio_data, sr):
        """Fast speaking rate estimation"""
        try:
            # Use energy-based onset detection
            onset_frames = librosa.onset.onset_detect(y=audio_data, sr=sr, 
                                                     hop_length=self.hop_length, 
                                                     units='frames')
            duration = len(audio_data) / sr
            return len(onset_frames) / duration if duration > 0 else 0
        except:
            return 2.0  # Default moderate rate
    
    def _count_pauses_fast(self, audio_data):
        """Fast pause counting"""
        try:
            energy = librosa.feature.rms(y=audio_data, hop_length=self.hop_length)[0]
            threshold = np.percentile(energy, 20)  # Bottom 20% as silence
            
            # Find transitions from speech to silence
            silence_frames = energy < threshold
            transitions = np.diff(silence_frames.astype(int))
            pause_count = np.sum(transitions == 1)
            
            return pause_count
        except:
            return 3  # Default pause count
    
    def _generate_deception_explanation(self, score, indicators):
        """Generate explanation for deception detection"""
        if score > 0.7:
            explanation = "Strong deception indicators detected: "
        elif score > 0.5:
            explanation = "Moderate deception indicators present: "
        elif score > 0.3:
            explanation = "Some stress indicators detected: "
        else:
            explanation = "Speech patterns appear normal: "
        
        if indicators:
            explanation += "; ".join(indicators[:3])  # Top 3 indicators
        else:
            explanation += "No significant stress markers found"
        
        return explanation
    
    def analyze_confidence(self, audio_data, sr=None):
        """Analyze voice confidence using prosodic stability"""
        if sr is None:
            sr = self.sr
        
        features = self.extract_fast_features(audio_data, sr)
        
        # Key confidence indicators
        f0_mean = features.get('F0semitoneFrom27.5Hz_sma3nz_amean', 150)
        f0_std_norm = features.get('F0semitoneFrom27.5Hz_sma3nz_stddevNorm', 0.1)
        energy_mean = features.get('loudness_sma3_amean', 0.01)
        energy_std_norm = features.get('loudness_sma3_stddevNorm', 0.5)
        spectral_centroid = features.get('spectralCentroid_sma3_amean', 1500)
        voicing_rate = features.get('voicingFinalUnclipped_sma3nz_amean', 80)
        
        # Calculate confidence components
        
        # 1. Pitch stability (confident speakers have stable pitch)
        pitch_stability = 1.0 / (1.0 + f0_std_norm * 5)  # Scale factor
        
        # 2. Energy consistency (steady volume)
        energy_consistency = 1.0 / (1.0 + energy_std_norm)
        
        # 3. Articulation clarity (higher spectral centroid suggests clearer speech)
        articulation_clarity = min(1.0, spectral_centroid / 2000)
        
        # 4. Voicing rate (confident speech is well-voiced)
        voicing_confidence = voicing_rate / 100
        
        # 5. Speaking rate confidence (neither too fast nor too slow)
        speaking_rate = self._estimate_speaking_rate(audio_data, sr)
        if 1.5 <= speaking_rate <= 3.5:  # Optimal range
            rate_confidence = 1.0
        else:
            rate_confidence = max(0.3, 1.0 - abs(speaking_rate - 2.5) / 2.5)
        
        # 6. Energy level (confident speakers have adequate volume)
        if 0.02 <= energy_mean <= 0.08:  # Good range
            energy_confidence = 1.0
        else:
            energy_confidence = max(0.3, 1.0 - abs(energy_mean - 0.05) / 0.05)
        
        # Combine confidence metrics
        confidence_components = {
            'pitch_stability': pitch_stability,
            'energy_consistency': energy_consistency,
            'articulation_clarity': articulation_clarity,
            'voicing_confidence': voicing_confidence,
            'rate_confidence': rate_confidence,
            'energy_confidence': energy_confidence
        }
        
        # Weighted average (some components more important than others)
        weights = {
            'pitch_stability': 0.25,
            'energy_consistency': 0.20,
            'articulation_clarity': 0.20,
            'voicing_confidence': 0.15,
            'rate_confidence': 0.10,
            'energy_confidence': 0.10
        }
        
        overall_confidence = sum(confidence_components[k] * weights[k] 
                               for k in confidence_components.keys())
        
        # Determine confidence level
        if overall_confidence > 0.8:
            confidence_level = 'very_high'
        elif overall_confidence > 0.65:
            confidence_level = 'high'
        elif overall_confidence > 0.5:
            confidence_level = 'moderate'
        elif overall_confidence > 0.35:
            confidence_level = 'low'
        else:
            confidence_level = 'very_low'
        
        return {
            'overall_confidence_score': overall_confidence,
            'confidence_level': confidence_level,
            'confidence_components': confidence_components,
            'interpretation': self._interpret_confidence(overall_confidence, confidence_components),
            'features': features
        }
    
    def _interpret_confidence(self, overall_score, components):
        """Generate confidence interpretation"""
        interpretations = []
        
        if overall_score > 0.75:
            interpretations.append("Strong, confident vocal delivery")
        elif overall_score > 0.5:
            interpretations.append("Moderately confident speech patterns")
        else:
            interpretations.append("Uncertain or nervous vocal characteristics")
        
        # Specific component insights
        if components['pitch_stability'] > 0.8:
            interpretations.append("stable pitch control")
        elif components['pitch_stability'] < 0.4:
            interpretations.append("pitch instability detected")
        
        if components['energy_consistency'] > 0.8:
            interpretations.append("consistent volume levels")
        elif components['energy_consistency'] < 0.4:
            interpretations.append("inconsistent energy patterns")
        
        if components['articulation_clarity'] > 0.7:
            interpretations.append("clear articulation")
        elif components['articulation_clarity'] < 0.4:
            interpretations.append("unclear speech patterns")
        
        return "; ".join(interpretations)
    
    def analyze_sentiment(self, audio_data, sr=None, use_asr=True):
        """Analyze sentiment using hybrid audio+text approach when possible"""
        if sr is None:
            sr = self.sr
        
        sentiment_result = {
            'audio_sentiment': self._analyze_audio_sentiment(audio_data, sr),
            'text_sentiment': None,
            'combined_sentiment': None
        }
        
        # Try ASR + text sentiment if available and requested
        if use_asr and WHISPER_AVAILABLE:
            try:
                # Transcribe audio
                result = self.whisper_model.transcribe(audio_data)
                text = result['text'].strip()
                
                if text and len(text) > 10:  # Meaningful text
                    sentiment_result['text_sentiment'] = self._analyze_text_sentiment(text)
                    
                    # Combine audio and text sentiment
                    sentiment_result['combined_sentiment'] = self._combine_sentiments(
                        sentiment_result['audio_sentiment'],
                        sentiment_result['text_sentiment']
                    )
            except Exception as e:
                print(f"⚠️ ASR sentiment failed: {e}. Using audio-only.")
        
        # Use audio sentiment as fallback
        if sentiment_result['combined_sentiment'] is None:
            sentiment_result['combined_sentiment'] = sentiment_result['audio_sentiment']
        
        return sentiment_result
    
    def _analyze_audio_sentiment(self, audio_data, sr):
        """Audio-only sentiment analysis using valence/arousal mapping"""
        # Get emotion analysis
        emotion_result = self.analyze_emotions(audio_data, sr)
        
        valence = emotion_result['valence']
        arousal = emotion_result['arousal']
        
        # Map valence to sentiment
        if valence > 0.2:
            sentiment_label = 'positive'
            sentiment_score = (valence + 1) / 2  # Convert -1,1 to 0,1
        elif valence < -0.2:
            sentiment_label = 'negative'
            sentiment_score = (1 - valence) / 2  # Convert -1,1 to 1,0
        else:
            sentiment_label = 'neutral'
            sentiment_score = 0.5
        
        return {
            'sentiment_label': sentiment_label,
            'sentiment_score': sentiment_score,
            'valence': valence,
            'arousal': arousal,
            'method': 'audio_only'
        }
    
    def _analyze_text_sentiment(self, text):
        """Text sentiment analysis using VADER"""
        if not VADER_AVAILABLE:
            return None
        
        try:
            scores = self.vader.polarity_scores(text)
            
            # Determine sentiment label
            if scores['compound'] >= 0.05:
                sentiment_label = 'positive'
            elif scores['compound'] <= -0.05:
                sentiment_label = 'negative'
            else:
                sentiment_label = 'neutral'
            
            return {
                'sentiment_label': sentiment_label,
                'sentiment_score': abs(scores['compound']),
                'compound_score': scores['compound'],
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu'],
                'text': text,
                'method': 'text_vader'
            }
        except:
            return None
    
    def _combine_sentiments(self, audio_sentiment, text_sentiment):
        """Combine audio and text sentiment for more robust results"""
        if not text_sentiment:
            return audio_sentiment
        
        # Weight text sentiment higher (usually more accurate)
        text_weight = 0.7
        audio_weight = 0.3
        
        # Convert sentiment labels to numeric
        label_to_num = {'negative': -1, 'neutral': 0, 'positive': 1}
        num_to_label = {-1: 'negative', 0: 'neutral', 1: 'positive'}
        
        audio_num = label_to_num[audio_sentiment['sentiment_label']]
        text_num = label_to_num[text_sentiment['sentiment_label']]
        
        # Weighted combination
        combined_num = audio_num * audio_weight + text_num * text_weight
        
        # Convert back to label
        if combined_num > 0.2:
            combined_label = 'positive'
        elif combined_num < -0.2:
            combined_label = 'negative'
        else:
            combined_label = 'neutral'
        
        combined_score = (audio_sentiment['sentiment_score'] * audio_weight + 
                         text_sentiment['sentiment_score'] * text_weight)
        
        return {
            'sentiment_label': combined_label,
            'sentiment_score': combined_score,
            'audio_contribution': audio_weight,
            'text_contribution': text_weight,
            'method': 'combined'
        }
    
    def analyze_speaking_style(self, audio_data, sr=None):
        """Analyze speaking style and engagement"""
        if sr is None:
            sr = self.sr
        
        features = self.extract_fast_features(audio_data, sr)
        
        # Extract key features
        f0_mean = features.get('F0semitoneFrom27.5Hz_sma3nz_amean', 150)
        f0_std_norm = features.get('F0semitoneFrom27.5Hz_sma3nz_stddevNorm', 0.1)
        f0_range = features.get('F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2', 40)
        energy_mean = features.get('loudness_sma3_amean', 0.01)
        energy_std_norm = features.get('loudness_sma3_stddevNorm', 0.5)
        spectral_centroid = features.get('spectralCentroid_sma3_amean', 1500)
        
        speaking_rate = self._estimate_speaking_rate(audio_data, sr)
        
        style_characteristics = []
        style_scores = {}
        
        # 1. Expressiveness vs Monotone
        if f0_range > 60 and f0_std_norm > 0.15:
            style_characteristics.append('expressive')
            style_scores['expressiveness'] = min(1.0, (f0_range / 100 + f0_std_norm * 5) / 2)
        elif f0_range < 30 and f0_std_norm < 0.08:
            style_characteristics.append('monotone')
            style_scores['expressiveness'] = 0.2
        else:
            style_scores['expressiveness'] = 0.5
        
        # 2. Energy level
        if energy_mean > 0.05:
            style_characteristics.append('loud/assertive')
            style_scores['energy_level'] = min(1.0, energy_mean * 20)
        elif energy_mean < 0.02:
            style_characteristics.append('soft_spoken')
            style_scores['energy_level'] = 0.3
        else:
            style_scores['energy_level'] = 0.5
        
        # 3. Speaking rate
        if speaking_rate > 3.5:
            style_characteristics.append('fast_paced')
            style_scores['rate_energy'] = 0.8
        elif speaking_rate < 1.5:
            style_characteristics.append('deliberate/slow')
            style_scores['rate_energy'] = 0.3
        else:
            style_characteristics.append('normal_paced')
            style_scores['rate_energy'] = 0.6
        
        # 4. Articulation clarity
        if spectral_centroid > 1800:
            style_characteristics.append('clear_articulation')
            style_scores['articulation'] = min(1.0, spectral_centroid / 2000)
        elif spectral_centroid < 1200:
            style_characteristics.append('muffled/unclear')
            style_scores['articulation'] = 0.3
        else:
            style_scores['articulation'] = 0.6
        
        # 5. Overall engagement estimation
        engagement_score = (
            style_scores['expressiveness'] * 0.3 +
            style_scores['energy_level'] * 0.3 +
            style_scores['rate_energy'] * 0.2 +
            style_scores['articulation'] * 0.2
        )
        
        # Determine primary style
        if 'expressive' in style_characteristics and 'loud/assertive' in style_characteristics:
            primary_style = 'dynamic_engaging'
        elif 'monotone' in style_characteristics and 'soft_spoken' in style_characteristics:
            primary_style = 'calm_reserved'
        elif 'fast_paced' in style_characteristics:
            primary_style = 'energetic_rapid'
        elif 'deliberate/slow' in style_characteristics:
            primary_style = 'thoughtful_measured'
        else:
            primary_style = 'conversational'
        
        return {
            'primary_style': primary_style,
            'characteristics': style_characteristics,
            'style_scores': style_scores,
            'engagement_score': engagement_score,
            'engagement_level': 'high' if engagement_score > 0.7 else 'medium' if engagement_score > 0.4 else 'low',
            'speaking_rate': speaking_rate,
            'features': features
        }
    
    def detect_fillers(self, audio_data, sr=None, use_asr=True):
        """Detect filler words and disfluencies"""
        if sr is None:
            sr = self.sr
        
        filler_result = {
            'audio_fillers': self._detect_audio_fillers(audio_data, sr),
            'text_fillers': None,
            'combined_count': 0
        }
        
        # Try ASR-based filler detection if available
        if use_asr and WHISPER_AVAILABLE:
            try:
                result = self.whisper_model.transcribe(audio_data)
                text = result['text'].strip()
                
                if text:
                    filler_result['text_fillers'] = self._detect_text_fillers(text)
            except Exception as e:
                print(f"⚠️ ASR filler detection failed: {e}")
        
        # Combine results
        audio_count = filler_result['audio_fillers']['filler_count']
        text_count = filler_result['text_fillers']['filler_count'] if filler_result['text_fillers'] else 0
        
        # Use higher count (more reliable)
        filler_result['combined_count'] = max(audio_count, text_count)
        
        duration = len(audio_data) / sr
        filler_result['filler_rate_per_minute'] = (filler_result['combined_count'] / duration) * 60
        
        return filler_result
    
    def _detect_audio_fillers(self, audio_data, sr):
        """Detect fillers using audio-only approach"""
        try:
            # Find short, low-energy segments
            energy = librosa.feature.rms(y=audio_data, hop_length=256)[0]
            frame_duration = 256 / sr
            
            potential_fillers = []
            
            # Look for short segments with specific characteristics
            for i in range(len(energy) - 20):  # 20-frame windows
                window_energy = energy[i:i+20]
                window_duration = 20 * frame_duration
                
                # Filler characteristics: 0.1-0.6s, low but not silent energy
                if (0.1 <= window_duration <= 0.6 and 
                    0.005 < np.mean(window_energy) < 0.03 and
                    np.std(window_energy) < 0.005):
                    
                    start_time = i * frame_duration
                    end_time = (i + 20) * frame_duration
                    potential_fillers.append({
                        'start': start_time,
                        'end': end_time,
                        'duration': window_duration,
                        'confidence': 0.6
                    })
            
            # Merge overlapping detections
            merged_fillers = self._merge_overlapping_segments(potential_fillers)
            
            return {
                'filler_count': len(merged_fillers),
                'fillers': merged_fillers,
                'method': 'audio_based'
            }
        except:
            return {'filler_count': 0, 'fillers': [], 'method': 'audio_based'}
    
    def _detect_text_fillers(self, text):
        """Detect fillers from transcript"""
        import re
        
        filler_patterns = [
            r'\buh+\b', r'\bum+\b', r'\bah+\b', r'\ber+\b',
            r'\blike\b', r'\byou know\b', r'\bi mean\b',
            r'\bwell\b', r'\bso\b'
        ]
        
        fillers_found = []
        total_count = 0
        
        for pattern in filler_patterns:
            matches = re.finditer(pattern, text.lower())
            for match in matches:
                fillers_found.append({
                    'word': match.group(),
                    'start_char': match.start(),
                    'end_char': match.end()
                })
                total_count += 1
        
        return {
            'filler_count': total_count,
            'fillers': fillers_found,
            'text': text,
            'method': 'text_based'
        }
    
    def _merge_overlapping_segments(self, segments):
        """Merge overlapping time segments"""
        if not segments:
            return []
        
        # Sort by start time
        segments.sort(key=lambda x: x['start'])
        
        merged = []
        current = segments[0].copy()
        
        for next_seg in segments[1:]:
            if next_seg['start'] <= current['end'] + 0.1:  # 0.1s tolerance
                # Merge
                current['end'] = max(current['end'], next_seg['end'])
                current['duration'] = current['end'] - current['start']
            else:
                merged.append(current)
                current = next_seg.copy()
        
        merged.append(current)
        return merged
    
    def comprehensive_analysis(self, audio_file_path):
        """Run all analyses on audio file"""
        print(f"🎵 Comprehensive Audio Analysis: {audio_file_path}")
        print("=" * 60)
        
        # Load audio
        try:
            audio_data, sr = librosa.load(audio_file_path, sr=self.sr)
        except Exception as e:
            print(f"❌ Error loading audio: {e}")
            return None
        
        print(f"✅ Audio loaded: {len(audio_data)} samples, {len(audio_data)/sr:.2f}s")
        
        # Run all analyses
        results = {}
        
        try:
            print("🎭 Analyzing emotions...")
            results['emotions'] = self.analyze_emotions(audio_data, sr)
        except Exception as e:
            print(f"❌ Emotion analysis failed: {e}")
            results['emotions'] = None
        
        try:
            print("🕵️ Detecting deception...")
            results['deception'] = self.detect_deception(audio_data, sr)
        except Exception as e:
            print(f"❌ Deception analysis failed: {e}")
            results['deception'] = None
        
        try:
            print("💪 Analyzing confidence...")
            results['confidence'] = self.analyze_confidence(audio_data, sr)
        except Exception as e:
            print(f"❌ Confidence analysis failed: {e}")
            results['confidence'] = None
        
        try:
            print("😊 Analyzing sentiment...")
            results['sentiment'] = self.analyze_sentiment(audio_data, sr)
        except Exception as e:
            print(f"❌ Sentiment analysis failed: {e}")
            results['sentiment'] = None
        
        try:
            print("🎤 Analyzing speaking style...")
            results['speaking_style'] = self.analyze_speaking_style(audio_data, sr)
        except Exception as e:
            print(f"❌ Speaking style analysis failed: {e}")
            results['speaking_style'] = None
        
        try:
            print("🤔 Detecting fillers...")
            results['fillers'] = self.detect_fillers(audio_data, sr)
        except Exception as e:
            print(f"❌ Filler detection failed: {e}")
            results['fillers'] = None
        
        # Generate comprehensive report
        self.print_comprehensive_report(results)
        
        return results
    
    def print_comprehensive_report(self, results):
        """Print comprehensive analysis report"""
        print("\n" + "=" * 60)
        print("📊 COMPREHENSIVE AUDIO PSYCHOLOGY REPORT")
        print("=" * 60)
        
        # Emotions
        if results.get('emotions'):
            emotion_data = results['emotions']
            print(f"\n🎭 EMOTION ANALYSIS:")
            print(f"   Primary Emotion: {emotion_data['primary_emotion'].upper()}")
            print(f"   Confidence: {emotion_data['confidence']:.1%}")
            print(f"   Valence: {emotion_data['valence']:.2f} (negative ← → positive)")
            print(f"   Arousal: {emotion_data['arousal']:.2f} (calm ← → excited)")
            
            # Top 3 emotions
            top_emotions = sorted(emotion_data['emotion_scores'].items(), 
                                key=lambda x: x[1], reverse=True)[:3]
            print(f"   Top 3 Emotions: {', '.join([f'{e}({s:.1%})' for e, s in top_emotions])}")
        
        # Deception
        if results.get('deception'):
            deception_data = results['deception']
            print(f"\n🕵️ DECEPTION ANALYSIS:")
            print(f"   Assessment: {'DECEPTIVE' if deception_data['is_deceptive'] else 'TRUTHFUL'}")
            print(f"   Probability: {deception_data['deception_probability']:.1%}")
            print(f"   Confidence: {deception_data['confidence']:.1%}")
            if deception_data['indicators']:
                print(f"   Key Indicators: {len(deception_data['indicators'])}")
                for indicator in deception_data['indicators'][:2]:  # Top 2
                    print(f"     • {indicator}")
        
        # Confidence
        if results.get('confidence'):
            confidence_data = results['confidence']
            print(f"\n💪 CONFIDENCE ANALYSIS:")
            print(f"   Level: {confidence_data['confidence_level'].replace('_', ' ').upper()}")
            print(f"   Score: {confidence_data['overall_confidence_score']:.2f}/1.0")
            
            # Top components
            components = confidence_data['confidence_components']
            top_components = sorted(components.items(), key=lambda x: x[1], reverse=True)[:3]
            strengths = [f"{k.replace('_', ' ')}({v:.2f})" for k, v in top_components]
            print(f"   Strengths: {', '.join(strengths)}")
        
        # Sentiment
        if results.get('sentiment'):
            sentiment_data = results['sentiment']['combined_sentiment']
            print(f"\n😊 SENTIMENT ANALYSIS:")
            print(f"   Sentiment: {sentiment_data['sentiment_label'].upper()}")
            print(f"   Score: {sentiment_data['sentiment_score']:.2f}")
            print(f"   Method: {sentiment_data['method']}")
        
        # Speaking Style
        if results.get('speaking_style'):
            style_data = results['speaking_style']
            print(f"\n🎤 SPEAKING STYLE:")
            print(f"   Primary Style: {style_data['primary_style'].replace('_', ' ').upper()}")
            print(f"   Engagement: {style_data['engagement_level'].upper()} ({style_data['engagement_score']:.2f})")
            print(f"   Speaking Rate: {style_data['speaking_rate']:.1f} units/sec")
            if style_data['characteristics']:
                print(f"   Characteristics: {', '.join(style_data['characteristics'])}")
        
        # Fillers
        if results.get('fillers'):
            filler_data = results['fillers']
            print(f"\n🤔 FILLER ANALYSIS:")
            print(f"   Filler Count: {filler_data['combined_count']}")
            print(f"   Rate: {filler_data['filler_rate_per_minute']:.1f} per minute")
            
            # Interpretation
            rate = filler_data['filler_rate_per_minute']
            if rate > 15:
                filler_assessment = "High (nervous/unprepared)"
            elif rate > 8:
                filler_assessment = "Moderate (normal conversation)"
            elif rate > 3:
                filler_assessment = "Low (prepared/confident)"
            else:
                filler_assessment = "Very Low (highly prepared)"
            print(f"   Assessment: {filler_assessment}")
        
        # Summary Insights
        print(f"\n💡 KEY INSIGHTS:")
        insights = self._generate_insights(results)
        for i, insight in enumerate(insights, 1):
            print(f"   {i}. {insight}")
        
        print("=" * 60)
    
    def _generate_insights(self, results):
        """Generate key insights from combined analysis"""
        insights = []
        
        # Emotional-confidence correlation
        if results.get('emotions') and results.get('confidence'):
            emotion = results['emotions']['primary_emotion']
            conf_level = results['confidence']['confidence_level']
            
            if emotion in ['happy', 'calm'] and conf_level in ['high', 'very_high']:
                insights.append("Positive emotional state with high confidence suggests good mental state")
            elif emotion in ['angry', 'fearful'] and conf_level in ['low', 'very_low']:
                insights.append("Negative emotion with low confidence indicates potential stress")
        
        # Deception-emotion correlation
        if results.get('deception') and results.get('emotions'):
            is_deceptive = results['deception']['is_deceptive']
            emotion = results['emotions']['primary_emotion']
            
            if is_deceptive and emotion in ['fearful', 'angry']:
                insights.append("Deception indicators with stress emotions suggest high cognitive load")
            elif not is_deceptive and emotion in ['calm', 'happy']:
                insights.append("Truthful speech patterns with positive emotions indicate authenticity")
        
        # Style-confidence correlation
        if results.get('speaking_style') and results.get('confidence'):
            engagement = results['speaking_style']['engagement_level']
            confidence = results['confidence']['confidence_level']
            
            if engagement == 'high' and confidence in ['high', 'very_high']:
                insights.append("High engagement with high confidence indicates strong communication skills")
            elif engagement == 'low' and confidence in ['low', 'very_low']:
                insights.append("Low engagement with low confidence suggests need for communication coaching")
        
        # Filler-confidence correlation
        if results.get('fillers') and results.get('confidence'):
            filler_rate = results['fillers']['filler_rate_per_minute']
            confidence = results['confidence']['confidence_level']
            
            if filler_rate > 10 and confidence in ['low', 'very_low']:
                insights.append("High filler rate with low confidence indicates nervousness or lack of preparation")
            elif filler_rate < 5 and confidence in ['high', 'very_high']:
                insights.append("Low filler rate with high confidence suggests well-prepared, composed speaker")
        
        if not insights:
            insights.append("Analysis completed - see individual sections for detailed results")
        
        return insights

# Example usage and demo
if __name__ == "__main__":
    # Initialize the comprehensive analyzer
    analyzer = ComprehensiveAudioAnalyzer()
    
    print("🎵 Fast Audio Psychology Analyzer Initialized")
    print("\n📚 Available Analysis:")
    print("   🎭 Emotions (8 types + valence/arousal)")
    print("   🕵️ Lie/Deception Detection") 
    print("   💪 Confidence Analysis")
    print("   😊 Sentiment Analysis")
    print("   🎤 Speaking Style & Engagement")
    print("   🤔 Filler Word Detection")
    
    print("\n⚡ Optimized for Speed:")
    if OPENSMILE_AVAILABLE:
        print("   ✅ openSMILE (eGeMAPS features)")
    else:
        print("   ⚠️ openSMILE not available, using librosa fallback")
    
    if WHISPER_AVAILABLE:
        print("   ✅ Whisper ASR (text sentiment & fillers)")
    else:
        print("   ⚠️ Whisper not available, using audio-only methods")
    
    if VADER_AVAILABLE:
        print("   ✅ VADER sentiment analysis")
    else:
        print("   ⚠️ VADER not available, using basic sentiment mapping")
    
    print("\n🚀 Usage:")
    print("   result = analyzer.comprehensive_analysis('job noise.mp3')")
    
    # Test with demo audio file if provided
    result = analyzer.comprehensive_analysis('job noise.mp3')

    print(result)
    
    print("\n✅ Ready for comprehensive audio psychology analysis!")