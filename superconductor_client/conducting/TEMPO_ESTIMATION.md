# Tempo Estimation of the Generated Music

MRT2 has no tempo input, so the server measures the tempo of the audio MRT2 produces
(`model_bpm`) and time-stretches it toward the conductor's target
(`speed = target / model_bpm`). The measurement is done by `TempoEstimator` in
`superconductor_server/tempo.py`.

## Method

The technique is **autocorrelation of the onset-strength (spectral-flux) envelope over a
sliding 8 s window, recomputed every second, with a log-Gaussian tempo prior and a median
over the last 5 estimates**: the standard signal-processing approach from music
information retrieval, not a learned model. Each window's envelope is autocorrelated with
itself; consecutive windows are only combined by the median.

The standard steps are librosa calls. The steps librosa has no identical version of are a
few lines of numpy, so the results are the same as librosa's building blocks with these
exact parameters, not those of `librosa.feature.tempo`.

| Stage | Technique | Implementation | Reference |
|---|---|---|---|
| Spectrogram | STFT, 512-sample symmetric Hann, hop 64, no padding | `librosa.stft(window=np.hanning(512), center=False)` | |
| Onset detection | Spectral flux on `log1p(100 * \|X\|)`, summed over frequency | `librosa.onset.onset_strength(S=..., lag=1, max_size=1, center=False, aggregate=np.sum)[1:]` | Bello et al. 2005, *A Tutorial on Onset Detection in Music Signals* |
| Loudness trend removal | Subtract a 0.5 s moving mean | numpy (`detrend=True` is a different filter) | |
| Periodicity | Autocorrelation of the onset envelope | `librosa.autocorrelate`, `librosa.tempo_frequencies` | Ellis 2007, *Beat Tracking by Dynamic Programming* |
| Octave choice | Log-Gaussian tempo weighting, 60–200 BPM | numpy | Ellis 2007 (centre 120 BPM, width 1.4 octaves; here 110 BPM, 1 octave) |
| Refinement | Parabolic interpolation between lags | numpy | |
| Smoothing | Median of the last 5 estimates | numpy | |

`librosa.feature.tempo(start_bpm=110, std_bpm=1, max_tempo=200)` was compared and is not
equivalent: it averages a framewise tempogram, has no sub-lag refinement or 60 BPM floor,
and on some MRT2 clips picks a different peak (e.g. 144 vs 83 BPM).

## Steps

Run once per second of generated audio, on the most recent 8 s:

1. **Preprocess.** The 48 kHz stereo model output is mixed to mono and downsampled 4x to
   12 kHz by averaging each 4 samples (not `librosa.resample`), then kept in an 8 s ring
   buffer.
2. **Spectrogram.** FFTs of 512-sample (43 ms) Hann-windowed frames, hop 64 samples (5 ms).
3. **Onset envelope (spectral flux).** `log1p(100 * |X|)`, then the frame-to-frame
   difference, keeping only increases, summed over frequency. The value is large where
   notes or hits begin. A ~0.5 s moving average is subtracted so slow loudness changes
   do not count as onsets.
4. **Autocorrelation.** Computed by FFT, evaluated over lags covering 60–200 BPM.
5. **Tempo prior.** Each lag's autocorrelation is multiplied by
   `exp(-0.5 * (log2(bpm / 110) / 1.0)^2)`, a mild preference for tempos near 110 BPM.
   This settles the ambiguity between a tempo and its half or double.
6. **Pick and refine.** The highest-scoring lag is refined by parabolic interpolation:
   `bpm = 60 * (12000 / 64) / lag`.
7. **Smooth.** `model_bpm` is the median of the last 5 estimates, so one bad window
   does not change it.

At least 4 s of audio is needed before the first estimate. Until then the stretch
speed is not changed.

## Two instances

| Instance | Input | Reported as | Use |
|---|---|---|---|
| `_model` | MRT2's raw output | `model_bpm` | sets the speed (`target / model_bpm`) |
| `_output` | stretched audio the listener hears | `measured_output_bpm` | check against `heard_bpm = model_bpm * speed` |

Both are visible in `GET /tempo/status` on the server (port 9000).

## Related, but separate

`BeatGrid` (also in `tempo.py`) finds beat phase with a comb over beat offsets
(in the spirit of Scheirer 1998) and meter/downbeat by voting on beat accents.
It reuses the same librosa spectrogram and onset envelope. Its chroma maps each FFT bin
between 200 and 3000 Hz to its nearest pitch class (`librosa.fft_frequencies`,
`librosa.hz_to_midi`); `librosa.feature.chroma_stft` uses a soft filterbank over all
frequencies and is not equivalent. `TempoEstimator` itself uses only autocorrelation.

`Stretcher`, the time-stretcher, is a hand-written streaming WSOLA in numpy; no library
is used for it.

## Limitations

- Assumes a roughly steady tempo within the 8 s window.
- Can report half or double the true tempo, especially for music far from 110 BPM.
  The controller folds the speed ratio by x1/2 or x2 toward 1, which hides this for
  speed control, but `model_bpm` itself may be off by a factor of 2.
- Music without clear onsets (pads, drones, sustained textures) gives a weak
  autocorrelation peak and a less reliable estimate.
