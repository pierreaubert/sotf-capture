(* Analytic oracles for the Rust regression tests added in the bug-fix pass.
   Run: wolframscript -file scripts/wolfram_bugfix_checks.wls
   Each check prints PASS/FAIL; exit code is nonzero on any FAIL. *)

failures = 0;
check[name_, ok_] := (
  Print[name, ": ", If[TrueQ[ok], "PASS", "FAIL"]];
  If[!TrueQ[ok], failures++];
);
near[a_, b_, tol_] := Abs[N[a] - N[b]] <= tol;

(* 1. Two-take average with relative delay D samples is a comb filter
      |H(f)| = |Cos[Pi f D / sr]|; D=2, sr=48000 nulls 12000 Hz exactly.
      (refine_fractional_lag pre-fix returned +2 on silence/noise windows.) *)
h[f_, d_, sr_] := Abs[(1 + Exp[-2 Pi I f d/sr])/2];
check["comb identity |H|=|Cos[Pi f D/sr]|",
  FullSimplify[h[f, d, sr]^2 == Cos[Pi f d/sr]^2, {f > 0, d > 0, sr > 0}]];
check["comb null at 12kHz, D=2, sr=48k", h[12000, 2, 48000] == 0];
check["comb unity at D=0", h[12000, 0, 48000] == 1];

(* 2. THD relative to fundamental: harmonic_distortion_db curves are
      ABSOLUTE 20 Log10|Hk| (math-dsp compute_thd_from_ir). Relative THD
      must divide by |H1|^2. H1=-20, H2=H3=-40 (absolute dB):
      correct = 10 Log10[(10^-4 + 10^-4)/10^-2]; old code omitted /|H1|^2. *)
rel = 10 Log10[(10^(-40/10) + 10^(-40/10))/10^(-20/10)];
old = 10 Log10[10^(-40/10) + 10^(-40/10)];
check["THD relative value -16.9897 dB", near[rel, -16.989700043360187, 10^-9]];
check["THD old absolute value -36.9897 dB", near[old, -36.98970004336019, 10^-9]];
check["THD error equals fundamental level (20 dB)", near[rel - old, 20, 10^-9]];
(* H4 alone at -20 dB absolute with H1 = 0 dB must give -20 dB THD
   (= 10 %), the same as the thd_percent fallback path. *)
check["THD H4-only consistency with percent path",
  near[10 Log10[10^(-20/10)/10^(0/10)], 20 Log10[10/100], 10^-12]];

(* 3. TwoTone with equal frequencies: peak is a1 + a2, not Max[a1, a2]. *)
check["TwoTone equal-freq peak = a1+a2",
  Maximize[{4/10 Sin[t] + 4/10 Sin[t], 0 <= t <= 2 Pi}, t][[1]] == 4/5];
check["TwoTone level error = 6.0206 dB",
  near[20 Log10[8/10] - 20 Log10[4/10], 20 Log10[2], 10^-12]];

(* 4. SPL offset formula offset = reported - 20 Log10[rms Sqrt[2]] has no
      clamp. rms = 10^-9, reported = 75: formula vs EPSILON-clamped value. *)
formula = 75 - 20 Log10[10^-9 Sqrt[2]];
clamped = 75 - 20 Log10[11920929/10^14]; (* f32::EPSILON = 2^-23 *)
check["SPL formula value 251.99 dB", near[formula, 251.9897000433602, 10^-6]];
check["SPL clamped value 213.47 dB", near[clamped, 213.4738366, 10^-4]];
(* sine crest identity behind the formula: RMS of A Sin = A/Sqrt[2] *)
check["sine RMS = A/Sqrt[2]",
  Integrate[(a Sin[t])^2, {t, 0, 2 Pi}]/(2 Pi) == a^2/2];

(* 5. Bass-weighted (octave) sweep span for 20-20000 Hz, bass rate 3 s/oct:
      zones [20,100) x1, [100,1000) x1/2, [1000,20000] x1/4 of the bass rate. *)
span = Log[2, 100/20]*3 + Log[2, 1000/100]*(3/2) + Log[2, 20000/1000]*(3/4);
check["octave sweep span 15.190122498158654 s", near[span, 15.190122498158654, 10^-12]];
check["octave sweep samples at 48k = 729126", Round[N[span]*48000] == 729126];
(* zone partition identity: weighted spans are contiguous for any band *)
check["log2 zone contiguity",
  FullSimplify[Log[2, 100/20] + Log[2, 1000/100] + Log[2, 20000/1000] == Log[2, 20000/20]]];

(* 6. Quantization SNR = 6.02 b + 1.76 dB (format ranking must grow with bits). *)
snr[b_] := 602/100 b + 176/100;
check["SNR 8/16/64 bit", {snr[8], snr[16], snr[64]} == {2496/50, 4904/50, 19352/50}];
check["SNR strictly increasing in bits", snr[8] < snr[16] < snr[24] < snr[32] < snr[64]];

(* 7. Synchronized sweep frame count (Novak): k = Round[f1 T / Log[f2/f1]],
      duration = (k/f1) Log[f2/f1]. f1 = 0.5 Hz must NOT be clamped to 1 Hz. *)
frames[f1_, f2_, t_, sr_] := Module[{lr = Log[f2/f1], k},
  k = Max[Round[f1 t/lr], 1]; Round[(k/f1) lr sr]];
check["sync sweep frames f1=0.5 (unclamped)", frames[1/2, 20000, 2, 48000] == 1017277];
check["sync sweep frames f1=20", frames[20, 20000, 3/2, 48000] == 66314];
check["clamped f1=1 would give the wrong 475367", frames[1, 20000, 2, 48000] == 475367];

(* 8. Synchronized sweep with a near-degenerate span: the generator uses
      the RAW f2 in k = Round[f1 T / Log[f2/f1]]. Clamping f2 to f1*1.001
      (predictor pre-fix) changes k and the frame count.
      f1=1, f2=1.0001 (exact f32 value), T=1 s, sr=48 kHz. *)
f2f32 = 1.00010001659393310546875; (* IEEE-754 binary32 nearest to 1.0001 *)
check["sync sweep narrow raw f2 frames = 48001", frames[1, f2f32, 1, 48000] == 48001];
check["sync sweep narrow clamped f2 frames = 47976 (wrong)", frames[1, 1001/1000, 1, 48000] == 47976];
check["sync sweep narrow k raw vs clamped",
  Round[1/Log[f2f32]] == 9999 && Round[1/Log[1001/1000]] == 1000];

(* 9. Bass-weighted sweep below 1 Hz: the generator clamps its start to
      1 Hz, so the span for a nominal 0.5-20000 Hz sweep at 3 s/oct is
      computed from 1 Hz. Using the raw 0.5 Hz start (session predictor
      pre-fix) overstates it by exactly bass * Log[2, 1/start] seconds. *)
spanFrom[start_] := Log[2, 100/start]*3 + Log[2, 1000/100]*(3/2) + Log[2, 20000/1000]*(3/4);
check["octave span from clamped 1 Hz", near[spanFrom[1], 28.15590678282074, 10^-9]];
check["octave span from raw 0.5 Hz (wrong)", near[spanFrom[1/2], 31.15590678282074, 10^-9]];
check["octave overstatement = bass * 1 octave = 3 s", near[spanFrom[1/2] - spanFrom[1], 3, 10^-12]];
check["octave clamped samples at 48k = 1351484", Round[N[spanFrom[1]]*48000] == 1351484];

(* 10. Hann fade-in w[i] = (1 - Cos[Pi i/N])/2 is exactly 0 at i=0, so
       preparation erases a Dirac impulse stored at sample 0: the played
       energy is amp^2 * w[0]^2 = 0 instead of amp^2. *)
w[i_, n_] := (1 - Cos[Pi i/n])/2;
check["Hann fade-in w[0] = 0", w[0, 960] == 0];
check["Dirac energy after fade-in = 0", (1/2)^2 w[0, 960]^2 == 0];
check["Dirac energy without fade = amp^2", (1/2)^2 == 1/4];

(* 11. True median vs upper median for even counts (impulsive-noise PMR).
      Block RMS {1,2,6,20} x 10^-3, max 20 x 10^-3: the upper median 6
      reports 20 Log10[20/6] = 10.46 dB (below the 12 dB warn), the true
      median 4 reports 20 Log10[20/4] = 13.98 dB (flags the take). *)
check["true median of {1,2,6,20} = 4", Median[{1, 2, 6, 20}] == 4];
check["PMR true median = 13.9794 dB", near[20 Log10[20/4], 13.979400086720375, 10^-9]];
check["PMR upper median = 10.4576 dB", near[20 Log10[20/6], 10.457574905606752, 10^-9]];
check["PMR verdict flips at the 12 dB warn", 20 Log10[20/6] < 12 < 20 Log10[20/4]];

(* 12. Median dilution by FFT zero-padding (probe SNR). Valid-lag
      envelope values {2,4,6,8} have median 5; padding the buffer with
      four near-zero lags (outside the recorded window) drags the
      median to 1, inflating any peak/median SNR by 20 Log10[5]. *)
check["median of valid lags = 5", Median[{2, 4, 6, 8}] == 5];
check["median after zero padding = 1", Median[{0, 0, 0, 0, 2, 4, 6, 8}] == 1];
check["SNR inflation from padding = 13.9794 dB", near[20 Log10[5/1], 13.979400086720375, 10^-9]];

(* 13. Mixed-reference relative TDOAs. Arrivals A=100, B=110, C=130:
      a complete repeat gives delays vs A (10, 30); a repeat missing A
      gives delays vs B (0, 20). The cross-repeat median (5, 25)
      belongs to no reference frame; the error is 5 samples =
      5/48000*343 m ~ 35.7 mm. *)
check["median of mixed-frame delays", {Median[{10, 0}], Median[{30, 20}]} == {5, 25}];
check["mixed-frame error = 5 samples", {10, 30} - {5, 25} == {5, 5}];
check["5 samples at 48 kHz ~ 35.73 mm", near[5/48000*343*1000, 35.72916666666667, 10^-9]];

(* 14. Difference of medians is not the median of differences (combined
      arrival evidence). Pairs (1000,900), (2000,1950), (3000,2800):
      differences {100,50,200} median 100, but median arrival 2000
      minus median reference 1950 = 50. *)
arr = {1000, 2000, 3000}; ref = {900, 1950, 2800};
check["median of paired differences = 100", Median[arr - ref] == 100];
check["difference of medians = 50", Median[arr] - Median[ref] == 50];

(* 15. Emitter-anchor units: measured travel is in raw (mic-clock)
      samples = ratio * stimulus samples. At 4000 ppm over a 3 m path
      at 48 kHz / 343 m/s, comparing against unscaled stimulus samples
      fabricates a (ratio-1) * 419.8 ~ 1.68 sample disagreement,
      beyond the 1-sample tolerance. *)
surveyed = 3/343*48000;
check["3 m surveyed travel ~ 419.825 samples", near[surveyed, 419.8250728862974, 10^-9]];
check["spurious disagreement at 4000 ppm ~ 1.679 samples",
  near[(4000/10^6)*surveyed, 1.6793002915451896, 10^-9]];

Print["FAILURES: ", failures];
Exit[If[failures == 0, 0, 1]];
