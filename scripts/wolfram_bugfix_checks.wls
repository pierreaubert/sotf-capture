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

Print["FAILURES: ", failures];
Exit[If[failures == 0, 0, 1]];
