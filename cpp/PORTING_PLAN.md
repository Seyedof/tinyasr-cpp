# Native C++20 migration plan

Goal: no Rust/Python dependency, no external inference runtime; logically identical to upstream TinyASR v10 including model compatibility, language-specific output, timestamps, event formats, streaming and file transcription, LID, context, and optional paragraphing. Preserve CPU and memory characteristics; all must be verified before declaring one-to-one parity.

| Module | Source | Status |
|---|---|---|
| Filterbank (Kaldi log-mel, reflect padding, FFT) | src/fbank.rs | Native C++ implemented and compared to actual Rust output |
| ONNX protobuf Tensor initializers/subgraphs | src/onnx.rs | Native C++ implemented; exercised with real Silero model and malformed input |
| Silero VAD v5/v6 state, STFT, convolution, LSTM | src/vad.rs | Native scalar C++ implemented; tested v6 model as described below; v5 not separately tested |
| TZF1Ã¢â‚¬â€œTZF7 container reader and integer codes/FP16 storage | src/model.rs: weight section | Native C++ implemented; real Persian TZF7 + corruption tests; older models not separately exercised |
| CPU kernels, int4/int8 GEMM and SIMD | src/kernels.rs | Native scalar linear/GEMM including int8 and split int16 activation precision; int4/int8 scalar parity verified; SSE2 packed dot kernel tested and NEON path added; AVX2/AVX512 and target-specific tuning pending |
| Greedy Zapformer decoder and TDT/RNN-T joiner | src/model.rs | Native greedy Zapformer and Zipformer2, selected-language vocabulary filtering, TDT/RNN-T and optional LSTM. Real Persian and tr-az models tested. EOU probability head, beam/context and integrated segmentation implemented; file and live event parity measured on Persian fixture |
| Zapformer encoder | src/zapformer.rs | Native scalar encoder, exact Persian full-context and causal attention outputs on fixture |
| Zipformer2 encoder | src/model.rs: encoder | Native scalar full and cached-streaming encoder; tested Turkish/Azerbaijani model |
| Context phrase bias | src/context.rs | Native BPE graph and bias/refund implemented, unit tests pass and actual English context-biased file beam=4 parity verified |
| Unicode word extraction, timed units, text normalization | src/text.rs | Native Unicode 18 C++ tables; timed words, Chinese/Khmer units, capitalization, quotes, spans and text rules; smoke tested, extensive language parity corpus pending |
| Session streaming, pause, EOU and file transcription | src/session.rs, src/file.rs | Bounded raw streaming tokens for both architectures tested against upstream; native incremental 40ms VAD flags and pause compression implemented. Native high-level file and session orchestration implemented. 27 push/finish calls and six live events match exactly on Persian fixture; earlier timing mismatch traced to reference harness sequencing |
| Paragraph model and punctuation | src/tinypar.rs | Native TPAR4 model, features, transformer, full and incremental formatting integrated; English/Persian probabilities and break sequence match reference, long-audio Replace parity pending |
| Language ID and VAD-based language selection | src/lid | Native TLID v1, fast/exact prediction, VAD ranges, resampling and language restrictions implemented; fast-mode Persian fixture all 79 probabilities match, maximum probability deviation 0 at nine-digit output precision; fast and exact mode match all 79 probabilities, further multilingual corpus pending |
| Thread scheduling, pools, SIMD optimization | src/par.rs, src/pool.rs, src/kernels.rs | Lazy native pool + host callback, deterministic rows and shared immutable language weights; packed SSE2/NEON integer dot kernel; ARM runtime, affinity/spin/wake tuning and scratch pools pending |
| Native public API / CLI | include/tinyasr.h, include/tinylid.h, src/ffi.rs | C++ Recognizer + CLI for both architectures and selected language, raw stream and full context; native file/live lifecycle implemented, native C ABI symbols exported, serial behavior and LID available; TinyPar, native worker and host callbacks integrated; all 39 non-WASM C symbols verified; optional reference adapter exists |
| Android/iOS/Windows/Linux/macOS cross-target verification, WASM | Upstream web and integration docs | Pending; Windows x64 tested only |

## Acceptance gates

1. Freeze the exact upstream commit and model artifact hashes; build Rust only as a reference in regression tests.
2. For every native module, compare numerical outputs (record tolerances; investigate outliers) and malformed file behavior, using representative multilingual models.
3. Compare exact transcript text, timestamp sequence, join flags, event ordering, punctuation, low-CPU behavior, context and LID on the same audio/model data. Include Persian, Latin, right-to-left and unspaced languages, silent/noisy audio, very long recordings, and multilingual model variants.
4. Ensure the native library is linked without Rust symbols. Add mobile and desktop native tests, memory/size/performance benchmarks (including quantized CPU kernels), fuzz malformed files, and verify thread-safety/lifetime. Expose C ABI for mobile and C++ RAII client interface once the native recognition path is in place.
5. Once all gates pass, retire the optional adapter as the application inference path. Keep Rust only as a test oracle. No replacement of any existing production integration until then.

## Initial test run (Windows x64, MSVC 19.43)

- Native-only C++ smoke suite: Fbank, malformed ONNX, TZF truncated and real file/memory parity.
- Synthetic 2s audio (32,000 float samples): Fbank 16,000 values, max absolute error 0; stateful Silero VAD 62 chunks, max absolute error 0.00000629947 against upstream.
- Real licensed Persian clip, 37,151 samples: Fbank 18,560 values, max absolute error 0; stateful Silero VAD 72 chunks, max absolute error 0.0000284314 against upstream.
- Real Persian model: 570 tensor metadata and representative values, all 1,056 vocabulary pieces, 43 integer settings, 3 text settings. Native disk reader, memory reader and independent format oracle digest all match `c4df92d9ea5b9b80`.
- Portable int4/int8 GEMM on deterministic mixed 13x48 matrices and 5 activation rows matches actual upstream scalar kernel exactly: 130 outputs, max absolute error 0. Split int16 activation mode improves approximation to float on the test fixture; exact upstream wide parity and SIMD still pending.
- Actual Persian Zapformer encoder, full 2.32-second utterance: exact 56 × 512 outputs both full-context and chunk-masked modes, maximum absolute error 0 and relative L2 0 after implementing upstream eight-lane reduction order, scalar int8/SSE2 reference. This is fixture-level numerical parity, not proof for every model/architecture.
- **Pure native greedy speech recognition** from actual Persian clip: text `سلام.` with token IDs and encoder frame positions exactly matching upstream raw beam=1 (`70@24`, `547@32`, `5@40`). Maximum log-probability difference about 0.0000013. Native scalar C++ inference 3.73s on a 2.32s recording on this Windows x64 laptop (model loading excluded). Raw greedy mode is NOT equivalent to high-level file/session API with EOU head, beam and formatting.
- Native multilingual tr-az Zipformer2 model, same Persian spoken salām fixture (cross-language recognition test, not Turkish/Azeri WER): selected Turkish output `Selam.`, Azerbaijani `Salam.`; each matches all four upstream greedy token IDs/frame positions and text, max logp errors 0.0000044 and 0.00000544 respectively (~2.8–2.9s scalar native).
- Native raw streaming: Persian 4 tokens including EOU id 12, exact token IDs/frame positions/text, max logp difference 0.0000032. Azerbaijani 3 streaming tokens exact, max 0.000000014. Persian scalar streaming is currently slower than real time (~26.64s on 2.32s audio including tail flush); SIMD optimization remains essential.
- Native 40ms VAD flags 59/59 matched on Persian clip after arbitrary chunking and final padding; 18 voiced. Native pause compression and Unicode tests (Persian, Chinese, Khmer rules, Thai, Russian, Korean, Greek normalization) run in the default CTest suite. 5/5 tests passed.
- Optional upstream-backed adapter produced the same file and streaming JSON as direct C API with Persian speech. Output: `Ã˜Â³Ã™â€žÃ˜Â§Ã™â€¦.` with timestamps 0.68Ã¢â‚¬â€œ0.88s. This demonstrates the adapter, NOT pure C++ transcription.

The parity fixture audio and large model files are kept outside Git. The native build itself requires only a C++20 compiler. CI configuration is manual dispatch; repository Actions disabled while GitHub quota is constrained.

## High-level checkpoint

- C++ file transcription: Persian single-utterance beam 1 / beam 4 and two-utterance beam 4, plus Azerbaijani beam 4, matched upstream timed words on the available fixtures.
- Native live session comparison on the Persian clip reproduced the commit text but observed an 80ms timestamp mismatch (native 0.68–0.88s, Rust 0.76–0.96s). This was a reference test harness evaluation-order issue, resolved as described below.
- C++ context graph unit tests added.

- Native C ABI smoke tests verify null objects, corrupted data, strict language requirements and lifetime. Real Persian model/file output after freeing model handle: same text and 0.68–0.88 seconds. C ABI threading switches now implemented; TinyPar originally rejected unsupported use; now real binding is tested. Native C++ only build 8/8 smoke tests passed.

- Native TinyPar official model (809,036 bytes) compared to upstream: max probability difference 2.9e-8 on English and Persian ten-sentence samples, exact paragraph break sequences 00000200000 / 00000002000. C ABI with actual TPAR4 attached successfully transcribed the short Persian audio. Pure native CTest 9/9 passed.

- Native pool and host callback regression, 10/10 CTest. Integer SSE2 dot product exact against the original 130-value oracle. Four native workers: 4.38s serial to 1.26s (scalar), 0.88s with SSE2 packed dot. Shared native language model loaded eight official TZF packs and all 26 codes, with equivalent per-language masking / model metadata. CMake-installed independent consumer built/ran; dumpbin verifies all 39 non-WASM C ABI symbols are present; no Rust linked.
- Independent direct upstream Rust live-session debug confirmed final beam IDs/frames and frozen word timestamp 0.68–0.88s exactly match native. Previously built C ABI reference still returned 0.76–0.96s; tracing revealed it was supplied 1600 extra samples by chained Finish/Push evaluation in the oracle harness. Explicitly sequencing these calls corrected parity.

- Full pinned manifest matrix: all 37/37 TZF packs, 94 declared language/dialect codes and 98 model codes, loaded, shared language selection, and actual native inference succeeded. Report includes model SHA-256 values, tests/MODEL_MATRIX.json. Cross-language fixture is not a WER or known-language accuracy validation.
- TinyLID corrected exact scalar attention, softmax order, logarithm: 79/79 probabilities match upstream C ABI at nine-digit output precision, maximum deviation 0.0 on Persian clip.

- Final native Persian live test: 27 push/finish calls, all six events and timestamps match the upstream C ABI after explicitly sequencing Finish/Push in the reference CLI (the earlier test inadvertently decoded 61 rather than 59 frames). TinyLID fast and exact modes both matched all 79 float outputs with zero deviation at nine-digit print precision.

- English actual synthetic audio (SAPI, local only) compared against upstream raw greedy on en-fa (35 exact tokens, max logp difference 6.9e-6) and en-ru-uk (36 exact tokens, 1.716e-5). Context-biased English beam=4 file path matched all 15 timed words and one output piece.

## Remaining acceptance work

- Mobile/ARM64, Linux, macOS and WebAssembly compilation/runtime validation: CI jobs are prepared, but Windows x64 only is locally verified. Android NDK and iOS SDK were unavailable; no phone installation or unrelated device changes.
- Legacy TZF1–6 and Silero VAD v5 were implemented from the documented formats but not individually tested with official archived artifacts.
- Long-running/large file and session corpus, actual paragraph Replace event end-to-end on lengthy speech, varied noise and microphone conditions, and broader same-language WER are still unverified.
- Performance is acceptable for desktop experiments, not yet certified for mobile. Native thread pool and packed SSE2/NEON integer kernels are implemented; optimized AVX2/AVX512, ARM dotprod/i8mm, dynamic quantized attention, platform CPU affinity/wake tuning and reusable scratch pools are not identical to the Rust implementation.
- Do not claim full production equivalence across all architectures and all audio simply from the above fixture-level parity.

- Final fresh native-only build: 10/10 CTest passed. Optimized Persian 2.32-second fixture: one worker 1.972s, four workers 0.620s, raw streaming including flush 4.981s. Static archive 5,025,792 bytes vs Rust oracle archive 18,462,932 bytes; model artifacts are separate and archive sizes are not app sizes.
