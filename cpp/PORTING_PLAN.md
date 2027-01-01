# Native C++20 migration plan

Goal: no Rust/Python dependency, no external inference runtime; logically identical to upstream TinyASR v10 including model compatibility, language-specific output, timestamps, event formats, streaming and file transcription, LID, context, and optional paragraphing. Preserve CPU and memory characteristics; all must be verified before declaring one-to-one parity.

| Module | Source | Status |
|---|---|---|
| Filterbank (Kaldi log-mel, reflect padding, FFT) | src/fbank.rs | Native C++ implemented and compared to actual Rust output |
| ONNX protobuf Tensor initializers/subgraphs | src/onnx.rs | Native C++ implemented; exercised with real Silero model and malformed input |
| Silero VAD v5/v6 state, STFT, convolution, LSTM | src/vad.rs | Native scalar C++ implemented; tested v6 model as described below; v5 not separately tested |
| TZF1Ã¢â‚¬â€œTZF7 container reader and integer codes/FP16 storage | src/model.rs: weight section | Native C++ implemented; real Persian TZF7 + corruption tests; older models not separately exercised |
| CPU kernels, int4/int8 GEMM and SIMD | src/kernels.rs | Native scalar linear/GEMM including int8 and split int16 activation precision; int4/int8 scalar parity verified; SIMD, attention and remaining primitives pending |
| Greedy Zapformer decoder and TDT/RNN-T joiner | src/model.rs | Native single-language prototype; actual Persian raw greedy token IDs/frame positions exactly matched. Multilingual filtering, EOU head, beam/context, older Zipformer2 and integrated segmentation pending |
| Zapformer encoder | src/zapformer.rs | Native scalar complete encoder, Persian model full/causal attention tested; numerical tolerance, not bit-identical |
| Context phrase bias | src/context.rs | Pending |
| Unicode word extraction, timed units, text normalization | src/text.rs | Pending |
| Session streaming, pause, EOU and file transcription | src/session.rs, src/file.rs | Pending |
| Paragraph model and punctuation | src/tinypar.rs | Pending |
| Language ID and VAD-based language selection | src/lid | Pending |
| Thread scheduling, pools, SIMD optimization | src/par.rs, src/pool.rs, src/kernels.rs | Pending |
| Native public API / CLI | include/tinyasr.h, include/tinylid.h, src/ffi.rs | C++ ZapRecognizer + CLI for single-language greedy Zapformer available; full upstream ABI and streaming/LID pending; optional reference adapter exists |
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
- Actual Persian Zapformer encoder: short fixture 6 × 512 output, relative L2 1.39%, max abs error 0.00118684. Full 2.32-second utterance: full-context 56 × 512, relative L2 1.56%, max abs error 0.00238821; chunk-masked 56 × 512, relative L2 1.84%, max abs error 0.00219243. Upstream scalar int8/SSE2 reference. Encoder activation differences arise in numeric/quantized stages; exact equivalence is not established.
- **Pure native greedy speech recognition** from actual Persian clip: text `سلام.` with token IDs and encoder frame positions exactly matching upstream raw beam=1 (`70@24`, `547@32`, `5@40`). Maximum log-probability difference ≈0.002801. Native scalar C++ inference 3.73s on a 2.32s recording on this Windows x64 laptop (model loading excluded). This is raw full-context greedy only; it is NOT equivalent to full file/session API with VAD, EOU, beam and formatting.
- Optional upstream-backed adapter produced the same file and streaming JSON as direct C API with Persian speech. Output: `Ã˜Â³Ã™â€žÃ˜Â§Ã™â€¦.` with timestamps 0.68Ã¢â‚¬â€œ0.88s. This demonstrates the adapter, NOT pure C++ transcription.

The parity fixture audio and large model files are kept outside Git. The native build itself requires only a C++20 compiler. CI configuration is manual dispatch; repository Actions disabled while GitHub quota is constrained.
