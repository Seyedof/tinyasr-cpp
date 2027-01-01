# TinyASR C++20 native migration

This fork deliberately preserves upstream `dkaraush/tinyasr` and Apache-2.0 licensing, pinned for this migration to `82df8aaa266baacd80f54f80459028dd24e55b31` (TinyASR API v10).

**Status: functional native C++20 port; production readiness not yet certified.** Pure C++ library implements model container, filterbank, ONNX, Silero VAD, native scalar/SSE2/NEON linear kernels, Zipformer2 and Zapformer encoders, full-context/raw-streaming greedy recognizer, selected-language output masks, incremental VAD flags, pause compression and Unicode timed word formatting. Persian, Turkish and Azerbaijani model output matches upstream on the fixture. It includes native file transcription, live sessions, end-of-turn head, beam search and context bias. Native live event lifecycle and timestamp parity verified on the Persian fixture; native TinyLID fast and exact predictions match all 79 probabilities exactly on one fixture; exact full numerical parity and platform tuning are pending. The native upstream C ABI includes thread-pool and host parallel-for controls. All 39 non-WASM symbols are exported. Do not substitute it for the full Rust engine in a production application.

The optional C++ reference adapter and CLI link the Rust upstream library only to make API/lifetime integration and golden-output tests practical. It is NOT the requested pure C++ engine and is OFF by default.

## Build (no Rust, Python or inference runtime)

```sh
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --config Release
ctest --test-dir cpp/build -C Release --output-on-failure
```

For another CMake project:

```cmake
set(BUILD_TESTING OFF CACHE BOOL "")
add_subdirectory(path/to/tinyasr-cpp/cpp)
target_link_libraries(my_app PRIVATE TinyASR::Native)
```

Native C++ API:

```cpp
#include <tinyasr/Fbank.h>
#include <tinyasr/Tzf.h>
#include <tinyasr/Vad.h>
auto model = TinyASR::Tzf::ParseFile("fa.tzf"); // model must be uncompressed
auto names = model.TensorNames();
TinyASR::Fbank fbank;
auto features = fbank.Frames(pcm, 0, fbank.NumFrames(pcm.size()));
auto vad = TinyASR::Vad::FromOnnx(vadBytes); // uncompressed Silero v5/v6
TinyASR::VadState state;
auto probability = vad.Predict(state, next512Samples);
```

`pcm` is a span of mono 16 kHz float32 samples normalized to [-1, 1]. `next512Samples` is a fixed-size span of 512 floats. TZF weights are loaded lazily with `Take()` from a file; the raw quantized codes and scales are kept separate, or explicitly converted to floats. Model metadata and vocabulary use UTF-8. Models are not repackaged or uploaded here: see upstream for downloads and licenses.

## Native experimental transcription CLI

```sh
tinyasr_native_cli fa.tzf sample.f32
```

This is an actual C++-only Zipformer2 or Zapformer raw greedy recognizer, no Rust linkage. It supports single-language and multilingual TZF models; choose a language code for a multilingual model (`tinyasr_native_cli tr-az.tzf sample.f32 az`). Append `stream` to test bounded raw-stream token recognition. Outputs include token IDs, encoder emission frames, log probabilities and raw joined text. No high-level VAD segmentation inside this CLI yet; feed short clips. Native consumer API: `#include <tinyasr/ZapRecognizer.h>`, `auto recognizer = TinyASR::Recognizer::Load("fa.tzf");`, then `auto tokens = recognizer.Recognize(pcm);` and `recognizer.JoinPieces(tokens)`. `auto stream = recognizer.StartStream();` accepts audio via `Push`, flushes with `Finish`, and retains shared model lifetime. The model itself is not downloaded automatically.

## Reproducible parity

See [PORTING_PLAN.md](PORTING_PLAN.md) for tested scope and acceptance criteria.

Optional upstream reference adapter for integration and independent parity harness:

```sh
cargo build --release --features c-api
cmake -S cpp -B cpp/build-oracle -DTINYASR_BUILD_ORACLE_BRIDGE=ON -DTINYASR_RUST_LIBRARY=/absolute/path/to/target/release/libtinyasr.a
cmake --build cpp/build-oracle --config Release
ctest --test-dir cpp/build-oracle -C Release --output-on-failure
```

On MSVC, use `target/release/tinyasr.lib` instead of `libtinyasr.a`. The optional adapter exposes RAII model/session/transcription and language identification, retaining model ownership and copying returned JSON strings from the upstream C ABI.

To compare the real native modules against upstream, place uncompressed Silero ONNX and raw mono 16kHz f32le audio in an external fixture directory, copy `cpp/tests/oracle.rs` to ignored `examples/cpp_oracle.rs`, then:

```sh
cargo run --release --example cpp_oracle -- sample.f32 fbank.f32 silero_vad.onnx vad.f32
tinyasr_native_tests sample.f32 fbank.f32 silero_vad.onnx vad.f32
python cpp/tests/tzf_reference.py fa.tzf
tinyasr_tzf_tests fa.tzf <hex digest from previous command>
tinyasr_oracle_tests fa.tzf silero_vad.onnx fa sample.f32
tinyasr_oracle_cli fa.tzf silero_vad.onnx fa sample.f32
```

Executables are within the CMake build directory (under `Release` for multi-config generators). The independent TZF test compares every tensor's name, shape, three representative dequantized values, all model settings and all vocabulary pieces, and checks truncation rejection. For the integer kernel test, copy `cpp/tests/kernel_oracle.rs` to `examples/cpp_kernel_oracle.rs`, run `cargo run --release --example cpp_kernel_oracle -- kernel-ref.f32` with `TINYASR_INT8=scalar`, then `tinyasr_kernel_tests kernel-ref.f32`. Use `python cpp/tests/zap_oracle.py fa.tzf sample-fbank.f32 zap-ref.f32 232 0 0` to generate actual upstream encoder output for 232 frames, then `tinyasr_zap_tests fa.tzf sample-fbank.f32 zap-ref.f32 232 0 0`. Parameters 16 and 128 instead of 0,0 verify chunk masking. For raw greedy token comparison use `python cpp/tests/greedy_parity.py <path-to-native-cli> fa.tzf sample.f32`. The reference adapter test compares file and streaming JSON byte for byte with the original C ABI, not with a completed C++ recognition engine.

## Licensing

New C++ translations and test code use Apache-2.0 (see upstream LICENSE); translations are marked with their upstream source. Upstream model licensing remains as documented in upstream README. Unicode text properties/case mapping generated from Rust Unicode 18 tables are included with `UNICODE_LICENSE.txt`, no runtime dependency. The Persian speech fixture was downloaded solely for local tests, not committed: [Fa-Ã˜Â³Ã™â€žÃ˜Â§Ã™â€¦.ogg](https://commons.wikimedia.org/wiki/File:Fa-%D8%B3%D9%84%D8%A7%D9%85.ogg), Diako1971, CC BY-SA 4.0.

## Native language identification (TinyLID)

Load the official uncompressed TLID v1 model via TinyLid::Load. Predict returns all language probabilities in Languages order. PredictResampled, Restrict, Detect, SetVad and SpeechRanges are available. The Persian sample matches all 79 probability values in both fast and exact modes; maximum probability deviation 0.0 at nine-digit output precision. Fast and exact mode have verified numerical parity on the Persian fixture. Other language fixtures and mobile throughput are not yet verified. The native LID executable and optional oracle executable accept the same model and 16 kHz float32 PCM file.

Install with cmake --install cpp/build --config Release --prefix /your/prefix, then find_package(TinyASR CONFIG REQUIRED) and target_link_libraries(my_app PRIVATE TinyASR::Native).

## Native C interface

The native library exports the same function names as tinyasr.h and tinylid.h (install includes both). Disk and memory model load, language metadata, live/file lifecycle, context, LID, resampling and log-mel are implemented. The C ABI test decoded Persian timed words after releasing the external model handle. TinyPar setters now bind the native TPAR4 model; threading / host parallel-for controls now execute through the native row scheduler; do not consider this fully ABI-behavior-equivalent yet. Multilingual variants share encoder, embedding and common linear weights; the selected projection, language vector and small state are separate.

## Native TinyPar paragraph formatting

TinyPar::Load / Parse loads the official TPAR4 model. Predict and FormatAll are exposed for text; ParaState implements the bounded incremental lookahead. FileTranscription::SetParagraph and LiveSession::SetParagraph attach the optional model; the C ABI equivalents tinyasr_set_para / tinyasr_set_para_file are implemented. The official model reproduced all break decisions in 10-sentence English and Persian synthetic fixtures (maximum probability error 2.9e-8 each). Long live audio with actual paragraph Replace events still needs an end-to-end parity run.

## Native threading and target builds

Executor uses a bounded, lazy worker pool (or a host callback), independent rows, and a serial fallback on overlapping calls. Native C ABI thread setters are connected. The packed int4/int8 dot kernel has SSE2 (Windows x64 tested) and NEON (ARM64 untested) implementations plus portable fallback. Four-worker Persian raw output was byte-identical to serial, and final optimized inference on the Windows laptop was 1.97s with one thread and 0.62s with four threads for 2.32s audio, excluding load. Raw streaming including flush took 4.98s with four threads. Exact hardware tuning is not yet equivalent to upstream.

The manual-only CI definition contains Windows, Linux, macOS, Android ARM64 and iOS ARM64 compile jobs. Android NDK/iOS SDK were not available on the Windows laptop, so mobile builds and runtime are unverified. GitHub Actions remains disabled at repository level.

## Official model pack coverage

Every model listed in the pinned upstream manifest (37 TZF packs, all 94 listed codes plus four model aliases) passed loading, shared language selection and actual native inference smoke with the same licensed Persian clip. This is compatibility, not a claim of transcription accuracy for unrelated languages. SHA-256 values and results are recorded in tests/MODEL_MATRIX.json. Reproduce with tests/pack_matrix.py --download and optional --pcm.

## Reuse and mobile compilation

The production C++ library has no Rust, Python, external inference runtime, or network dependency. The upstream Rust code is kept in the fork only for reproducibility; CMake default builds the native implementation. Models remain the original separately licensed artifacts; download/decompress the desired TZF and Silero ONNX (and TLID/TPAR4 optionally).

Typical client flow: load Recognizer::Load(path, language), optionally SetExecutor with a shared Executor (before concurrent use), StartFile or StartSession with uncompressed VAD bytes, Push mono float32 16kHz PCM, drain output, and Finish. WithLanguage creates another language view sharing heavy weights. TinyLid::Detect selects one supported code first if needed.

C ABI consumers include tinyasr.h and tinylid.h and link TinyASR::Native. Set threads before model sharing. Configure Android with -DCMAKE_TOOLCHAIN_FILE=<NDK>/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DBUILD_TESTING=OFF, then build target tinyasr_native. On macOS with Xcode, configure -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 -DBUILD_TESTING=OFF, then build that target. These commands are CI-configured but not yet validated on an Android/iOS toolchain. The Windows laptop has no Android NDK or iOS SDK; no device changes were made.

## Additional parity evidence

Synthetic English speech (Windows SAPI, newly generated local test audio) produced exact text, token IDs and positions on both en-fa (35 tokens, max log-probability error 6.9e-6) and en-ru-uk (36 tokens, 1.716e-5). Context-biased English beam=4 high-level file results matched the upstream timed 15-word piece. Existing Persian, Turkish and Azerbaijani comparisons, all model compatibility results, and TinyPar/TinyLID tests are documented in PORTING_PLAN.md. This does not measure or guarantee real-world WER for every language, all older model formats, all device hardware, long recordings, or bit-for-bit SIMD behavior on every CPU.

The final Windows static archive is 5,025,792 bytes (upstream Rust reference archive 18,462,932 bytes). These are unlinked static archives produced by different toolchains, not APK or download size. Model files are separate.
