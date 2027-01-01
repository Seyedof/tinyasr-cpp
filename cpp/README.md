# TinyASR C++20 native migration

This fork deliberately preserves upstream `dkaraush/tinyasr` and Apache-2.0 licensing, pinned for this migration to `82df8aaa266baacd80f54f80459028dd24e55b31` (TinyASR API v10).

**Status: partial native port.** The pure C++ library currently implements the model container, audio filterbank, ONNX weight extraction, Silero VAD and scalar float/int4/int8 linear kernels. It does **not** yet implement the full recognizer, language ID, paragraph formatting or streaming transcription in C++. Do not substitute it for the full Rust engine in a production application.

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

Executables are within the CMake build directory (under `Release` for multi-config generators). The independent TZF test compares every tensor's name, shape, three representative dequantized values, all model settings and all vocabulary pieces, and checks truncation rejection. For the integer kernel test, copy `cpp/tests/kernel_oracle.rs` to `examples/cpp_kernel_oracle.rs`, run `cargo run --release --example cpp_kernel_oracle -- kernel-ref.f32` with `TINYASR_INT8=scalar`, then `tinyasr_kernel_tests kernel-ref.f32`. The reference adapter test compares file and streaming JSON byte for byte with the original C ABI, not with a completed C++ recognition engine.

## Licensing

New C++ translations and test code use Apache-2.0 (see upstream LICENSE); translations are marked with their upstream source. Upstream model licensing remains as documented in upstream README. The Persian speech fixture was downloaded solely for local tests, not committed: [Fa-Ø³Ù„Ø§Ù….ogg](https://commons.wikimedia.org/wiki/File:Fa-%D8%B3%D9%84%D8%A7%D9%85.ogg), Diako1971, CC BY-SA 4.0.
