# smollm-android-native

A minimal JNI bridge that lets an Android app run a **SmolLM GGUF model locally** on-device via
[llama.cpp](https://github.com/ggerganov/llama.cpp). No server, no network, no Python — just a
`.so` and a few `native*` calls.

Built for small models (135M / 360M) where you want fast, private, offline chat on a phone.

## What it gives you

- **One session object, held in native memory** — model, context and sampler live together.
- **Real multi-turn chat** — history is kept native-side, so you don't re-send the transcript.
- **Streaming** — a Java callback fires per token as it is generated.
- **Full sampler control** — `top-k`, `top-p`, `min-p`, temperature and seed.
- **System prompt injection** — applied once, as the first turn of the session.
- **Cooperative cancellation** — `nativeStop` halts mid-generation at the next token.
- **Context guard** — trims the oldest turns when the prompt approaches `n_ctx`.

## Files

| Path | Purpose |
|---|---|
| `jni/smollm_jni.cpp` | The JNI bridge — all the logic below |
| `jni/CMakeLists.txt` | Builds `llama` + `smollm_jni` as shared libs (C++17) |
| `llama.cpp/` | Git submodule, pinned to commit `67672dc` |
| `.github/workflows/build-android.yml` | CI: cross-compiles for `arm64-v8a` and uploads the `.so`s |

## API

Expected Java class: `com.example.smollmtest.SmolLM` — rename the package in `smollm_jni.cpp`
if yours differs.

```java
public class SmolLM {
    public static native long nativeLoadModel(
        String modelPath, int nThreads, int nCtx,
        float temperature, int topK, float topP, float minP, int seed);

    public static native void nativeGenerate(
        long sessionPtr, String prompt, int maxTokens,
        String systemPrompt, TokenCallback callback);

    public static native void nativeClearHistory(long sessionPtr);
    public static native void nativeStop(long sessionPtr);
    public static native void nativeUnload(long sessionPtr);

    public interface TokenCallback { void onToken(String piece); }
}
```

```java
long s = SmolLM.nativeLoadModel(modelPath, 4, 2048, 0.8f, 40, 0.9f, 0.0f, -1);
SmolLM.nativeGenerate(s, "Explain JNI in one sentence.", 256,
    "You are a concise assistant. Answer in 2-3 sentences unless asked for more.",
    piece -> runOnUiThread(() -> output.append(piece)));
SmolLM.nativeUnload(s);
```

### Parameter defaults

Unset or out-of-range values are clamped in native code, so `0` is always safe to pass.

| Param | Default | Range | Notes |
|---|---|---|---|
| `nThreads` | 4 | — | Matching batch threads |
| `nCtx` | 2048 | — | Prompt + history + reply must fit |
| `temperature` | 0.8 | > 0 | |
| `topK` | 40 | 1–100 | `0` → 40. `1` is greedy. Lower = focused, higher = varied |
| `topP` | 0.9 | 0–1 | Ignored when `minP > 0` |
| `minP` | 0 (off) | 0–1 | Set `> 0` to use min-p **instead of** top-p |
| `seed` | random | int32 | Fix it only for reproducible output |

## Sampler chain

Penalties run *before* truncation, since penalising an already-truncated candidate set is
pointless:

```
penalties(last_n=64, repeat=1.1) → top_k → ( min_p | top_p ) → temp → dist
```

Min-p and top-p are mutually exclusive: setting `minP > 0` switches the chain to min-p.
On small models min-p generally behaves better, because it does not over-prune when the model
is uncertain.

## System prompt

Injected once per session, as history entry 0. Short and specific beats long and elaborate —
a 360M model will lose the thread of a paragraph-long persona. Calling `nativeClearHistory`
resets the flag, allowing a new system prompt on the next turn.

## Building

The submodule must be present:

```bash
git clone --recurse-submodules https://github.com/veelex/smollm-android-native
```

Locally, with NDK r26d:

```bash
cmake -S jni -B build-android \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-26 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF
cmake --build build-android --config Release -j4
```

Drop the resulting `libsmollm_jni.so`, `libllama.so` and `libggml*.so` into
`app/src/main/jniLibs/arm64-v8a/`. The CI workflow does exactly this and publishes them as the
`jniLibs-arm64-v8a` artifact.

- **ABI:** `arm64-v8a` only
- **Min platform:** API 26
- **NDK:** r26d
- **CPU only** — `n_gpu_layers` is forced to `0`

## Model

No model is bundled. Grab a SmolLM GGUF (Q4_K_M is a good size/speed trade-off) and push it to
app storage, then pass the absolute path to `nativeLoadModel`. Models in `assets/` must be
copied out to a real filesystem path first — llama.cpp needs a file path, not an `AssetFileDescriptor`.

## Limitations

- **Single-threaded per session** — do not call `nativeGenerate` concurrently on one session.
- **History trimming can drop the system turn** once enough turns accumulate; it drops oldest-first.
- **No KV-cache reuse across turns** — the growing formatted prompt is re-decoded each turn.
  Correct, but it costs latency on long conversations.
- **No token-count callback** — the UI only learns about EOG when tokens stop arriving.
- `nativeUnload` must be called, or the model stays resident.

## Licence

MIT — see [LICENSE](LICENSE).
