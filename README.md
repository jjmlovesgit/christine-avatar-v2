# Christine — Avatar v2 (100% In-Browser LiteRT WebGPU + Paradee-8M)

A real-time `9:16` talking AI avatar running **100% client-side in your browser** — zero backend servers, zero cloud APIs, zero GPU rental costs.

### Live Stack (`38.2 MB` Total Neural + Media Payload)
- **Lip-Sync Generator:** `8.9 MB` FP16 Canonical Mouth Student (`christine_mouth_256_fp16w.tflite`) on **LiteRT WebGPU (`FP16`)**
- **Audio Encoder:** `15.7 MB` FP16 Whisper-Tiny (`whisper_tiny_enc_fp16w.tflite`) on **LiteRT WebGPU (`FP32`)**
- **Voice Engine:** `8.5 MB` **Paradee-8M** (`paradee_int8.onnx`, Apache-2.0, distilled from Kokoro-82M) running on **WASM CPU** with 4 built-in voices (`af_heart`, `bf_isabella`, `am_puck`, `bm_fable`)
- **Brain (Optional):** Automatically connects to **Google Chrome's built-in on-device Gemini Nano** Prompt API when enabled, or runs in **Direct-to-Speech mode** (type anything and Christine speaks it live!)
- **Pipeline:** Full 3-stage concurrent sentence-level streaming (`LLM` → `Paradee-8M CPU + Whisper GPU` → `25 fps WebGPU lip-sync + voice-synced captions`)

### How to Try It
1. Open the GitHub Pages URL in **Google Chrome** or **Microsoft Edge** (WebGPU enabled).
2. Wait ~2–4 seconds for the one-time browser cache download of the models.
3. Type any sentence (or tap the mic) and watch Christine speak live at **25 fps**!
4. *(Optional)* Enable Chrome's on-device **Gemini Nano** in `chrome://flags` (`#optimization-guide-on-device-model` + `#prompt-api-for-gemini-nano`) for full offline conversational chat.
