# Nano AI Studio

Motor de inferencia GGUF escrito en Rust, con interfaz de chat hecha con [CPUI](https://cpui.io).
Se ejecuta en CPU, sin `llama.cpp` ni código C/C++ propio o compilado.

## Compilar y ejecutar

```sh
cargo run --release
```

El ejecutable queda en `target/release/nano-ai-studio.exe`.
Arquitecturas: llama (incluye TinyLlama y SmolLM2), mistral, qwen2, qwen3, lfm2 (LFM2 y LFM2.5) y
qwen4exp (Qwen4; sin decodificación especulativa MTP). Los GGUF partidos en varios archivos se
descargan y abren juntos.


Al cargar un modelo detecta qué admite la CPU (genérico, SSSE3, AVX2, AVX-VNNI, AVX-512 VNNI), mide
cada opción con los pesos del propio modelo y usa la más rápida; el mismo ejecutable sirve en
cualquier x86-64. `NANO_AI_STUDIO_CPU=scalar|ssse3|avx2|avxvnni|avx512` fuerza una.

## Uso

- **Modelos**: carga uno local, abre cualquier `.gguf` o busca y descarga de Hugging Face.
  Las descargas cortadas se reanudan.
  Desde ahí también se eliminan los modelos descargados (con confirmación) y las descargas a medias.
  Los archivos abiertos desde otra carpeta solo se quitan de la lista.
- **Chats**: la barra lateral permite crear, abrir y eliminar conversaciones.
- **Ajustes** (por chat): contexto, longitud de respuesta, temperatura, top-p, min-p, top-k,
  penalización por repetición, semilla, hilos, razonamiento (Qwen3) y prompt de sistema.
- `Intro` envía el mensaje; `Mayús+Intro` salta de línea.
- **Memoria del modelo** (en Modelos): del 100 % de los pesos en memoria al 0 % (todo desde disco),
  de 10 en 10, o automática. Windows puede conservar el archivo en su caché mientras le sobre RAM.
  La automática revisa cada segundo y sube o baja de 10 en 10. Hasta un 50 % de CPU usada por otros
  programas no limita; por encima, quita un 10 % por cada 5 puntos (0 % a partir del 96 %). Si la
  RAM libre baja del 10 % (mín. 1,5 GB), suelta además lo necesario para cubrir el déficit; y solo
  ocupa memoria mientras quede libre más del 15 % (mín. 2 GB).

Modo consola:

```sh
nano-ai-studio download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf
nano-ai-studio run ruta/al/modelo.gguf "Hola"
```

Los datos se guardan en `%LOCALAPPDATA%\nano-ai-studio` (cambiable con `NANO_AI_STUDIO_HOME`).
Para repositorios restringidos de Hugging Face, define `HF_TOKEN`.

## Compatibilidad

| | |
|---|---|
| Arquitecturas | `llama` (LLaMA, Mistral, TinyLlama, SmolLM2), `qwen2`, `qwen3`, `lfm2`, `qwen4exp` |
| Formatos | F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q6_K, IQ4_NL |
| Tokenizadores | SentencePiece y BPE |
| No soportado | GPU, Gemma, Phi, otros MoE (incluido `lfm2moe`), visión, audio, MTP |

Probado con modelos reales de Qwen2.5, Llama 3.2, TinyLlama, SmolLM2 y LFM2.5. `qwen4exp` se ha
contrastado con llama.cpp en modelos diminutos, no con el de 35B. `qwen3`, Mistral,
Q4_1, Q5_1 y BF16 están implementados pero no probados con un modelo real.

## Código

| Ruta | Contenido |
|---|---|
| `src/engine/gguf.rs` | Lector GGUF (mmap) |
| `src/engine/tensor.rs` | Cuantizaciones y producto de matrices |
| `src/engine/model.rs` | Transformer, RoPE y KV cache |
| `src/engine/tokenizer.rs`, `chat.rs`, `sampler.rs` | Tokens, plantillas y muestreo |
| `src/hub.rs` | Hugging Face |
| `src/store.rs` | Chats y ajustes |
| `src/worker.rs`, `ui.rs` | Hilo de inferencia e interfaz |

Pruebas: `cargo test --release`.
