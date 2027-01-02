# Nano AI Studio

[English](README.md) · **Español**

Chatea con modelos de IA en tu propio ordenador. Nano AI Studio es una aplicación de escritorio
pequeña que ejecuta modelos [GGUF](https://huggingface.co/models?library=gguf) en la CPU: sin tarjeta
gráfica, sin cuenta y con tus conversaciones en tu equipo. Internet se usa para buscar y descargar
modelos y, en modo agente, para las herramientas web y los conectores que apruebes.

Está escrita en Rust, con motor de inferencia propio (sin `llama.cpp`) e interfaz hecha con
[CPUI](https://cpui.io).

![Nano AI Studio chateando con Qwen2.5 0.5B](docs/screenshot.png)

*Qwen2.5 0.5B Instruct (Q4_K_M) ejecutándose en CPU.*

## Descarga

Baja el ejecutable para Windows (64 bits) de la
[última release](https://github.com/codigominimo/Nano-AI-Studio/releases/latest). No hay instalador:
basta con ejecutarlo. No está firmado, así que Windows puede mostrar un aviso de SmartScreen.

## Primeros pasos

1. Abre la aplicación y entra en **Modelos**. **Recomendados** valora tu equipo y sugiere qué
   modelos le convienen.
2. Busca en Hugging Face, por ejemplo `qwen2.5 instruct gguf`, o abre un `.gguf` que ya tengas.
3. Pulsa **Descargar y cargar** y empieza a chatear.

Un buen primer modelo es `qwen2.5-0.5b-instruct-q4_k_m.gguf` (unos 490 MB) de
`Qwen/Qwen2.5-0.5B-Instruct-GGUF`. Los modelos pequeños son rápidos pero se equivocan a menudo; los
grandes responden mejor y necesitan más memoria.

## Funciones

- **Chats:** crea, abre y elimina conversaciones desde la barra lateral.
- **Modelos:** busca y descarga de Hugging Face, reanuda descargas cortadas y elimínalos cuando ya no
  los necesites. Los GGUF partidos se manejan juntos.
- **Ajustes por chat:** contexto, longitud de respuesta, temperatura, top-p, min-p, top-k,
  penalización por repetición, semilla, hilos, razonamiento (Qwen3) y prompt de sistema.
- **Herramientas (experimental):** los modelos Qwen2 y Qwen3 pueden usar una calculadora y conocen la
  fecha y hora actuales. Se activan por chat en Ajustes. Los modelos pequeños aún pueden equivocarse.
- **Modo agente (experimental):** elige una carpeta de trabajo y el asistente podrá listar, leer y
  buscar en sus archivos, y escribir, editar o ejecutar comandos de PowerShell si apruebas cada acción.
  Las herramientas de archivos no salen de la carpeta; **un comando aprobado sí puede, y se ejecuta con
  tus permisos**. Los modelos pequeños fallan a menudo: pueden negarse o afirmar que han hecho algo que no han hecho. Comprueba los pasos que aparecen en el chat.
- **Más herramientas en modo agente:** buscar archivos por nombre; mover, renombrar y enviar a la
  papelera; buscar en internet (DuckDuckGo) y leer páginas; lista de tareas, preguntas al usuario y
  subtareas. Todo lo que cambie algo o salga de tu equipo pide permiso.
- **Habilidades:** los archivos `.skills/*.md` del proyecto se ofrecen al modelo, descritos por su
  primera línea.
- **Conectores MCP (stdio):** decláralos en `%LOCALAPPDATA%\nano-ai-studio\mcp.json` con el formato
  `{"mcpServers": {"nombre": {"command": "...", "args": []}}}`. Son programas que se ejecutan con tus
  permisos; cada llamada pide permiso. Vuelve a cargar el modelo tras cambiar el archivo.
- **Caché de instrucciones:** el prompt de sistema y la lista de herramientas ya procesados se guardan en
  la carpeta de datos (unos pocos archivos de decenas de MB), y los siguientes chats empiezan mucho antes.
- **Memoria del modelo:** mantén en RAM del 100 % al 0 % de los pesos (el resto se lee del disco), o
  deja que la aplicación lo ajuste sola según la RAM libre y el uso de CPU.
- **Detección de CPU:** elige las instrucciones más rápidas que admita tu procesador (genérico,
  SSSE3, AVX2, AVX-VNNI, AVX-512 VNNI).
- `Intro` envía el mensaje; `Mayús+Intro` salta de línea.

## Compatibilidad

| | |
|---|---|
| Arquitecturas | `llama` (LLaMA, Mistral, TinyLlama, SmolLM2), `qwen2`, `qwen3`, `lfm2` (LFM2, LFM2.5), `qwen4exp` |
| Formatos | F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q6_K, IQ4_NL |
| Tokenizadores | SentencePiece y BPE |
| No soportado | GPU, Gemma, Phi, otros MoE (incluido `lfm2moe`), visión, audio, MTP |

Probado con modelos reales de Qwen2.5, Llama 3.2, TinyLlama, SmolLM2 y LFM2.5. `qwen4exp` se ha
contrastado con llama.cpp en modelos diminutos, no con el de 35B. `qwen3`, Mistral, Q4_1, Q5_1 y
BF16 están implementados pero no probados con un modelo real.

## Modo consola

```sh
nano-ai-studio download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf
nano-ai-studio run ruta/al/modelo.gguf "Hola"
```

El ejecutable de release en Windows no abre consola propia, así que redirige la salida para verla
(por ejemplo `... run modelo.gguf "Hola" > respuesta.txt`).

## Configuración

| Variable | Para qué sirve |
|---|---|
| `NANO_AI_STUDIO_HOME` | Carpeta de datos (por defecto `%LOCALAPPDATA%\nano-ai-studio`) |
| `NANO_AI_STUDIO_CPU` | Fuerza `scalar`, `ssse3`, `avx2`, `avxvnni` o `avx512` |
| `HF_TOKEN` | Acceso a repositorios restringidos de Hugging Face |

## Compilar desde el código

```sh
cargo run --release
cargo test --release
```

El ejecutable queda en `target/release/nano-ai-studio.exe`.

| Ruta | Contenido |
|---|---|
| `src/engine/gguf.rs` | Lector GGUF (mmap) |
| `src/engine/tensor.rs` | Cuantizaciones y producto de matrices |
| `src/engine/model.rs` | Transformer, RoPE y KV cache |
| `src/engine/tokenizer.rs`, `chat.rs`, `sampler.rs` | Tokens, plantillas y muestreo |
| `src/hub.rs` | Hugging Face |
| `src/store.rs` | Chats y ajustes |
| `src/worker.rs`, `ui.rs` | Hilo de inferencia e interfaz |

## Licencia

[MIT](LICENSE)
