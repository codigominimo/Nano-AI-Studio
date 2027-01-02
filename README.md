# Nano AI Studio

**English** · [Español](README.es.md)

Chat with AI models on your own computer. Nano AI Studio is a small desktop app that runs
[GGUF](https://huggingface.co/models?library=gguf) models on the CPU: no graphics card, no account,
and your conversations stay on your machine. The internet is used to search for and download models
and, in agent mode, for the web tools and connectors you approve.

It is written in Rust, with its own inference engine (no `llama.cpp`) and a
[CPUI](https://cpui.io) interface.

![Nano AI Studio chatting with Qwen2.5 0.5B](docs/screenshot.png)

*Qwen2.5 0.5B Instruct (Q4_K_M) running on CPU. The app's interface is currently in Spanish.*

## Download

Get the Windows (64-bit) executable from the
[latest release](https://github.com/codigominimo/Nano-AI-Studio/releases/latest). There is no
installer: just run it. It is not code-signed, so Windows may show a SmartScreen warning.

## Getting started

1. Open the app and go to **Modelos** (Models). **Recomendados** (Recommended) rates your computer
   and suggests which models suit it.
2. Search Hugging Face, for example `qwen2.5 instruct gguf`, or open a `.gguf` file you already have.
3. Press **Descargar y cargar** (Download and load) and start chatting.

A good first model is `qwen2.5-0.5b-instruct-q4_k_m.gguf` (about 490 MB) from
`Qwen/Qwen2.5-0.5B-Instruct-GGUF`. Small models are fast but often make mistakes; larger ones
answer better and need more memory.

## Features

- **Chats:** create, open and delete conversations from the sidebar.
- **Models:** search and download from Hugging Face, resume interrupted downloads, delete them when
  you no longer need them. Split GGUF files are handled together.
- **Per-chat settings:** context size, response length, temperature, top-p, min-p, top-k, repetition
  penalty, seed, CPU threads, reasoning (Qwen3) and system prompt.
- **Tools (experimental):** Qwen2 and Qwen3 models can use a calculator and know the current date
  and time. Enable it per chat in the settings. Small models can still get answers wrong.
- **Agent mode (experimental):** choose a working folder and the assistant can list, read and search its
  files, and write, edit or run PowerShell commands after you approve each action. File tools stay
  inside the folder; **an approved command does not, and runs with your user permissions**. Small models often
  fail: they may refuse, or claim to have done something they did not. Check the steps shown in the chat.
- **More agent tools:** find files by name; move, rename and send to the recycle bin; search the web
  (DuckDuckGo) and read pages; task list, questions to the user and subtasks. Anything that changes
  something or leaves your computer asks for permission.
- **Skills:** the project's `.skills/*.md` files are offered to the model, described by their first line.
- **MCP connectors (stdio):** declare them in `%LOCALAPPDATA%\nano-ai-studio\mcp.json` as
  `{"mcpServers": {"name": {"command": "...", "args": []}}}`. They are programs that run with your user
  permissions; every call asks for permission. Reload the model after changing the file.
- **Instruction cache:** the processed system prompt and tool list are saved in the app's data folder
  (a few files of some tens of MB), so later chats start much sooner.
- **Model memory:** keep from 100 % to 0 % of the weights in RAM (the rest is read from disk), or let
  the app adjust it automatically according to free RAM and CPU load.
- **CPU detection:** picks the fastest instruction set your processor supports (generic, SSSE3, AVX2,
  AVX-VNNI, AVX-512 VNNI).
- `Enter` sends the message; `Shift+Enter` adds a new line.

## Compatibility

| | |
|---|---|
| Architectures | `llama` (LLaMA, Mistral, TinyLlama, SmolLM2), `qwen2`, `qwen3`, `lfm2` (LFM2, LFM2.5), `qwen4exp` |
| Formats | F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q6_K, IQ4_NL |
| Tokenizers | SentencePiece and BPE |
| Not supported | GPU, Gemma, Phi, other MoE (including `lfm2moe`), vision, audio, MTP |

Tested with real Qwen2.5, Llama 3.2, TinyLlama, SmolLM2 and LFM2.5 models. `qwen4exp` has been
checked against llama.cpp on tiny models, not on the 35B one. `qwen3`, Mistral, Q4_1, Q5_1 and BF16
are implemented but not tested with a real model.

## Console mode

```sh
nano-ai-studio download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf
nano-ai-studio run path/to/model.gguf "Hello"
```

Release builds on Windows have no console window of their own, so redirect the output to see it
(for example `... run model.gguf "Hello" > answer.txt`).

## Configuration

| Variable | Purpose |
|---|---|
| `NANO_AI_STUDIO_HOME` | Data folder (default `%LOCALAPPDATA%\nano-ai-studio`) |
| `NANO_AI_STUDIO_CPU` | Force `scalar`, `ssse3`, `avx2`, `avxvnni` or `avx512` |
| `HF_TOKEN` | Access to gated Hugging Face repositories |

## Build from source

```sh
cargo run --release
cargo test --release
```

The executable is written to `target/release/nano-ai-studio.exe`.

| Path | Contents |
|---|---|
| `src/engine/gguf.rs` | GGUF reader (mmap) |
| `src/engine/tensor.rs` | Quantizations and matrix product |
| `src/engine/model.rs` | Transformer, RoPE and KV cache |
| `src/engine/tokenizer.rs`, `chat.rs`, `sampler.rs` | Tokens, templates and sampling |
| `src/hub.rs` | Hugging Face |
| `src/store.rs` | Chats and settings |
| `src/worker.rs`, `ui.rs` | Inference thread and interface |

## License

[MIT](LICENSE)
