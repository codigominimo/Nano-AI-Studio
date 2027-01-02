// En release no se abre una consola junto a la ventana.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;
mod hub;
mod store;
mod ui;
mod worker;

use anyhow::{bail, Result};
use std::{io::Write, path::Path, sync::atomic::AtomicBool};

/// Modo consola: `run <modelo.gguf> <texto>` y `download <repo> <archivo>`.
fn cli(args: &[String], store: &store::Store) -> Result<()> {
    let cancel = AtomicBool::new(false);
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["run", model, prompt] => {
            let mut session = engine::Session::new(engine::model::Model::load(
                Path::new(model),
                store.config().memory,
            )?);
            session.mcp_config = Some(store.mcp_config());
            session.cache_instructions(store.cache_dir(), Path::new(model));
            let settings = store.config().defaults;
            let messages = [engine::Message::new(true, prompt)];
            rayon::ThreadPoolBuilder::new().num_threads(settings.threads.max(1)).build_global()?;
            let output = |output: engine::Output| {
                match output {
                    engine::Output::Text(text) => print!("{text}"),
                    engine::Output::Tool(step) => println!("\n[{} -> {}]", step.call, step.result),
                }
                let _ = std::io::stdout().flush();
            };
            let approve = |action: &str| {
                println!("\n{action}\n\n¿Permitir? [s/N]");
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer).is_ok() && answer.trim().eq_ignore_ascii_case("s")
            };
            let stats = session.reply(&messages, &settings, &cancel, output, approve)?;
            println!("\n{stats:?}");
            println!("CPU: {}", session.model.cpu_report());
        }
        // Medición comparable con `llama-bench`: 512 tokens de prompt y 64 generados.
        ["bench", model, threads] => {
            let model = engine::model::Model::load(Path::new(model), engine::model::Memory::default())?;
            rayon::ThreadPoolBuilder::new().num_threads(threads.parse()?).build_global()?;
            println!("{}", model.bench(512, 64));
        }
        ["download", repo, file] => {
            let path = hub::download(repo, file, &store.models_dir(), &cancel, |_, _| {})?;
            println!("{}", path.display());
        }
        _ => bail!("uso: nano-ai-studio [run <modelo> <texto> | bench <modelo> <hilos> | download <repo> <archivo>]"),
    }
    Ok(())
}

fn main() -> Result<()> {
    let store = store::Store::open()?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        return cli(&args, &store);
    }
    let mut options = cpui::Options::new("Nano AI Studio").size(1100, 760).min_size(720, 480);
    if let Some(icon) = cpui::Bitmap::from_rgba(64, 64, include_bytes!("../assets/icon.rgba").as_slice()) {
        options = options.icon(icon);
    }
    cpui::run(options, ui::Studio::new(store))?;
    Ok(())
}
