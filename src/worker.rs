//! Hilo de inferencia y tareas de red. Todo llega a la interfaz como `Event`.

use cpui::Waker;
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{channel, Receiver, RecvTimeoutError, Sender},
        Arc, OnceLock,
    },
    thread,
    time::Duration,
};

use crate::{
    engine::{
        model::{Memory, Model},
        tools::Step,
        Message, Output, Session, Stats,
    },
    hub,
    store::Settings,
};

pub enum Command {
    Load(PathBuf, Memory),
    Unload,
    Generate { chat: u64, messages: Vec<Message>, settings: Settings },
}

pub enum Event {
    Loaded { path: PathBuf, info: Vec<(&'static str, String)>, context_length: usize, tools: bool },
    LoadFailed(String),
    Unloaded,
    Memory(String),
    Text { chat: u64, text: String },
    Tool { chat: u64, step: Step },
    /// El modelo quiere modificar algo: hay que responder por `reply` si se permite.
    Confirm { chat: u64, action: String, reply: Sender<bool> },
    Done { chat: u64, result: Result<Stats, String> },
    Repos(Result<Vec<hub::Repo>, String>),
    Files(String, Result<Vec<hub::RepoFile>, String>),
    Progress(u64, Option<u64>),
    Downloaded(Result<PathBuf, String>),
    /// Respuesta de un selector de Windows; `None` si se canceló.
    Picked(Pick, Option<PathBuf>),
}

/// Para qué se abrió el selector.
#[derive(Clone, Copy)]
pub enum Pick {
    /// Carpeta de un chat nuevo de proyecto.
    Project(u64),
    /// Carpeta de trabajo cambiada desde Ajustes.
    Workspace(u64),
    Model,
}

/// Envía eventos a la interfaz y la despierta para que se repinte.
#[derive(Clone)]
pub struct Notify {
    tx: Sender<Event>,
    pub waker: Arc<OnceLock<Waker>>,
}

impl Notify {
    pub fn send(&self, event: Event) {
        // Solo falla si la aplicación se está cerrando.
        let _ = self.tx.send(event);
        if let Some(waker) = self.waker.get() {
            waker.wake();
        }
    }

    /// Ejecuta una tarea bloqueante en otro hilo y notifica su resultado.
    pub fn spawn(&self, task: impl FnOnce(&Notify) -> Event + Send + 'static) {
        let notify = self.clone();
        thread::spawn(move || {
            let event = task(&notify);
            notify.send(event);
        });
    }
}

pub struct Worker {
    commands: Sender<Command>,
    pub events: Receiver<Event>,
    pub notify: Notify,
    pub cancel: Arc<AtomicBool>,
}

impl Worker {
    pub fn start() -> Self {
        let (commands, inbox) = channel();
        let (tx, events) = channel();
        let notify = Notify { tx, waker: Arc::default() };
        let cancel = Arc::new(AtomicBool::new(false));
        let (out, stop) = (notify.clone(), cancel.clone());
        thread::spawn(move || run(inbox, out, stop));
        Self { commands, events, notify, cancel }
    }

    pub fn send(&self, command: Command) {
        // Cargar o descargar no rearma la cancelación: detendría la parada pedida justo antes.
        if matches!(command, Command::Generate { .. }) {
            self.cancel.store(false, Ordering::Relaxed);
        }
        let _ = self.commands.send(command);
    }
}

fn run(inbox: Receiver<Command>, out: Notify, cancel: Arc<AtomicBool>) {
    let mut session: Option<Session> = None;
    let mut pool: Option<(usize, rayon::ThreadPool)> = None;
    loop {
        // Sin órdenes, cada segundo se revisa si hay que soltar o recuperar memoria.
        let command = match inbox.recv_timeout(Duration::from_secs(1)) {
            Ok(command) => command,
            Err(RecvTimeoutError::Timeout) => {
                if let Some(session) = &mut session {
                    session.balance();
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        match command {
            Command::Load(path, memory) => {
                // Se libera el modelo anterior antes de cargar el nuevo para no sumar memoria.
                session = None;
                match Model::load(&path, memory) {
                    Ok(model) => {
                        let (info, context_length) = (model.info(), model.context_length);
                        let tools = model.supports_tools();
                        let mut new = Session::new(model);
                        if let Ok(store) = crate::store::Store::open() {
                            new.mcp_config = Some(store.mcp_config());
                            new.cache_instructions(store.cache_dir(), &path);
                        }
                        let status = out.clone();
                        new.on_memory(move |text| status.send(Event::Memory(text)));
                        out.send(Event::Loaded { path, info, context_length, tools });
                        new.balance();
                        session = Some(new);
                    }
                    Err(e) => out.send(Event::LoadFailed(format!("{e:#}"))),
                }
            }
            Command::Unload => {
                session = None;
                out.send(Event::Unloaded);
            }
            Command::Generate { chat, messages, settings } => {
                let result = match &mut session {
                    None => Err("no hay ningún modelo cargado".to_string()),
                    Some(session) => {
                        let threads = settings.threads.max(1);
                        if pool.as_ref().is_none_or(|p| p.0 != threads) {
                            pool = rayon::ThreadPoolBuilder::new()
                                .num_threads(threads)
                                .build()
                                .ok()
                                .map(|p| (threads, p));
                        }
                        let mut job = || {
                            session.reply(
                                &messages,
                                &settings,
                                &cancel,
                                |output| {
                                    out.send(match output {
                                        Output::Text(text) => Event::Text { chat, text: text.to_string() },
                                        Output::Tool(step) => Event::Tool { chat, step },
                                    })
                                },
                                |action| {
                                    let (reply, answer) = channel();
                                    out.send(Event::Confirm { chat, action: action.to_string(), reply });
                                    // Si la interfaz descarta la petición, se rechaza.
                                    let allowed = answer.recv().unwrap_or(false);
                                    allowed && !cancel.load(Ordering::Relaxed)
                                },
                            )
                        };
                        match &pool {
                            Some((_, pool)) => pool.install(job),
                            None => job(),
                        }
                        .map_err(|e| format!("{e:#}"))
                    }
                };
                out.send(Event::Done { chat, result });
            }
        }
    }
}
