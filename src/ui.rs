//! Interfaz con CPUI: barra lateral de chats y vistas de chat, modelos y ajustes.

use cpui::{App, FileDialog, Key, Ui};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use crate::{
    engine::{model::Memory, simd::Isa, Message, Stats},
    hub,
    store::{Chat, Config, Settings, Store},
    worker::{Command, Event, Worker},
};

#[derive(Clone, Copy, PartialEq)]
enum View {
    Chat,
    Models,
    Settings,
}

struct Loaded {
    path: PathBuf,
    info: Vec<(&'static str, String)>,
    context_length: usize,
    tools: bool,
}

struct Download {
    name: String,
    done: u64,
    total: Option<u64>,
    cancel: Arc<AtomicBool>,
}

pub struct Studio {
    store: Store,
    config: Config,
    worker: Worker,
    /// Del más reciente al más antiguo; nunca está vacía.
    chats: Vec<Chat>,
    current: usize,
    view: View,
    input: String,
    /// Si el cuadro de mensaje tenía el foco en el último fotograma.
    input_focused: bool,
    generating: Option<u64>,
    loading: Option<PathBuf>,
    model: Option<Loaded>,
    /// Reparto actual de la memoria automática.
    memory_status: String,
    local: Vec<PathBuf>,
    /// Modelo pendiente de que el usuario confirme su borrado.
    pending_delete: Option<PathBuf>,
    /// Modelo cargado que se borrará en cuanto el motor lo suelte.
    delete_after_unload: Option<PathBuf>,
    stats: String,
    error: Option<String>,
    query: String,
    searching: bool,
    repos: Vec<hub::Repo>,
    repo: Option<String>,
    files: Vec<hub::RepoFile>,
    download: Option<Download>,
}

fn gib(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

fn new_chat(settings: &Settings) -> Chat {
    let id = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_millis() as u64);
    Chat { id, title: "Chat nuevo".into(), messages: Vec::new(), settings: settings.clone() }
}

impl Studio {
    pub fn new(store: Store) -> Self {
        let config = store.config();
        let mut chats = store.chats();
        if chats.is_empty() {
            chats.push(new_chat(&config.defaults));
        }
        Self {
            local: store.local_models(),
            view: if config.last_model.is_some() { View::Chat } else { View::Models },
            worker: Worker::start(),
            store,
            config,
            chats,
            current: 0,
            input: String::new(),
            input_focused: false,
            generating: None,
            loading: None,
            model: None,
            memory_status: String::new(),
            stats: String::new(),
            error: None,
            query: String::new(),
            searching: false,
            repos: Vec::new(),
            repo: None,
            files: Vec::new(),
            download: None,
            pending_delete: None,
            delete_after_unload: None,
        }
    }

    fn check<T>(&mut self, result: anyhow::Result<T>) {
        if let Err(e) = result {
            self.error = Some(format!("{e:#}"));
        }
    }

    fn save_chat(&mut self, index: usize) {
        let result = self.store.save_chat(&self.chats[index]);
        self.check(result);
    }

    fn save_config(&mut self) {
        let result = self.store.save_config(&self.config);
        self.check(result);
    }

    fn load(&mut self, path: PathBuf) {
        self.stop();
        self.error = None;
        self.model = None;
        self.loading = Some(path.clone());
        self.memory_status.clear();
        self.worker.send(Command::Load(path, self.config.memory));
    }

    fn delete_model(&mut self, path: PathBuf) {
        // Windows no deja borrar un archivo mapeado: primero se descarga de memoria.
        if self.model.as_ref().is_some_and(|m| m.path == path) {
            self.stop();
            self.delete_after_unload = Some(path);
            self.worker.send(Command::Unload);
        } else {
            self.remove_file(&path);
        }
    }

    fn remove_file(&mut self, path: &Path) {
        let result = self.store.delete_model(path);
        if result.is_ok() && self.config.last_model.as_deref() == Some(path) {
            self.config.last_model = None;
            self.save_config();
        }
        self.check(result);
        self.local = self.store.local_models();
    }

    fn stop(&mut self) {
        self.worker.cancel.store(true, Ordering::Relaxed);
    }

    fn send_message(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.generating.is_some() || self.model.is_none() {
            return;
        }
        self.input.clear();
        self.error = None;
        self.stats.clear();
        let chat = &mut self.chats[self.current];
        if chat.messages.is_empty() {
            chat.title = text.chars().take(22).collect::<String>().replace('\n', " ");
        }
        chat.messages.push(Message::new(true, text));
        let messages = chat.messages.clone();
        chat.messages.push(Message::new(false, ""));
        let (id, settings) = (chat.id, chat.settings.clone());
        self.generating = Some(id);
        self.save_chat(self.current);
        self.worker.send(Command::Generate { chat: id, messages, settings });
    }

    fn finish(&mut self, id: u64, result: Result<Stats, String>) {
        self.generating = None;
        match result {
            Ok(s) => {
                let speed = |n: usize, secs: f32| if secs > 0.0 { n as f32 / secs } else { 0.0 };
                self.stats = format!(
                    "Prompt {} tokens ({} en caché, {:.1} t/s) · respuesta {} tokens ({:.1} t/s){}",
                    s.prompt_tokens,
                    s.reused_tokens,
                    speed(s.prompt_tokens - s.reused_tokens, s.prompt_secs),
                    s.generated,
                    speed(s.generated, s.gen_secs),
                    if s.dropped > 0 {
                        format!(" · {} mensajes antiguos fuera del contexto", s.dropped)
                    } else {
                        String::new()
                    },
                );
            }
            Err(e) => self.error = Some(e),
        }
        if let Some(i) = self.chats.iter().position(|c| c.id == id) {
            // Una respuesta vacía no se conserva.
            let empty = |m: &Message| !m.user && m.text.is_empty() && m.steps.is_empty();
            if self.chats[i].messages.last().is_some_and(empty) {
                self.chats[i].messages.pop();
            }
            self.save_chat(i);
        }
    }

    fn poll(&mut self) {
        while let Ok(event) = self.worker.events.try_recv() {
            match event {
                Event::Loaded { path, info, context_length, tools } => {
                    self.loading = None;
                    if !path.starts_with(self.store.models_dir()) && !self.config.external.contains(&path) {
                        self.config.external.push(path.clone());
                    }
                    self.config.last_model = Some(path.clone());
                    self.save_config();
                    self.model = Some(Loaded { path, info, context_length, tools });
                    self.view = View::Chat;
                }
                Event::LoadFailed(e) => {
                    self.loading = None;
                    self.error = Some(e);
                }
                Event::Memory(text) => self.memory_status = text,
                Event::Unloaded => {
                    self.memory_status.clear();
                    self.model = None;
                    if let Some(path) = self.delete_after_unload.take() {
                        self.remove_file(&path);
                    }
                }
                Event::Text { chat, text } => {
                    let chat = self.chats.iter_mut().find(|c| c.id == chat);
                    if let Some(m) = chat.and_then(|c| c.messages.last_mut()).filter(|m| !m.user) {
                        m.text.push_str(&text);
                    }
                }
                Event::Tool { chat, step } => {
                    let chat = self.chats.iter_mut().find(|c| c.id == chat);
                    if let Some(m) = chat.and_then(|c| c.messages.last_mut()).filter(|m| !m.user) {
                        m.text.clear();
                        m.steps.push(step);
                    }
                }
                Event::Done { chat, result } => self.finish(chat, result),
                Event::Repos(result) => {
                    self.searching = false;
                    match result {
                        Ok(repos) => {
                            if repos.is_empty() {
                                self.error = Some("sin resultados".into());
                            }
                            self.repos = repos;
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                Event::Files(repo, result) => {
                    self.searching = false;
                    match result {
                        Ok(files) => {
                            self.repo = Some(repo);
                            self.files = files;
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                Event::Progress(done, total) => {
                    if let Some(d) = &mut self.download {
                        (d.done, d.total) = (done, total);
                    }
                }
                Event::Downloaded(result) => {
                    self.download = None;
                    self.local = self.store.local_models();
                    match result {
                        Ok(path) => self.load(path),
                        Err(e) => self.error = Some(e),
                    }
                }
            }
        }
    }

    fn sidebar(&mut self, ui: &mut Ui<'_>) {
        ui.column().w(250).h_fill().p(10).gap(8).bg_surface().children(|ui| {
            if ui.button("+ Nuevo chat").primary().clicked() {
                // Un chat vacío se reutiliza en lugar de acumular copias.
                if !self.chats[0].messages.is_empty() {
                    self.chats.insert(0, new_chat(&self.config.defaults));
                } else {
                    self.chats[0].settings = self.config.defaults.clone();
                }
                self.current = 0;
                self.view = View::Chat;
            }
            let (mut open, mut delete) = (None, None);
            ui.scroll().fill().gap(4).children(|ui| {
                for (i, chat) in self.chats.iter().enumerate() {
                    ui.key(chat.id, |ui| {
                        ui.row().w_fill().gap(4).children(|ui| {
                            let button = ui.button(&chat.title).w(188);
                            let button = if i == self.current { button.outline() } else { button.ghost() };
                            if button.clicked() {
                                open = Some(i);
                            }
                            if ui.button("×").ghost().small().tooltip("Eliminar chat").clicked() {
                                delete = Some(i);
                            }
                        });
                    });
                }
            });
            if let Some(i) = open {
                self.current = i;
                self.view = View::Chat;
                self.stats.clear();
            }
            if let Some(i) = delete {
                self.delete_chat(i);
            }
            if ui.button("Modelos").w_fill().clicked() {
                self.view = View::Models;
                self.local = self.store.local_models();
            }
            if ui.button("Ajustes").w_fill().clicked() {
                self.view = View::Settings;
            }
        });
    }

    fn delete_chat(&mut self, i: usize) {
        let id = self.chats[i].id;
        if self.generating == Some(id) {
            self.stop();
        }
        // Un chat sin mensajes nunca llegó a guardarse.
        if !self.chats[i].messages.is_empty() {
            let result = self.store.delete_chat(id);
            self.check(result);
        }
        self.chats.remove(i);
        if self.chats.is_empty() {
            self.chats.push(new_chat(&self.config.defaults));
        }
        if i < self.current {
            self.current -= 1;
        }
        self.current = self.current.min(self.chats.len() - 1);
    }

    fn chat_view(&mut self, ui: &mut Ui<'_>) {
        let status = match (&self.loading, &self.model) {
            (Some(p), _) => format!("Cargando {}…", file_name(p)),
            (None, Some(m)) => file_name(&m.path),
            (None, None) => "Sin modelo: elige uno en «Modelos»".into(),
        };
        ui.text(status).muted();
        if !self.memory_status.is_empty() {
            ui.text(&self.memory_status).muted();
        }

        let chat = &self.chats[self.current];
        ui.key(("mensajes", chat.id), |ui| {
            ui.scroll().fill().gap(10).stick_to_end().children(|ui| {
                for (i, m) in chat.messages.iter().enumerate() {
                    ui.key(i, |ui| {
                        let bubble = ui.column().w_fill().p(10).gap(4).rounded_md();
                        let bubble = if m.user { bubble.bg_muted() } else { bubble.bordered() };
                        bubble.children(|ui| {
                            ui.text(if m.user { "Tú" } else { "Asistente" }).muted();
                            for step in &m.steps {
                                if !step.before.is_empty() {
                                    ui.text(&step.before).selectable();
                                }
                                ui.text(format_args!("Herramienta: {} → {}", step.call, step.result))
                                    .muted()
                                    .selectable();
                            }
                            if m.text.is_empty() {
                                if m.steps.is_empty() {
                                    ui.text("…");
                                }
                            } else {
                                ui.text(&m.text).selectable();
                            }
                        });
                    });
                }
            });
        });
        if !self.stats.is_empty() {
            ui.text(&self.stats).muted();
        }

        // Intro envía y Mayús+Intro salta de línea. La tecla se toma antes de declarar el
        // cuadro, para que no inserte además el salto.
        let shift = ui.input().shift;
        let mut send = self.input_focused && !shift && ui.take_key(Key::Enter);
        let mut focused = false;
        ui.row().w_fill().gap(8).children(|ui| {
            let input = ui
                .textarea(&mut self.input)
                .multiline(2)
                .max_rows(8)
                .placeholder("Escribe un mensaje (Intro envía, Mayús+Intro salta de línea)");
            focused = input.response().focused();
            if self.generating.is_some() {
                if ui.button("Detener").danger().clicked() {
                    self.stop();
                }
            } else {
                let ready = self.model.is_some() && !self.input.trim().is_empty();
                send |= ui.button("Enviar").primary().disabled(!ready).clicked();
            }
        });
        self.input_focused = focused;
        if send {
            self.send_message();
        }
    }

    fn models_view(&mut self, ui: &mut Ui<'_>) {
        ui.scroll().fill().gap(10).children(|ui| {
            if let Some(model) = &self.model {
                let mut unload = false;
                ui.card().children(|ui| {
                    ui.heading("Modelo cargado");
                    for (name, value) in &model.info {
                        ui.text(format_args!("{name}: {value}"));
                    }
                    unload = ui.button("Descargar de memoria").clicked();
                });
                if unload {
                    self.stop();
                    self.worker.send(Command::Unload);
                }
            }
            if let Some(path) = &self.loading {
                ui.text(format_args!("Cargando {}…", file_name(path)));
            }

            ui.text(format_args!("Instrucciones de CPU en uso: {}", Isa::current().label())).muted();
            let before = self.config.memory;
            let options = Memory::options();
            ui.field("Memoria del modelo")
                .description("Con menos memoria, los pesos se leen del disco al usarlos.")
                .children(|ui| {
                    ui.select(&mut self.config.memory, &options);
                });
            if !self.memory_status.is_empty() {
                ui.text(&self.memory_status).muted();
            }
            if self.config.memory != before {
                self.save_config();
                // Se aplica al momento recargando el modelo en uso.
                let in_use = self.model.as_ref().map(|m| m.path.clone());
                if let Some(path) = self.loading.clone().or(in_use) {
                    self.load(path);
                }
            }

            ui.heading("Modelos en este equipo");
            let (mut load, mut delete, mut forget) = (None, None, None);
            let models_dir = self.store.models_dir();
            let external = self.config.external.iter().filter(|p| p.exists());
            for path in self.local.iter().chain(external) {
                let partial = path.extension().is_some_and(|x| x == "part");
                let own = path.parent() == Some(&models_dir);
                // No se borra un archivo que se está cargando o escribiendo.
                let busy = self.loading.is_some() || (partial && self.download.is_some());
                ui.key(path, |ui| {
                    ui.row().w_fill().gap(8).children(|ui| {
                        let cannot_load = partial || self.loading.is_some();
                        if ui.button("Cargar").small().disabled(cannot_load).clicked() {
                            load = Some(path.clone());
                        }
                        if own {
                            if ui.button("Eliminar").small().danger().disabled(busy).clicked() {
                                delete = Some(path.clone());
                            }
                        } else if ui
                            .button("Quitar")
                            .small()
                            .ghost()
                            .tooltip("Lo quita de la lista sin borrar el archivo")
                            .clicked()
                        {
                            forget = Some(path.clone());
                        }
                        let size = std::fs::metadata(path).map_or(0, |m| m.len());
                        let note = if partial { " · descarga incompleta" } else { "" };
                        ui.text(format_args!("{}  ({}){note}", file_name(path), gib(size)));
                    });
                });
            }
            if let Some(path) = delete {
                self.pending_delete = Some(path);
                ui.open_dialog("eliminar-modelo");
            }
            if let Some(path) = forget {
                self.config.external.retain(|p| *p != path);
                if self.config.last_model.as_ref() == Some(&path) {
                    self.config.last_model = None;
                }
                self.save_config();
            }
            if let Some(path) = &self.pending_delete {
                let confirmed = ui
                    .alert_dialog("eliminar-modelo", "¿Eliminar el modelo del disco?")
                    .description(format_args!(
                        "Se borrará {} de forma permanente.",
                        file_name(path)
                    ))
                    .cancel("Cancelar")
                    .confirm("Eliminar")
                    .danger()
                    .confirmed();
                if confirmed {
                    ui.close_dialog("eliminar-modelo");
                    if let Some(path) = self.pending_delete.take() {
                        self.delete_model(path);
                    }
                }
            }
            if ui.button("Abrir archivo .gguf…").clicked() {
                ui.show_file_dialog("abrir", FileDialog::open_file().filter("GGUF", &["gguf"]));
            }
            if let Some(path) = ui.file_dialog_result("abrir").and_then(|p| p.first()) {
                load = Some(path.clone());
            }
            if let Some(path) = load {
                self.load(path);
            }

            ui.heading("Descargar de Hugging Face");
            let mut search = false;
            ui.row().w_fill().gap(8).children(|ui| {
                search = ui
                    .text_input(&mut self.query)
                    .placeholder("Buscar, p. ej. qwen2.5 instruct gguf")
                    .submitted();
                search |= ui.button("Buscar").loading(self.searching).clicked();
            });
            if search && !self.searching && !self.query.trim().is_empty() {
                self.searching = true;
                self.error = None;
                self.repo = None;
                let query = self.query.trim().to_string();
                self.worker.notify.spawn(move |_| {
                    Event::Repos(hub::search(&query).map_err(|e| format!("{e:#}")))
                });
            }
            self.download_status(ui);
            match self.repo.clone() {
                Some(repo) => self.file_list(ui, &repo),
                None => self.repo_list(ui),
            }
        });
    }

    fn download_status(&mut self, ui: &mut Ui<'_>) {
        let Some(d) = &self.download else { return };
        let fraction = d.total.map(|t| d.done as f64 / t.max(1) as f64);
        ui.text(format_args!("{}: {} / {}", d.name, gib(d.done), d.total.map_or("?".into(), gib)));
        ui.progress(fraction);
        if ui.button("Cancelar descarga").small().clicked() {
            d.cancel.store(true, Ordering::Relaxed);
        }
    }

    fn repo_list(&mut self, ui: &mut Ui<'_>) {
        let mut chosen = None;
        for repo in &self.repos {
            ui.key(&repo.id, |ui| {
                ui.row().w_fill().gap(8).children(|ui| {
                    if ui.button("Ver archivos").small().clicked() {
                        chosen = Some(repo.id.clone());
                    }
                    ui.text(format_args!("{}  ·  {} descargas", repo.id, repo.downloads));
                });
            });
        }
        if let Some(repo) = chosen {
            self.searching = true;
            self.worker.notify.spawn(move |_| {
                let files = hub::files(&repo).map_err(|e| format!("{e:#}"));
                Event::Files(repo, files)
            });
        }
    }

    fn file_list(&mut self, ui: &mut Ui<'_>, repo: &str) {
        ui.text(repo);
        if ui.button("← Volver a los resultados").ghost().small().clicked() {
            self.repo = None;
            return;
        }
        if self.files.is_empty() {
            ui.text("Este repositorio no tiene archivos .gguf compatibles.").muted();
        }
        let mut chosen = None;
        for file in &self.files {
            ui.key(&file.path, |ui| {
                ui.row().w_fill().gap(8).children(|ui| {
                    let busy = self.download.is_some();
                    if ui.button("Descargar y cargar").small().disabled(busy).clicked() {
                        chosen = Some(file.path.clone());
                    }
                    ui.text(format_args!("{}  ({})", file.path, gib(file.size)));
                });
            });
        }
        if let Some(file) = chosen {
            let cancel = Arc::new(AtomicBool::new(false));
            self.error = None;
            self.download =
                Some(Download { name: file.clone(), done: 0, total: None, cancel: cancel.clone() });
            let (repo, dir) = (repo.to_string(), self.store.models_dir());
            self.worker.notify.spawn(move |notify| {
                let result = hub::download(&repo, &file, &dir, &cancel, |done, total| {
                    notify.send(Event::Progress(done, total))
                });
                Event::Downloaded(result.map_err(|e| format!("{e:#}")))
            });
        }
    }

    fn settings_view(&mut self, ui: &mut Ui<'_>) {
        let max_ctx = self.model.as_ref().map_or(131_072, |m| m.context_length).max(512);
        let tools_label = if self.model.as_ref().is_some_and(|m| !m.tools) {
            "Herramientas: calculadora y fecha actual (el modelo cargado no las admite)"
        } else {
            "Herramientas: calculadora y fecha actual (modelos Qwen)"
        };
        let s = &mut self.chats[self.current].settings;
        let before = s.clone();
        let (mut as_default, mut reset) = (false, false);
        ui.scroll().fill().gap(12).children(|ui| {
            ui.heading("Ajustes de este chat");
            ui.field("Contexto (tokens)").children(|ui| {
                ui.number_input(&mut s.n_ctx, 256..=max_ctx).step(256);
            });
            ui.field("Longitud máxima de la respuesta").children(|ui| {
                ui.number_input(&mut s.max_tokens, 16..=32_768).step(16);
            });
            ui.field(format_args!("Temperatura: {:.2}", s.temperature)).children(|ui| {
                ui.slider(&mut s.temperature, 0.0..=2.0).step(0.05);
            });
            ui.field(format_args!("Top-p: {:.2}", s.top_p)).children(|ui| {
                ui.slider(&mut s.top_p, 0.05..=1.0).step(0.01);
            });
            ui.field(format_args!("Min-p: {:.2}", s.min_p)).children(|ui| {
                ui.slider(&mut s.min_p, 0.0..=0.5).step(0.01);
            });
            ui.field("Top-k (0 = sin límite)").children(|ui| {
                ui.number_input(&mut s.top_k, 0..=1000);
            });
            ui.field(format_args!("Penalización por repetición: {:.2}", s.repeat_penalty))
                .children(|ui| {
                    ui.slider(&mut s.repeat_penalty, 1.0..=2.0).step(0.01);
                });
            ui.field("Semilla (-1 = aleatoria)").children(|ui| {
                ui.number_input(&mut s.seed, -1..=i64::from(u32::MAX));
            });
            ui.field("Hilos de CPU").children(|ui| {
                ui.number_input(&mut s.threads, 1..=256);
            });
            ui.switch(&mut s.thinking, "Razonamiento (modelos Qwen3)");
            ui.switch(&mut s.tools, tools_label);
            ui.field("Prompt de sistema").children(|ui| {
                ui.textarea(&mut s.system_prompt).multiline(3).max_rows(10);
            });
            ui.row().gap(8).children(|ui| {
                as_default = ui.button("Usar como predeterminados").clicked();
                reset = ui.button("Restaurar valores de fábrica").ghost().clicked();
            });
        });
        if reset {
            *s = Settings::default();
        }
        let changed = *s != before;
        if as_default {
            self.config.defaults = s.clone();
            self.save_config();
        }
        if changed && !self.chats[self.current].messages.is_empty() {
            self.save_chat(self.current);
        }
    }
}

impl App for Studio {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        if self.worker.notify.waker.get().is_none() {
            let _ = self.worker.notify.waker.set(ui.waker());
            if let Some(path) = self.config.last_model.clone().filter(|p| p.exists()) {
                self.load(path);
            }
        }
        self.poll();

        ui.row().fill().children(|ui| {
            self.sidebar(ui);
            ui.column().fill().p(14).gap(10).children(|ui| {
                if let Some(error) = &self.error {
                    let mut close = false;
                    ui.row().w_fill().gap(8).children(|ui| {
                        ui.alert(error);
                        close = ui.button("×").ghost().small().clicked();
                    });
                    if close {
                        self.error = None;
                    }
                }
                match self.view {
                    View::Chat => self.chat_view(ui),
                    View::Models => self.models_view(ui),
                    View::Settings => self.settings_view(ui),
                }
            });
        });
    }
}
