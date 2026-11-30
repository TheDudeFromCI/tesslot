//! Persistent local training jobs using the shared native Remix trainer.
use super::{AppState, error, unimplemented};
use axum::{
    Json, Router,
    extract::{Path as RoutePath, State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, MutexGuard},
};
use tesslot_train::remix::{self, LocalInput, Observer, Optimizer};

const MAX_RECORD_BYTES: u64 = 1024 * 1024;
const MAX_STEPS: usize = 4000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    state_dir: PathBuf,
    datasets: BTreeMap<String, Dataset>,
    models: BTreeMap<String, Model>,
    #[serde(default)]
    runtimes: BTreeMap<String, PathBuf>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Dataset {
    export: PathBuf,
    validation: Option<PathBuf>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Model {
    directory: PathBuf,
    #[serde(default = "default_budget")]
    max_bytes: usize,
}
fn default_budget() -> usize {
    128 * 1024 * 1024
}
fn default_steps() -> usize {
    20
}
fn default_optimizer() -> Optimizer {
    Optimizer::Sgd
}

/// Start a full-parameter job using registered local inputs and an optional runtime profile.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CreateTrainingJob {
    /// Registered training dataset and optional validation set.
    pub dataset_id: String,
    /// Registered converted model.
    pub model_id: String,
    /// Training objective and parameter coverage.
    pub mode: super::TrainingMode,
    /// Total optimizer updates for this job.
    #[serde(default = "default_steps")]
    pub steps: usize,
    /// Cadence for durable recovery points.
    #[serde(default = "default_steps")]
    pub checkpoint_every: usize,
    /// Full-parameter optimizer. Defaults to SGD.
    #[serde(default = "default_optimizer")]
    pub optimizer: Optimizer,
    /// Override the optimizer\x27s default learning rate.
    pub learning_rate: Option<f32>,
    /// Optional registered device plan. Defaults to CPU FP32.
    #[serde(default)]
    pub runtime_id: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Resume {
    runtime_id: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Running,
    Pausing,
    Stopping,
    Paused,
    Stopped,
    Interrupted,
    Completed,
    Failed,
}
impl Status {
    fn active(self) -> bool {
        matches!(self, Self::Running | Self::Pausing | Self::Stopping)
    }
    fn resumable(self) -> bool {
        matches!(self, Self::Paused | Self::Interrupted | Self::Failed)
    }
}
#[derive(Clone, Default, Deserialize, Serialize)]
struct Progress {
    step: u64,
    loss: Option<f64>,
    gradient_norm: Option<f64>,
    validation_loss: Option<f64>,
}
#[derive(Clone, Deserialize, Serialize)]
struct Checkpoint {
    slot: u8,
    progress: Progress,
}
#[derive(Clone, Deserialize, Serialize)]
struct Job {
    version: u8,
    request: CreateTrainingJob,
    status: Status,
    dataset: Dataset,
    model: Model,
    runtime: Option<PathBuf>,
    checkpoint: Option<Checkpoint>,
}

impl Job {
    fn saved_progress(&self) -> Progress {
        self.checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.progress.clone())
            .unwrap_or_default()
    }

    fn view(&self, id: &str, live: Option<&Progress>) -> serde_json::Value {
        let durable = self.saved_progress();
        let progress = live.unwrap_or(&durable);
        serde_json::json!({
            "id": id,
            "status": self.status,
            "dataset_id": self.request.dataset_id,
            "model_id": self.request.model_id,
            "runtime_id": self.request.runtime_id.as_deref().unwrap_or("cpu"),
            "optimizer": self.request.optimizer,
            "steps": self.request.steps,
            "checkpoint_every": self.request.checkpoint_every,
            "checkpoint_step": self.checkpoint.as_ref().map(|c| c.progress.step),
            "progress": progress,
            "error": (self.status == Status::Failed).then_some("Training failed. See the server log."),
        })
    }
}

#[derive(Default)]
struct Inner {
    jobs: BTreeMap<String, Job>,
    live: Option<Progress>,
    worker: bool,
    shutting_down: bool,
}

pub(super) struct Service {
    catalog: Catalog,
    root: PathBuf,
    inner: Mutex<Inner>,
    idle: Condvar,
    _lock: File,
}

fn read_json<T: DeserializeOwned>(path: &Path) -> io::Result<T> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_RECORD_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_RECORD_BYTES {
        return Err(io::Error::other("training JSON exceeds its byte limit"));
    }
    serde_json::from_slice(&bytes).map_err(io::Error::other)
}

fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

fn write_job(path: &Path, job: &Job) -> io::Result<()> {
    let mut temp = tempfile::NamedTempFile::new_in(path)?;
    serde_json::to_writer(temp.as_file_mut(), job).map_err(io::Error::other)?;
    temp.as_file_mut().flush()?;
    temp.as_file().sync_all()?;
    temp.persist(path.join("job.json"))?;
    sync_directory(path)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl Service {
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        let path = path.canonicalize()?;
        let parent = path
            .parent()
            .ok_or_else(|| io::Error::other("catalog has no parent"))?;
        let mut catalog: Catalog = read_json(&path)?;
        if catalog.datasets.is_empty()
            || catalog.models.is_empty()
            || catalog.runtimes.contains_key("cpu")
            || catalog
                .datasets
                .keys()
                .chain(catalog.models.keys())
                .chain(catalog.runtimes.keys())
                .any(|id| !valid_id(id))
        {
            return Err(io::Error::other(
                "catalog needs datasets, models and valid IDs; cpu is reserved",
            ));
        }
        for dataset in catalog.datasets.values_mut() {
            dataset.export = parent.join(&dataset.export).canonicalize()?;
            if let Some(validation) = &mut dataset.validation {
                *validation = parent.join(&validation).canonicalize()?;
            }
        }
        for model in catalog.models.values_mut() {
            model.directory = parent.join(&model.directory).canonicalize()?;
            if !model.directory.is_dir() || model.max_bytes == 0 {
                return Err(io::Error::other("invalid model directory or byte budget"));
            }
        }
        for runtime in catalog.runtimes.values_mut() {
            *runtime = parent.join(&runtime).canonicalize()?;
        }
        let root = parent.join(&catalog.state_dir);
        fs::create_dir_all(&root)?;
        let root = root.canonicalize()?;
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(".lock"))?;
        lock.try_lock().map_err(io::Error::other)?;
        let mut jobs = BTreeMap::new();
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            let id = entry.file_name().to_string_lossy().into_owned();
            if !id.starts_with("job-") || !valid_id(&id) || !entry.file_type()?.is_dir() {
                continue;
            }
            let record = entry.path().join("job.json");
            if !record.try_exists()? {
                continue;
            }
            let mut job: Job = read_json(&record)?;
            if job.version != 1
                || !(1..=MAX_STEPS).contains(&job.request.steps)
                || job.request.checkpoint_every == 0
                || job
                    .checkpoint
                    .as_ref()
                    .is_some_and(|c| c.slot > 1 || c.progress.step > job.request.steps as u64)
            {
                return Err(io::Error::other("invalid training job record"));
            }
            if job.status.active() {
                job.status = match job.status {
                    Status::Stopping => Status::Stopped,
                    Status::Pausing => Status::Paused,
                    _ => Status::Interrupted,
                };
                write_job(&entry.path(), &job)?;
            }
            jobs.insert(id, job);
        }
        Ok(Self {
            catalog,
            root,
            inner: Mutex::new(Inner {
                jobs,
                ..Inner::default()
            }),
            idle: Condvar::new(),
            _lock: lock,
        })
    }

    fn state(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn persist(&self, state: &mut Inner, id: &str, job: Job) -> io::Result<()> {
        write_job(&self.root.join(id), &job)?;
        state.jobs.insert(id.into(), job);
        Ok(())
    }

    fn runtime(&self, id: Option<&str>) -> Result<Option<PathBuf>, Failure> {
        match id {
            None | Some("cpu") => Ok(None),
            Some(id) => self
                .catalog
                .runtimes
                .get(id)
                .cloned()
                .map(Some)
                .ok_or(Failure::Invalid),
        }
    }

    fn start(self: &Arc<Self>, request: CreateTrainingJob) -> Result<serde_json::Value, Failure> {
        if !(1..=MAX_STEPS).contains(&request.steps)
            || !(1..=MAX_STEPS).contains(&request.checkpoint_every)
            || request
                .learning_rate
                .is_some_and(|rate| !rate.is_finite() || rate <= 0.0)
        {
            return Err(Failure::Invalid);
        }
        let dataset = self
            .catalog
            .datasets
            .get(&request.dataset_id)
            .cloned()
            .ok_or(Failure::Invalid)?;
        let model = self
            .catalog
            .models
            .get(&request.model_id)
            .cloned()
            .ok_or(Failure::Invalid)?;
        let runtime = self.runtime(request.runtime_id.as_deref())?;
        let mut state = self.state();
        Self::admit(&state)?;
        let directory = tempfile::Builder::new()
            .prefix("job-")
            .tempdir_in(&self.root)?;
        let id = directory
            .path()
            .file_name()
            .ok_or_else(|| io::Error::other("missing job ID"))?
            .to_string_lossy()
            .into_owned();
        let job = Job {
            version: 1,
            request,
            status: Status::Running,
            dataset,
            model,
            runtime,
            checkpoint: None,
        };
        write_job(directory.path(), &job)?;
        let _ = directory.keep();
        sync_directory(&self.root)?;
        state.jobs.insert(id.clone(), job.clone());
        self.launch(state, &id, job)
    }

    fn admit(state: &Inner) -> Result<(), Failure> {
        if state.worker || state.shutting_down {
            return Err(Failure::Conflict);
        }
        Ok(())
    }

    fn resume(self: &Arc<Self>, id: &str, resume: Resume) -> Result<serde_json::Value, Failure> {
        let mut state = self.state();
        Self::admit(&state)?;
        let mut job = state.jobs.get(id).cloned().ok_or(Failure::Missing)?;
        if !job.status.resumable() || job.saved_progress().step >= job.request.steps as u64 {
            return Err(Failure::Conflict);
        }
        if let Some(runtime_id) = resume.runtime_id {
            job.runtime = self.runtime(Some(&runtime_id))?;
            job.request.runtime_id = Some(runtime_id);
        }
        job.status = Status::Running;
        self.persist(&mut state, id, job.clone())?;
        self.launch(state, id, job)
    }

    fn launch(
        self: &Arc<Self>,
        mut state: MutexGuard<'_, Inner>,
        id: &str,
        job: Job,
    ) -> Result<serde_json::Value, Failure> {
        let result = job.view(id, None);
        state.live = Some(job.saved_progress());
        state.worker = true;
        let service = self.clone();
        let worker_id = id.to_string();
        let launched = std::thread::Builder::new()
            .name(worker_id.clone())
            .spawn(move || {
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    service.run(&worker_id, job)
                }));
                let error = match run {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(error.to_string()),
                    Err(_) => Some("training worker panicked".into()),
                };
                service.worker_exited(&worker_id, error);
            });
        if let Err(error) = launched {
            drop(state);
            self.worker_exited(id, Some(error.to_string()));
            return Err(error.into());
        }
        Ok(result)
    }

    fn run(self: &Arc<Self>, id: &str, job: Job) -> remix::Result<()> {
        let progress = job.saved_progress();
        let resume = job
            .checkpoint
            .as_ref()
            .map(|c| self.checkpoint_path(id, c.slot));
        let local = LocalInput {
            pretrained: Some(job.model.directory.clone()),
            runtime: job.runtime,
            max_bytes: job.model.max_bytes,
        };
        let options = remix::Options {
            export: job.dataset.export,
            validation_export: job.dataset.validation,
            tokenizer_file: job.model.directory.join("tokenizer.json"),
            output: None,
            checkpoint_every: None,
            steps: job.request.steps - progress.step as usize,
            windows: None,
            seed: None,
            resume,
            recompute: true,
            optimizer: Some(job.request.optimizer),
            learning_rate: job.request.learning_rate,
            single_target: false,
        };
        remix::run(
            options,
            Some(local),
            &mut Worker {
                service: self,
                id,
                progress,
                started: false,
            },
        )
    }

    fn checkpoint_path(&self, id: &str, slot: u8) -> PathBuf {
        self.root.join(id).join(format!("checkpoint-{slot}"))
    }

    fn worker_exited(&self, id: &str, failure: Option<String>) {
        let mut state = self.state();
        if let Some(mut job) = state.jobs.get(id).cloned()
            && job.status.active()
        {
            eprintln!(
                "Training job {id}: {}",
                failure
                    .as_deref()
                    .unwrap_or("worker exited before committing its state")
            );
            job.status = Status::Failed;
            if let Err(error) = self.persist(&mut state, id, job.clone()) {
                eprintln!("Training job {id}: could not persist failure: {error}");
                state.jobs.insert(id.into(), job);
            }
        }
        state.live = None;
        state.worker = false;
        self.idle.notify_all();
    }

    fn control(&self, id: &str, stop: bool) -> Result<serde_json::Value, Failure> {
        let mut state = self.state();
        let mut job = state.jobs.get(id).cloned().ok_or(Failure::Missing)?;
        job.status = match (job.status, stop) {
            (Status::Running | Status::Pausing, false) => Status::Pausing,
            (Status::Running | Status::Pausing | Status::Stopping, true) => Status::Stopping,
            (Status::Paused | Status::Interrupted, true) => Status::Stopped,
            _ => return Err(Failure::Conflict),
        };
        self.persist(&mut state, id, job.clone())?;
        Ok(job.view(id, state.live.as_ref().filter(|_| job.status.active())))
    }

    pub(super) fn shutdown(&self) {
        let mut state = self.state();
        state.shutting_down = true;
        if let Some((id, job)) = state
            .jobs
            .iter()
            .find(|(_, job)| job.status == Status::Running)
        {
            let (id, mut job) = (id.clone(), job.clone());
            job.status = Status::Pausing;
            if let Err(error) = self.persist(&mut state, &id, job) {
                eprintln!("Training job {id}: could not persist shutdown request: {error}");
            }
        }
        while state.worker {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

struct Worker<'a> {
    service: &'a Service,
    id: &'a str,
    progress: Progress,
    started: bool,
}

impl Observer for Worker<'_> {
    fn event(&mut self, event: serde_json::Value) {
        match event["event"].as_str() {
            Some("optimizer_updated") => {
                self.progress.step = event["metrics"]["step"]
                    .as_u64()
                    .expect("native update step");
                self.progress.loss = event["metrics"]["loss"].as_f64();
                self.progress.gradient_norm = event["metrics"]["gradient_norm"].as_f64();
            }
            Some("validation_evaluated") => self.progress.validation_loss = event["loss"].as_f64(),
            _ => return,
        }
        self.service.state().live = Some(self.progress.clone());
    }

    fn boundary(
        &mut self,
        step: u64,
        finished: bool,
        save: &dyn Fn(&Path) -> remix::Result<()>,
    ) -> remix::Result<bool> {
        if !self.started {
            if step != self.progress.step {
                return Err("checkpoint step differs from job record".into());
            }
            self.started = true;
        }
        let service = self.service;
        let mut state = service.state();
        let job = &state.jobs[self.id];
        let mut terminal = boundary_status(job.status, finished, state.shutting_down);
        let interval = job.request.checkpoint_every as u64;
        let previous_slot = job.checkpoint.as_ref().map(|c| c.slot);
        if terminal.is_none()
            && (step == 0 || !step.is_multiple_of(interval) || job.saved_progress().step == step)
        {
            return Ok(true);
        }
        let next_slot = previous_slot.map_or(0, |slot| 1 - slot);
        let path = service.checkpoint_path(self.id, next_slot);
        drop(state);
        remove_checkpoint(&path)?;
        save(&path)?;
        state = service.state();
        let mut job = state.jobs[self.id].clone();
        terminal = boundary_status(job.status, finished, state.shutting_down);
        self.progress.step = step;
        job.checkpoint = Some(Checkpoint {
            slot: next_slot,
            progress: self.progress.clone(),
        });
        if let Some(status) = terminal {
            job.status = status;
        }
        service.persist(&mut state, self.id, job)?;
        drop(state);
        if let Some(slot) = previous_slot
            && let Err(error) = remove_checkpoint(&service.checkpoint_path(self.id, slot))
        {
            eprintln!(
                "Training job {}: old checkpoint cleanup failed: {error}",
                self.id
            );
        }
        Ok(terminal.is_none())
    }
}

fn boundary_status(status: Status, finished: bool, shutdown: bool) -> Option<Status> {
    if finished {
        return Some(Status::Completed);
    }
    match status {
        Status::Stopping => Some(Status::Stopped),
        Status::Pausing => Some(Status::Paused),
        _ if shutdown => Some(Status::Paused),
        _ => None,
    }
}

fn remove_checkpoint(path: &Path) -> io::Result<()> {
    match fs::remove_dir_all(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

enum Failure {
    Conflict,
    Missing,
    Invalid,
    Storage,
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        eprintln!("Training job storage: {error}");
        Self::Storage
    }
}

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        match self {
            Self::Conflict => error(
                StatusCode::CONFLICT,
                "job_conflict",
                "A worker is busy or the action is invalid in this job state.",
            ),
            Self::Missing => error(
                StatusCode::NOT_FOUND,
                "job_not_found",
                "Unknown training job.",
            ),
            Self::Invalid => error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_job",
                "Check the registered dataset, model, runtime and training options.",
            ),
            Self::Storage => error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "job_storage",
                "Could not persist training job state. See the server log.",
            ),
        }
    }
}

fn respond(result: Result<serde_json::Value, Failure>, success: StatusCode) -> Response {
    match result {
        Ok(value) => (success, Json(value)).into_response(),
        Err(error) => error.into_response(),
    }
}

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/training/datasets", get(datasets).post(unimplemented))
        .route("/training/jobs", get(list).post(create))
        .route("/training/jobs/{id}", get(detail))
        .route("/training/jobs/{id}/pause", post(pause))
        .route("/training/jobs/{id}/stop", post(stop))
        .route("/training/jobs/{id}/resume", post(resume))
}

async fn datasets(State(state): State<Arc<AppState>>) -> Response {
    let Some(service) = &state.jobs else {
        return unimplemented().await;
    };
    Json(serde_json::json!({
        "datasets": service.catalog.datasets.keys().collect::<Vec<_>>(),
        "models": service.catalog.models.keys().collect::<Vec<_>>(),
        "runtimes": std::iter::once("cpu").chain(service.catalog.runtimes.keys().map(String::as_str)).collect::<Vec<_>>(),
    })).into_response()
}

async fn list(State(state): State<Arc<AppState>>) -> Response {
    let Some(service) = &state.jobs else {
        return unimplemented().await;
    };
    let state = service.state();
    let jobs = state
        .jobs
        .iter()
        .map(|(id, job)| job.view(id, state.live.as_ref().filter(|_| job.status.active())))
        .collect::<Vec<_>>();
    Json(serde_json::json!({"jobs":jobs})).into_response()
}

async fn detail(State(state): State<Arc<AppState>>, RoutePath(id): RoutePath<String>) -> Response {
    let Some(service) = &state.jobs else {
        return unimplemented().await;
    };
    let state = service.state();
    respond(
        state
            .jobs
            .get(&id)
            .map(|job| job.view(&id, state.live.as_ref().filter(|_| job.status.active())))
            .ok_or(Failure::Missing),
        StatusCode::OK,
    )
}

async fn mutate(
    action: impl FnOnce() -> Result<serde_json::Value, Failure> + Send + 'static,
) -> Response {
    match tokio::task::spawn_blocking(action).await {
        Ok(result) => respond(result, StatusCode::ACCEPTED),
        Err(error) => {
            eprintln!("Training control task failed: {error}");
            Failure::Storage.into_response()
        }
    }
}

async fn create(
    State(state): State<Arc<AppState>>,
    request: Result<Json<CreateTrainingJob>, JsonRejection>,
) -> Response {
    let Some(service) = &state.jobs else {
        return unimplemented().await;
    };
    let Ok(Json(request)) = request else {
        return Failure::Invalid.into_response();
    };
    let service = service.clone();
    mutate(move || service.start(request)).await
}

async fn resume(
    State(state): State<Arc<AppState>>,
    RoutePath(id): RoutePath<String>,
    request: Result<Option<Json<Resume>>, JsonRejection>,
) -> Response {
    let Some(service) = &state.jobs else {
        return unimplemented().await;
    };
    let Ok(request) = request else {
        return Failure::Invalid.into_response();
    };
    let service = service.clone();
    mutate(move || {
        service.resume(
            &id,
            request.map(|Json(request)| request).unwrap_or_default(),
        )
    })
    .await
}

async fn pause(State(state): State<Arc<AppState>>, RoutePath(id): RoutePath<String>) -> Response {
    let Some(service) = &state.jobs else {
        return unimplemented().await;
    };
    let service = service.clone();
    mutate(move || service.control(&id, false)).await
}

async fn stop(State(state): State<Arc<AppState>>, RoutePath(id): RoutePath<String>) -> Response {
    let Some(service) = &state.jobs else {
        return unimplemented().await;
    };
    let service = service.clone();
    mutate(move || service.control(&id, true)).await
}
