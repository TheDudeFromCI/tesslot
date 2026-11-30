//! End-to-end managed Qwen training on the checked-in CPU fixture.
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

struct Server {
    child: Child,
    address: SocketAddr,
}

impl Server {
    fn start(root: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tesslot"))
            .args([
                "--config",
                "server.json",
                "serve",
                "--training-catalog",
                "catalog.json",
            ])
            .current_dir(root)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let address = output
            .lines()
            .map_while(std::result::Result::ok)
            .find_map(|line| line.strip_prefix("Server URL: http://")?.parse().ok())
            .unwrap_or_else(|| {
                let status = child.wait().unwrap();
                panic!("server exited during startup: {status}");
            });
        Self { child, address }
    }

    fn request(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        let mut connection =
            TcpStream::connect_timeout(&self.address, Duration::from_secs(5)).unwrap();
        connection
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        let body = if method == "POST" {
            body.to_string()
        } else {
            String::new()
        };
        write!(
            connection,
            "{method} /api/window-v1/{path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.address,
            body.len()
        ).unwrap();
        let mut raw = String::new();
        connection.read_to_string(&mut raw).unwrap();
        let (head, body) = raw.split_once("\r\n\r\n").unwrap();
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }

    fn post(&self, path: &str, body: Value, expected: u16) -> Value {
        let (status, body) = self.request("POST", path, body);
        assert_eq!(status, expected, "{body}");
        body
    }

    fn job(&self, id: &str) -> Value {
        let (status, job) = self.request("GET", &format!("training/jobs/{id}"), Value::Null);
        assert_eq!(status, 200, "{job}");
        job
    }

    fn wait(&self, id: &str, ready: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + Duration::from_secs(45);
        loop {
            let job = self.job(id);
            assert_ne!(job["status"], "failed", "{job}");
            if ready(&job) {
                return job;
            }
            assert!(Instant::now() < deadline, "job timed out: {job}");
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.kill();
    }
}

fn prepare(root: &Path) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let source = root.join("base");
    fs::create_dir(&source).unwrap();
    for file in ["config.json", "model.safetensors"] {
        fs::copy(fixtures.join("tiny-qwen").join(file), source.join(file)).unwrap();
    }
    fs::copy(
        fixtures.join("demo-tokenizer.json"),
        source.join("tokenizer.json"),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_tesslot"))
        .current_dir(root)
        .args([
            "convert-pretrained",
            "--input",
            "base",
            "--output",
            "converted",
            "--windows",
            "24",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let files = [
        ("server.json", json!({"bind":"127.0.0.1:0"})),
        (
            "catalog.json",
            json!({
                "state_dir": "jobs",
                "datasets": {
                    "pilot": {
                        "export": fixtures.join("pretrained-sweep-tiny/pilot-train.jsonl"),
                        "validation": fixtures.join("pretrained-sweep-tiny/pilot-validation.jsonl")
                    }
                },
                "models": {"tiny": {"directory":"converted"}},
                "runtimes": {"alternate":"runtime.json"}
            }),
        ),
        (
            "runtime.json",
            serde_json::to_value(tesslot_tensor::qwen::runtime::Plan::cpu(
                1,
                16 * 1024 * 1024,
            ))
            .unwrap(),
        ),
    ];
    for (name, content) in files {
        fs::write(root.join(name), content.to_string()).unwrap();
    }
}

fn request(steps: usize, checkpoint_every: usize) -> Value {
    json!({
        "dataset_id": "pilot",
        "model_id": "tiny",
        "mode": "full_parameter_sft",
        "steps": steps,
        "checkpoint_every": checkpoint_every
    })
}

fn current_checkpoint(root: &Path, id: &str) -> std::path::PathBuf {
    let job = root.join("jobs").join(id);
    let record: Value = serde_json::from_slice(&fs::read(job.join("job.json")).unwrap()).unwrap();
    let slot = record["checkpoint"]["slot"].as_u64().unwrap();
    job.join(format!("checkpoint-{slot}"))
}

#[test]
fn managed_remix_jobs_pause_resume_stop_and_recover_after_process_kill() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    prepare(root);
    let mut server = Server::start(root);
    let (_, status) = server.request("GET", "system/status", Value::Null);
    assert_eq!(status["capabilities"]["training"], "available");
    let (_, catalog) = server.request("GET", "training/datasets", Value::Null);
    assert_eq!(catalog["datasets"], json!(["pilot"]));
    assert_eq!(catalog["runtimes"], json!(["cpu", "alternate"]));
    server.post("training/jobs", json!({"export":"/tmp/example"}), 422);

    let mut long_run = request(4000, 2);
    long_run["optimizer"] = json!("adamw");
    let created = server.post("training/jobs", long_run, 202);
    let id = created["id"].as_str().unwrap();
    let path = format!("training/jobs/{id}");
    server.wait(id, |job| job["checkpoint_step"].as_u64().is_some());
    server.post("training/jobs", request(4, 2), 409);
    server.post(&format!("{path}/pause"), json!({}), 202);
    let paused = server.wait(id, |job| job["status"] == "paused");
    assert_eq!(paused["progress"]["step"], paused["checkpoint_step"]);
    assert!(paused["progress"]["loss"].as_f64().unwrap().is_finite());
    server.kill();

    let mut server = Server::start(root);
    assert_eq!(server.job(id), paused);
    let resumed = server.post(
        &format!("{path}/resume"),
        json!({"runtime_id":"alternate"}),
        202,
    );
    assert_eq!(resumed["runtime_id"], "alternate");
    let paused_at = paused["checkpoint_step"].as_u64().unwrap();
    server.wait(id, |job| {
        job["checkpoint_step"]
            .as_u64()
            .is_some_and(|step| step > paused_at)
    });
    server.kill();

    let server = Server::start(root);
    let interrupted = server.job(id);
    assert_eq!(interrupted["status"], "interrupted");
    assert_eq!(interrupted["runtime_id"], "alternate");
    assert_eq!(
        interrupted["progress"]["step"],
        interrupted["checkpoint_step"]
    );
    let recovered_step = interrupted["checkpoint_step"].as_u64().unwrap();
    let resumed = server.post(&format!("{path}/resume"), json!({"runtime_id":"cpu"}), 202);
    assert_eq!(resumed["progress"]["step"], recovered_step);
    server.wait(id, |job| {
        job["progress"]["step"].as_u64().unwrap() > recovered_step
    });
    server.post(&format!("{path}/stop"), json!({}), 202);
    let stopped = server.wait(id, |job| job["status"] == "stopped");
    assert_eq!(stopped["progress"]["step"], stopped["checkpoint_step"]);
    let checkpoint = current_checkpoint(root, id);
    assert!(checkpoint.join("model.safetensors").is_file());
    assert!(checkpoint.join("optimizer.safetensors").is_file());
    server.post(&format!("{path}/resume"), json!({}), 409);
}

#[test]
fn managed_remix_job_matches_foreground_training() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    prepare(root);
    let server = Server::start(root);
    let job = server.post("training/jobs", request(4, 2), 202);
    let id = job["id"].as_str().unwrap();
    let completed = server.wait(id, |job| job["status"] == "completed");
    assert_eq!(completed["checkpoint_step"], 4);
    assert!(
        completed["progress"]["validation_loss"]
            .as_f64()
            .unwrap()
            .is_finite()
    );
    let catalog: Value =
        serde_json::from_slice(&fs::read(root.join("catalog.json")).unwrap()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_tesslot"))
        .current_dir(root)
        .arg("train-remix-local")
        .arg(catalog["datasets"]["pilot"]["export"].as_str().unwrap())
        .args([
            "--validation-export",
            catalog["datasets"]["pilot"]["validation"].as_str().unwrap(),
            "--pretrained",
            "converted",
            "--tokenizer-file",
            "converted/tokenizer.json",
            "--optimizer",
            "sgd",
            "--recompute",
            "--steps",
            "4",
            "--output",
            "reference",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for file in ["manifest.json", "model.safetensors"] {
        assert_eq!(
            fs::read(current_checkpoint(root, id).join(file)).unwrap(),
            fs::read(root.join("reference").join(file)).unwrap()
        );
    }
}
