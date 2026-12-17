//! NoteTaker desktop shell.
//!
//! The installer is small: it carries this app, the AI service as a Python wheel, the dependency
//! lists and `uv` (a fast, self-contained Python package manager). On first launch the setup screen
//! calls `install_runtime`, which installs Python 3.11 and the AI libraries into
//! %LOCALAPPDATA%\NoteTaker\runtime: the NVIDIA (CUDA 12.6) build when the PC has a recent NVIDIA
//! driver, the CPU build otherwise. After that the service starts directly on every launch.

use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, RunEvent};

const PYTHON_VERSION: &str = "3.11";
const MIN_CUDA: (u32, u32) = (12, 6); // PyTorch cu126 build needs a driver that supports CUDA 12.6+

struct Backend {
    url: String,
    token: String,
    port: u16,
    dev: bool,
    child: Mutex<Option<Child>>,
    installing: AtomicBool,
}

#[derive(Serialize, Clone)]
struct Progress {
    step: usize,
    steps: usize,
    label: String,
    line: Option<String>,
}

#[derive(Serialize)]
struct RuntimeStatus {
    ready: bool,
    needs_update: bool,
    variant: Option<String>,
    gpu: Option<String>,
    cuda_version: Option<String>,
    recommended_variant: String,
    app_version: String,
}

// ----------------------------------------------------------------------------- paths
fn data_dir(app: &AppHandle) -> PathBuf {
    app.path()
        .local_data_dir()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("NoteTaker")
}

fn runtime_dir(app: &AppHandle) -> PathBuf {
    data_dir(app).join("runtime")
}

fn venv_python(app: &AppHandle) -> PathBuf {
    let venv = runtime_dir(app).join("venv");
    if cfg!(windows) {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

fn resource(app: &AppHandle, rel: &str) -> Result<PathBuf, String> {
    let p = app.path().resource_dir().map_err(|e| e.to_string())?.join(rel);
    if p.exists() {
        Ok(p)
    } else {
        Err(format!("Missing from the installation: {rel}. Please reinstall NoteTaker."))
    }
}

fn marker(app: &AppHandle) -> PathBuf {
    runtime_dir(app).join("runtime.json")
}

fn read_marker(app: &AppHandle) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(marker(app)).ok()?;
    serde_json::from_str(&text).ok()
}

/// Identifies the bundled AI service package, so a new build reinstalls it even at the same app version.
fn wheel_signature(app: &AppHandle) -> Option<String> {
    let dir = resource(app, "ai-service").ok()?;
    let wheel = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).find(|e| {
        e.path().extension().map_or(false, |x| x == "whl")
    })?;
    let size = wheel.metadata().ok()?.len();
    Some(format!("{}:{size}", wheel.file_name().to_string_lossy()))
}

fn no_window(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

// ----------------------------------------------------------------------------- GPU detection
/// (GPU name, CUDA version supported by the driver) from nvidia-smi, if an NVIDIA driver is installed.
fn detect_nvidia() -> (Option<String>, Option<String>) {
    let run = |args: &[&str]| -> Option<String> {
        let out = no_window(Command::new("nvidia-smi").args(args)).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).to_string())
    };
    let name = run(&["--query-gpu=name", "--format=csv,noheader"])
        .and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
        .filter(|s| !s.is_empty());
    let cuda = run(&[]).and_then(|s| {
        let i = s.find("CUDA Version:")?;
        let rest = s[i + "CUDA Version:".len()..].trim_start();
        Some(rest.split_whitespace().next()?.trim_end_matches('|').to_string())
    });
    (name, cuda)
}

fn cuda_ok(version: &Option<String>) -> bool {
    let Some(v) = version else { return false };
    let mut parts = v.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let major = parts.next().unwrap_or(0);
    let minor = parts.next().unwrap_or(0);
    (major, minor) >= MIN_CUDA
}

// ----------------------------------------------------------------------------- commands
#[tauri::command]
fn backend(state: tauri::State<Backend>) -> serde_json::Value {
    let running = state.dev || state.child.lock().unwrap().is_some();
    serde_json::json!({ "url": state.url, "token": state.token, "service": if running { "running" } else { "needs_runtime" } })
}

#[tauri::command]
fn runtime_status(app: AppHandle) -> RuntimeStatus {
    let (gpu, cuda_version) = detect_nvidia();
    let recommended = if cuda_ok(&cuda_version) { "cuda" } else { "cpu" };
    let m = read_marker(&app);
    let app_version = app.package_info().version.to_string();
    let installed_version = m.as_ref().and_then(|v| v["app_version"].as_str().map(String::from));
    let installed_wheel = m.as_ref().and_then(|v| v["wheel"].as_str().map(String::from));
    let changed = installed_version.as_deref().map_or(false, |v| v != app_version)
        || (m.is_some() && wheel_signature(&app).is_some() && installed_wheel != wheel_signature(&app));
    RuntimeStatus {
        ready: m.is_some() && venv_python(&app).exists(),
        needs_update: changed,
        variant: m.and_then(|v| v["variant"].as_str().map(String::from)),
        gpu,
        cuda_version,
        recommended_variant: recommended.into(),
        app_version,
    }
}

/// Runs one command, sending every output line to the setup screen. Returns an error with the last lines.
fn run_step(app: &AppHandle, cmd: &mut Command, step: usize, steps: usize, label: &str) -> Result<(), String> {
    let emit = |line: Option<String>| {
        let _ = app.emit("runtime-progress", Progress { step, steps, label: label.into(), line });
    };
    emit(None);
    let mut child = no_window(cmd.stdout(Stdio::piped()).stderr(Stdio::piped()))
        .spawn()
        .map_err(|e| format!("{label}: could not start ({e})"))?;
    let tail = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut readers = Vec::new();
    for pipe in [child.stdout.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
                 child.stderr.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>)].into_iter().flatten() {
        let app = app.clone();
        let tail = tail.clone();
        let label = label.to_string();
        readers.push(std::thread::spawn(move || {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                let line = line.trim().to_string();
                if line.is_empty() {
                    continue;
                }
                {
                    let mut t = tail.lock().unwrap();
                    t.push(line.clone());
                    if t.len() > 12 {
                        t.remove(0);
                    }
                }
                let _ = app.emit("runtime-progress", Progress { step, steps, label: label.clone(), line: Some(line) });
            }
        }));
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    for r in readers {
        let _ = r.join();
    }
    if status.success() {
        Ok(())
    } else {
        Err(format!("{label} failed:\n{}", tail.lock().unwrap().join("\n")))
    }
}

fn uv_command(app: &AppHandle, uv: &Path) -> Command {
    let rt = runtime_dir(app);
    let mut cmd = Command::new(uv);
    cmd.env("UV_PYTHON_INSTALL_DIR", rt.join("python"))
        .env("UV_CACHE_DIR", rt.join("cache"))
        .env("UV_NO_CONFIG", "1")
        .env("UV_LINK_MODE", "copy")
        .env("NO_COLOR", "1");
    cmd
}

fn install(app: &AppHandle, variant: &str) -> Result<(), String> {
    let uv = resource(app, if cfg!(windows) { "bin/uv.exe" } else { "bin/uv" })?;
    let svc = resource(app, "ai-service")?;
    let wheel = std::fs::read_dir(&svc)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().map_or(false, |x| x == "whl"))
        .ok_or("The AI service package is missing from the installation. Please reinstall NoteTaker.")?;
    // the build bundles an exact, tested lock; the .in file is the fallback for development builds
    let lock = svc.join("runtime").join(format!("requirements-{variant}.lock"));
    let reqs = if lock.exists() {
        lock
    } else {
        svc.join("runtime").join(if variant == "cuda" { "requirements-cuda.in" } else { "requirements.in" })
    };
    let backend = if variant == "cuda" { "cu126" } else { "cpu" };
    let rt = runtime_dir(app);
    std::fs::create_dir_all(&rt).map_err(|e| e.to_string())?;
    let venv = rt.join("venv");
    let py = venv_python(app);
    let steps = 5;

    run_step(app, uv_command(app, &uv).args(["python", "install", PYTHON_VERSION]), 1, steps, "Installing Python")?;
    run_step(app, uv_command(app, &uv).args(["venv", "--allow-existing", "--python", PYTHON_VERSION])
        .arg(&venv), 2, steps, "Preparing the AI environment")?;
    run_step(app, uv_command(app, &uv).args(["pip", "install", "--python"]).arg(&py)
        .args(["--torch-backend", backend, "-r"]).arg(&reqs), 3, steps,
        if variant == "cuda" { "Downloading the AI libraries for your NVIDIA card" } else { "Downloading the AI libraries" })?;
    run_step(app, uv_command(app, &uv).args(["pip", "install", "--python"]).arg(&py)
        .args(["--no-deps", "--reinstall"]).arg(&wheel), 4, steps, "Installing NoteTaker's AI service")?;
    run_step(app, Command::new(&py).args(["-c",
        "import notetaker_ai, faster_whisper, torch, pyannote.audio; print('AI engine OK, GPU available:', torch.cuda.is_available())"]),
        5, steps, "Checking the installation")?;

    let marker_json = serde_json::json!({
        "app_version": app.package_info().version.to_string(),
        "wheel": wheel_signature(app),
        "variant": variant,
        "python": PYTHON_VERSION,
    });
    std::fs::write(marker(app), marker_json.to_string()).map_err(|e| e.to_string())
}

fn start_service(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<Backend>();
    let mut guard = state.child.lock().unwrap();
    if guard.is_some() {
        return Ok(());
    }
    let py = venv_python(app);
    let child = no_window(Command::new(&py)
        .args(["-m", "notetaker_ai", "--port", &state.port.to_string()])
        .env("NOTETAKER_TOKEN", &state.token))
        .spawn()
        .map_err(|e| format!("Could not start the AI service ({e})"))?;
    *guard = Some(child);
    Ok(())
}

/// Installs (or updates) the AI engine, then starts the service. Progress arrives as "runtime-progress" events.
#[tauri::command]
async fn install_runtime(app: AppHandle, variant: Option<String>) -> Result<(), String> {
    let state = app.state::<Backend>();
    if state.installing.swap(true, Ordering::SeqCst) {
        return Err("The installation is already running.".into());
    }
    let app2 = app.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        let variant = variant.unwrap_or_else(|| {
            let (_, cuda) = detect_nvidia();
            if cuda_ok(&cuda) { "cuda".into() } else { "cpu".into() }
        });
        install(&app2, &variant).and_then(|_| start_service(&app2))
    })
    .await
    .map_err(|e| e.to_string())?;
    app.state::<Backend>().installing.store(false, Ordering::SeqCst);
    result
}

/// Installs Ollama with winget (built into Windows 10/11) and starts it. Output arrives as "runtime-progress".
#[tauri::command]
async fn install_ollama(app: AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut cmd = Command::new("winget");
        cmd.args(["install", "-e", "--id", "Ollama.Ollama", "--silent",
                  "--accept-package-agreements", "--accept-source-agreements"]);
        let res = run_step(&app, &mut cmd, 1, 1, "Installing Ollama");
        // winget exits with a non-zero code when it is already installed; starting it is what matters
        start_ollama_app();
        res.or_else(|e| if e.contains("already installed") || e.contains("No newer package") { Ok(()) } else { Err(e) })
    })
    .await
    .map_err(|e| e.to_string())?
}

fn start_ollama_app() {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let app_exe = Path::new(&local).join("Programs").join("Ollama").join("ollama app.exe");
        if app_exe.exists() && no_window(&mut Command::new(app_exe)).spawn().is_ok() {
            return;
        }
    }
    let _ = no_window(Command::new("ollama").arg("serve")).spawn();
}

#[tauri::command]
async fn start_ollama() -> Result<(), String> {
    start_ollama_app();
    Ok(())
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8765)
}

pub fn run() {
    // Development: set NOTETAKER_DEV_URL (and NOTETAKER_DEV_TOKEN) to use a Python service you started yourself.
    let dev_url = std::env::var("NOTETAKER_DEV_URL").ok();
    let token = match &dev_url {
        Some(_) => std::env::var("NOTETAKER_DEV_TOKEN").unwrap_or_default(),
        None => uuid::Uuid::new_v4().to_string(),
    };
    let port = free_port();
    let url = dev_url.clone().unwrap_or_else(|| format!("http://127.0.0.1:{port}"));
    let dev = dev_url.is_some();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(Backend { url, token, port, dev, child: Mutex::new(None), installing: AtomicBool::new(false) })
        .invoke_handler(tauri::generate_handler![backend, runtime_status, install_runtime, install_ollama, start_ollama])
        .setup(move |app| {
            if !dev {
                let handle = app.handle().clone();
                let status = runtime_status(handle.clone());
                // start right away when the AI engine is installed for this app version;
                // otherwise the setup screen installs or updates it first
                if status.ready && !status.needs_update {
                    if let Err(e) = start_service(&handle) {
                        eprintln!("{e}");
                    }
                }
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building NoteTaker");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            // A recording in progress is recovered from its crash-safe chunks on the next start.
            if let Some(mut child) = handle.state::<Backend>().child.lock().unwrap().take() {
                let _ = child.kill();
            }
        }
    });
}
