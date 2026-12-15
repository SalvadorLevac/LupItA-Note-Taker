use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;

use tauri::{Manager, RunEvent};

/// Where the UI finds the local Python AI service, and the per-launch secret it must send.
struct Backend {
    url: String,
    token: String,
    child: Mutex<Option<Child>>,
}

#[tauri::command]
fn backend(state: tauri::State<Backend>) -> serde_json::Value {
    serde_json::json!({ "url": state.url, "token": state.token })
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8765)
}

/// The PyInstaller build of services/ai is bundled as a folder of resources ("ai-service/").
fn service_exe(app: &tauri::App) -> Option<PathBuf> {
    let name = if cfg!(windows) { "notetaker-ai.exe" } else { "notetaker-ai" };
    let dir = app.path().resource_dir().ok()?.join("ai-service");
    let exe = dir.join(name);
    exe.exists().then_some(exe)
}

fn spawn_service(exe: &PathBuf, port: u16, token: &str) -> std::io::Result<Child> {
    let mut cmd = Command::new(exe);
    cmd.args(["--port", &port.to_string()]).env("NOTETAKER_TOKEN", token);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.spawn()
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
    let service_token = token.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(Backend { url, token, child: Mutex::new(None) })
        .invoke_handler(tauri::generate_handler![backend])
        .setup(move |app| {
            if dev_url.is_none() {
                let exe = service_exe(app).ok_or("AI service not found in the app resources (ai-service folder)")?;
                let child = spawn_service(&exe, port, &service_token)?;
                *app.state::<Backend>().child.lock().unwrap() = Some(child);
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
