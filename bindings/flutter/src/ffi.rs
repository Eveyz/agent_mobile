//! Stable C ABI used by Dart FFI. Every operation accepts/returns UTF-8 JSON;
//! callers release returned strings with `agent_flutter_string_free`.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use agent_protocol::ModelSettings;
use agent_provider_openai::{ApiMode, OpenAIClient, OpenAIClientConfig, OpenAITransport};
use agent_runtime::{AgentRuntime, RuntimeConfig};
use serde::Deserialize;
use serde_json::json;

use crate::{BindingError, FlutterBinding};

static ASYNC_RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
static BINDINGS: OnceLock<Mutex<HashMap<u64, Arc<FlutterBinding>>>> = OnceLock::new();
static NEXT_BINDING: AtomicU64 = AtomicU64::new(1);

#[derive(Deserialize)]
struct InitializeRequest {
    base_url: String,
    api_key: String,
    model: ModelSettings,
    #[serde(default)]
    api_mode: Option<ApiMode>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default = "default_timeout")]
    request_timeout_secs: u64,
}

fn default_timeout() -> u64 {
    60
}

fn async_runtime() -> &'static tokio::runtime::Runtime {
    ASYNC_RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to initialize Flutter async runtime")
    })
}

fn bindings() -> &'static Mutex<HashMap<u64, Arc<FlutterBinding>>> {
    BINDINGS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Create an OpenAI-compatible binding from BYOK JSON and return a JSON result.
///
/// # Safety
/// `config_json` must be a valid, NUL-terminated UTF-8 string for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_initialize(config_json: *const c_char) -> *mut c_char {
    ffi_result(|| -> Result<serde_json::Value, String> {
        let config: InitializeRequest = serde_json::from_str(unsafe { read_string(config_json) }?)
            .map_err(|error| error.to_string())?;
        let api_mode = config
            .api_mode
            .unwrap_or_else(|| ApiMode::infer(&config.base_url, &config.model.model_id));
        let client = OpenAIClient::new(OpenAIClientConfig {
            base_url: config.base_url,
            api_key: config.api_key,
            model_id: config.model.model_id.clone(),
            temperature: config.temperature,
            max_tokens: config.model.max_output_tokens,
            request_timeout_secs: config.request_timeout_secs,
            reasoning_effort: None,
            thinking_enabled: false,
            supports_images: false,
            api_mode,
        });
        let runtime = AgentRuntime::builder()
            .model(OpenAITransport::new(client))
            .config(RuntimeConfig::new(config.model))
            .build()
            .map_err(|error| error.to_string())?;
        let handle = NEXT_BINDING.fetch_add(1, Ordering::Relaxed);
        bindings()
            .lock()
            .map_err(|_| "binding registry poisoned".to_string())?
            .insert(handle, Arc::new(FlutterBinding::initialize(runtime)));
        Ok(json!({ "handle": handle }))
    })
}

/// # Safety
/// `request_json` must be a valid, NUL-terminated UTF-8 string for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_start(
    binding: u64,
    request_json: *const c_char,
) -> *mut c_char {
    ffi_async(binding, |binding| {
        let request = unsafe { read_string(request_json) }?.to_owned();
        Ok(async move {
            binding
                .start(request)
                .await
                .map(|run_id| json!({ "run_id": run_id }))
        })
    })
}

/// # Safety
/// All pointer arguments must be valid, NUL-terminated UTF-8 strings for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_resume(
    binding: u64,
    snapshot_json: *const c_char,
    input_json: *const c_char,
    metadata_json: *const c_char,
) -> *mut c_char {
    ffi_async(binding, |binding| {
        let snapshot = unsafe { read_string(snapshot_json) }?.to_owned();
        let input = unsafe { read_string(input_json) }?.to_owned();
        let metadata = unsafe { read_string(metadata_json) }?.to_owned();
        Ok(async move {
            binding
                .resume(snapshot, input, metadata)
                .await
                .map(|run_id| json!({ "run_id": run_id }))
        })
    })
}

/// # Safety
/// All pointer arguments must be valid, NUL-terminated UTF-8 strings for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_command(
    binding: u64,
    run_id: *const c_char,
    command_json: *const c_char,
) -> *mut c_char {
    ffi_async(binding, |binding| {
        let run_id = unsafe { read_string(run_id) }?.to_owned();
        let command = unsafe { read_string(command_json) }?.to_owned();
        Ok(async move { binding.command(run_id, command).await.map(|()| json!({})) })
    })
}

/// # Safety
/// `run_id` must be a valid, NUL-terminated UTF-8 string for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_next_event(
    binding: u64,
    run_id: *const c_char,
) -> *mut c_char {
    ffi_async(binding, |binding| {
        let run_id = unsafe { read_string(run_id) }?.to_owned();
        Ok(async move {
            let event = binding.next_event(run_id).await?;
            serde_json::from_str(&event).map_err(BindingError::from)
        })
    })
}

/// # Safety
/// `run_id` must be a valid, NUL-terminated UTF-8 string for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_snapshot(
    binding: u64,
    run_id: *const c_char,
) -> *mut c_char {
    ffi_async(binding, |binding| {
        let run_id = unsafe { read_string(run_id) }?.to_owned();
        Ok(async move {
            let snapshot = binding.snapshot(run_id).await?;
            serde_json::from_str(&snapshot).map_err(BindingError::from)
        })
    })
}

/// # Safety
/// `run_id` must be a valid, NUL-terminated UTF-8 string for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_close_run(
    binding: u64,
    run_id: *const c_char,
) -> *mut c_char {
    ffi_async(binding, |binding| {
        let run_id = unsafe { read_string(run_id) }?.to_owned();
        Ok(async move { binding.close_run(run_id).await.map(|()| json!({})) })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn agent_flutter_shutdown(binding: u64) -> *mut c_char {
    ffi_result(|| -> Result<serde_json::Value, String> {
        let binding = bindings()
            .lock()
            .map_err(|_| "binding registry poisoned".to_string())?
            .remove(&binding)
            .ok_or_else(|| "binding not found".to_string())?;
        async_runtime().block_on(binding.shutdown());
        Ok(json!({}))
    })
}

/// # Safety
/// `value` must be null or a pointer returned by this library that has not
/// already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn agent_flutter_string_free(value: *mut c_char) {
    if !value.is_null() {
        drop(unsafe { CString::from_raw(value) });
    }
}

fn ffi_async<F, Fut>(binding_id: u64, operation: F) -> *mut c_char
where
    F: FnOnce(Arc<FlutterBinding>) -> Result<Fut, BindingError>,
    Fut: Future<Output = Result<serde_json::Value, BindingError>>,
{
    let result = (|| {
        let binding = bindings()
            .lock()
            .map_err(|_| BindingError {
                code: "binding_registry".into(),
                message: "binding registry poisoned".into(),
            })?
            .get(&binding_id)
            .cloned()
            .ok_or_else(|| BindingError {
                code: "binding_not_found".into(),
                message: "binding not found".into(),
            })?;
        let future = operation(binding)?;
        async_runtime().block_on(future)
    })();
    let value = match result {
        Ok(value) => json!({ "ok": true, "value": value }),
        Err(error) => json!({ "ok": false, "error": error }),
    };
    CString::new(value.to_string())
        .expect("JSON cannot contain interior NUL")
        .into_raw()
}

fn ffi_result<F, E>(operation: F) -> *mut c_char
where
    F: FnOnce() -> Result<serde_json::Value, E>,
    E: std::fmt::Display,
{
    let value = match operation() {
        Ok(value) => json!({ "ok": true, "value": value }),
        Err(error) => json!({ "ok": false, "error": error.to_string() }),
    };
    CString::new(value.to_string())
        .expect("JSON cannot contain interior NUL")
        .into_raw()
}

unsafe fn read_string<'a>(value: *const c_char) -> Result<&'a str, String> {
    if value.is_null() {
        return Err("null C string".into());
    }
    unsafe { CStr::from_ptr(value) }
        .to_str()
        .map_err(|error| error.to_string())
}
