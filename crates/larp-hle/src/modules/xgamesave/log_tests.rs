//! The one log line a submitted update gives (`log_update`).

use std::sync::{Arc, Mutex};

use tracing::field::{Field, Visit};
use tracing::{Event, Metadata, Subscriber, span};

use super::*;

/// Every event's fields, as text.
#[derive(Default)]
pub(super) struct Capture(Mutex<Vec<Vec<(String, String)>>>);

struct Fields(Vec<(String, String)>);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.push((field.name().to_owned(), format!("{value:?}")));
    }
}

impl Subscriber for Capture {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }
    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields(Vec::new());
        event.record(&mut fields);
        self.0.lock().unwrap().push(fields.0);
    }
    fn enter(&self, _: &span::Id) {}
    fn exit(&self, _: &span::Id) {}
}

impl Capture {
    /// The events whose message is `message`.
    pub(super) fn lines(&self, message: &str) -> Vec<Vec<(String, String)>> {
        let events = self.0.lock().unwrap();
        let is = |e: &&Vec<(String, String)>| e.iter().any(|(k, v)| k == "message" && v == message);
        events.iter().filter(is).cloned().collect()
    }
}

pub(super) fn field<'a>(line: &'a [(String, String)], name: &str) -> &'a str {
    line.iter().find(|(k, _)| k == name).map_or("", |(_, v)| v.as_str())
}

pub(super) fn scratch(name: &str) -> PathBuf {
    let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-save-{name}-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub(super) fn block() -> AsyncBlock {
    AsyncBlock {
        queue: std::ptr::null(),
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    }
}

/// An update written on the calling thread gives one line: who submitted
/// it, the times, how many blobs and bytes it writes (each blob's last
/// write: `b` is written, then deleted), its result, and neither the
/// container's name, nor its display name, nor any part of its folder.
#[test]
fn an_update_logs_one_line_without_its_name_or_folder() {
    let root = scratch("log");
    let name = "SecretSlot";
    let changes: Vec<(String, Option<Vec<u8>>)> = vec![
        ("a".into(), Some(b"12345".to_vec())),
        ("b".into(), Some(b"xy".to_vec())),
        ("b".into(), None),
        ("c".into(), Some(b"abc".to_vec())),
    ];
    let update = Update {
        name: name.into(),
        dir: container_dir(&root, name),
        display: Some("Shown Name".into()),
        changes,
    };
    let capture = Arc::new(Capture::default());
    let mut block = block();
    // Written on this thread (`LARP_SAVE_WORKER=0`), whose events the
    // capture sees; the writer logs the same line through `log_update`.
    let hr = tracing::subscriber::with_default(capture.clone(), || {
        submit(Arc::new(update), &mut block, std::time::Instant::now(), false, &WRITES)
    });
    let status = xasync::XAsyncGetStatus(&mut block, false);
    let c = Container { name: name.into(), dir: container_dir(&root, name) };
    let blobs = read(&c, None);
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!((hr, status), (S_OK, S_OK));
    let names: Vec<String> = blobs.unwrap().into_iter().map(|(n, _)| n).collect();
    assert_eq!(names, ["a", "c"]);

    let lines = capture.lines("game save: update");
    assert_eq!(lines.len(), 1, "{lines:?}");
    let line = &lines[0];
    assert_eq!(field(line, "worker"), "false");
    assert_eq!(field(line, "blobs"), "2");
    assert_eq!(field(line, "bytes"), "8");
    assert_eq!(field(line, "hr"), "0x00000000");
    for key in ["thread", "caller_ms", "wait_ms", "disk_ms"] {
        assert!(!field(line, key).is_empty(), "{key} missing: {line:?}");
    }
    let folder = container_dir(&root, name);
    let private = [
        name.to_owned(),
        "Shown Name".to_owned(),
        root.to_string_lossy().into_owned(),
        folder.file_name().unwrap().to_string_lossy().into_owned(),
        std::env::temp_dir().to_string_lossy().trim_end_matches(['\\', '/']).to_owned(),
    ];
    for (key, value) in line {
        for p in &private {
            assert!(!value.contains(p.as_str()), "{key} = {value} holds {p}");
        }
    }
}
