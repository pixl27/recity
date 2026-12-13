//! Saves of the old one-file-per-blob layout (vodka v0.7.0, triage R-2):
//! moved before a container's first write, removed file by file, set aside
//! when the container is deleted; and the copy of a kept blob, flushed.

use super::log_tests::scratch;
use super::*;

/// An old-layout container folder `name` under `root` holding `files`.
fn legacy(root: &Path, name: &str, files: &[(&str, &[u8])]) -> PathBuf {
    let old = root.join(file_name(name));
    std::fs::create_dir_all(&old).unwrap();
    for (file, data) in files {
        std::fs::write(old.join(file), data).unwrap();
    }
    old
}

/// The names in `dir`, sorted; none for a missing folder.
fn files(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    out.sort();
    out
}

/// Container `name`'s blobs as text; `None` for no container.
fn blobs_of(root: &Path, name: &str) -> Option<Vec<(String, String)>> {
    let c = Container { name: name.into(), dir: container_dir(root, name) };
    match read(&c, None) {
        Ok(blobs) => Some(blobs.into_iter().map(|(n, d)| (n, String::from_utf8(d).unwrap())).collect()),
        Err(hr) if hr == BLOB_NOT_FOUND => None,
        Err(hr) => panic!("read: {:#x}", hr as u32),
    }
}

fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

fn update(root: &Path, name: &str, changes: &[(&str, Option<&str>)]) -> HRESULT {
    Update {
        name: name.into(),
        dir: container_dir(root, name),
        display: None,
        changes: changes.iter().map(|(n, d)| (n.to_string(), d.map(|d| d.as_bytes().to_vec()))).collect(),
    }
    .submit()
}

/// The provider opens while another program holds blob `b` of an old
/// container, so the move is refused; the title then writes `c` to the
/// same container. That write fails and leaves the old folder whole:
/// before, it made a container of `c` alone, and the next open took it for
/// the moved one and removed the old folder, `a` and `b` with it. Once `b`
/// is free, the write moves the old container first and adds `c` to it.
#[cfg(windows)]
#[test]
fn an_old_save_whose_move_was_refused_is_moved_before_the_first_write_or_the_write_fails() {
    use std::os::windows::fs::OpenOptionsExt as _;
    let root = scratch("legacy-write");
    let old = legacy(&root, "slot", &[("a", b"first"), ("b", b"second"), (".display", b"Slot")]);
    let (opened, held_write, left, committed) = {
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(old.join("b"));
        let _held = held.unwrap();
        let opened = containers(&root);
        let hr = update(&root, "slot", &[("c", Some("third"))]);
        let committed = current_named(&container_dir(&root, "slot"), "slot").unwrap().is_some();
        (opened, hr, files(&old), committed)
    };
    let second = update(&root, "slot", &[("c", Some("third"))]);
    let blobs = blobs_of(&root, "slot");
    let display = current_named(&container_dir(&root, "slot"), "slot").unwrap().map(|v| v.display);
    let reopened = containers(&root);
    let old_left = old.exists();
    let _ = std::fs::remove_dir_all(&root);

    assert!(opened.is_empty(), "{opened:?}");
    assert_eq!(held_write, NO_ACCESS);
    assert_eq!(left, [".display", "a", "b"]);
    assert!(!committed);
    assert_eq!(second, S_OK);
    assert_eq!(blobs, Some(pairs(&[("a", "first"), ("b", "second"), ("c", "third")])));
    assert_eq!(display.as_deref(), Some("Slot"));
    assert_eq!(reopened.len(), 1, "{reopened:?}");
    assert!(!old_left);
}

/// What a write over a refused move left on disk before this fix: a
/// container that holds `a` as the old folder does, and `c`, beside the old
/// folder with `a` and `b`. The open removes only `a`, which the container
/// holds as it is; `b` stays (it was removed with the folder before).
#[test]
fn an_old_folder_beside_its_container_keeps_the_blobs_the_container_does_not_hold() {
    let root = scratch("legacy-shadow");
    let dir = container_dir(&root, "slot");
    commit(&dir, 1, "slot", "", &[("a", Source::Data(b"first")), ("c", Source::Data(b"third"))]).unwrap();
    let old = legacy(&root, "slot", &[("a", b"first"), ("b", b"second")]);
    let found = containers(&root);
    let left = files(&old);
    let blobs = blobs_of(&root, "slot");
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(found, [("slot".to_owned(), dir)]);
    assert_eq!(left, ["b"]);
    assert_eq!(blobs, Some(pairs(&[("a", "first"), ("c", "third")])));
}

/// Only the old container's own files leave its folder: its blobs (names
/// exactly as `file_name` writes them) and its display name. A file named
/// otherwise ("my notes", "readme.txt") and a subfolder stay, and so does
/// the folder. A folder of the provider whose name is not one `file_name`
/// writes ("My Backups") is no old container: it is neither moved nor
/// removed (before, both were taken for blobs and containers, and removed).
#[test]
fn only_the_old_containers_own_files_leave_its_folder() {
    let root = scratch("legacy-other");
    let old = legacy(
        &root,
        "slot",
        &[
            ("a", b"first"),
            ("b%2Ex", b"dotted name"),
            ("my notes", b"not a save"),
            ("readme.txt", b"nor this"),
            (".display", b"Slot"),
        ],
    );
    std::fs::create_dir(old.join("keep")).unwrap();
    std::fs::write(old.join("keep").join("x"), b"x").unwrap();
    let backups = root.join("My Backups");
    std::fs::create_dir(&backups).unwrap();
    std::fs::write(backups.join("a"), b"mine").unwrap();

    let found = containers(&root);
    let blobs = blobs_of(&root, "slot");
    let left = files(&old);
    let kept = files(&old.join("keep"));
    let backups_left = files(&backups);
    let _ = std::fs::remove_dir_all(&root);

    let names: Vec<&str> = found.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["slot"]);
    assert_eq!(blobs, Some(pairs(&[("a", "first"), ("b.x", "dotted name")])));
    assert_eq!(left, ["keep", "my notes", "readme.txt"]);
    assert_eq!(kept, ["x"]);
    assert_eq!(backups_left, ["a"]);
}

/// A folder with no blob beside another file (a leftover `save.bak`) is no
/// container and is left alone; one with nothing but its display name is
/// an empty container, moved as before.
#[test]
fn an_old_folder_with_no_blob_beside_other_files_is_no_container() {
    let root = scratch("legacy-empty");
    let leftover = legacy(&root, "gone", &[("save.bak", b"leftover")]);
    let empty = legacy(&root, "empty", &[(".display", b"Empty")]);
    let found = containers(&root);
    let leftover_files = files(&leftover);
    let empty_left = empty.exists();
    let display = current_named(&container_dir(&root, "empty"), "empty").unwrap().map(|v| v.display);
    let _ = std::fs::remove_dir_all(&root);
    let names: Vec<&str> = found.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["empty"]);
    assert_eq!(leftover_files, ["save.bak"]);
    assert!(!empty_left);
    assert_eq!(display.as_deref(), Some("Empty"));
}

/// A container's old folder is found by its exact name, never by one the
/// host matches without case: the first write of `Slot` does not take
/// `slot`'s old blobs for its own (the write's quota scan moves `slot`'s
/// folder, as every scan does, into container `slot`).
#[test]
fn a_write_moves_only_the_old_folder_of_its_exact_name() {
    let root = scratch("legacy-case");
    legacy(&root, "slot", &[("a", b"lower")]);
    let lower = legacy_dir(&root, "slot").unwrap();
    let upper = legacy_dir(&root, "Slot").unwrap();
    let hr = update(&root, "Slot", &[("b", Some("upper"))]);
    let blobs = blobs_of(&root, "Slot");
    let lower_blobs = blobs_of(&root, "slot");
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(lower, Some(root.join("slot")));
    assert_eq!(upper, None);
    assert_eq!(hr, S_OK);
    assert_eq!(blobs, Some(pairs(&[("b", "upper")])));
    assert_eq!(lower_blobs, Some(pairs(&[("a", "lower")])));
}

/// Deleting a container whose old folder was not moved (refused at the
/// open) sets that folder aside, whole, where no scan reads it: the
/// container does not come back at the next open. The same for a container
/// whose old folder kept a blob it does not hold.
#[cfg(windows)]
#[test]
fn deleting_a_container_sets_its_old_folder_aside() {
    use std::os::windows::fs::OpenOptionsExt as _;
    let root = scratch("legacy-delete");
    let old = legacy(&root, "slot", &[("a", b"first"), ("b", b"second")]);
    let opened = {
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(old.join("b"));
        let _held = held.unwrap();
        containers(&root)
    };
    let deleted = delete(&root, "slot");
    let reopened = containers(&root);
    let aside = container_dir(&root, "slot").with_extension("legacy");
    let aside_files = files(&aside);
    let old_left = old.exists();

    // The other case: a container beside an old folder that kept `b`.
    let dir = container_dir(&root, "other");
    commit(&dir, 1, "other", "", &[("c", Source::Data(b"third"))]).unwrap();
    let other_old = legacy(&root, "other", &[("b", b"second")]);
    let kept = files(&other_old);
    let other_deleted = delete(&root, "other");
    let other_reopened = containers(&root);
    let other_aside = files(&dir.with_extension("legacy"));
    let _ = std::fs::remove_dir_all(&root);

    assert!(opened.is_empty(), "{opened:?}");
    assert_eq!(deleted, S_OK);
    assert!(reopened.is_empty(), "{reopened:?}");
    assert!(!old_left);
    assert_eq!(aside_files, ["a", "b"]);
    assert_eq!(kept, ["b"]);
    assert_eq!(other_deleted, S_OK);
    assert!(other_reopened.is_empty(), "{other_reopened:?}");
    assert_eq!(other_aside, ["b"]);
}

/// The copy of a kept blob has its bytes, also from a read-only file: the
/// copy is made through a handle that can write, so it can be flushed (a
/// copy that kept the source's attributes could not be opened to flush).
#[test]
fn a_copied_blob_has_its_bytes_and_is_flushed_through_a_handle_that_writes() {
    let root = scratch("copy");
    let from = root.join("from");
    let data: Vec<u8> = (0..70_000_u32).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(&from, &data).unwrap();
    let mut readonly = std::fs::metadata(&from).unwrap().permissions();
    readonly.set_readonly(true);
    std::fs::set_permissions(&from, readonly.clone()).unwrap();
    let copied = copy_flushed(&from, &root.join("to"));
    let bytes = std::fs::read(root.join("to"));
    readonly.set_readonly(false);
    let _ = std::fs::set_permissions(&from, readonly);
    let _ = std::fs::remove_dir_all(&root);
    copied.unwrap();
    assert_eq!(bytes.unwrap(), data);
}
