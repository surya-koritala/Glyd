// (the candidate verifier, which checks the archive build-candidate.sh makes, is `cargo xtask starlings-candidate`; its self-test is xtask's tests)
#[cfg(unix)]
#[test]
fn candidate_archive_fixture_preserves_hashes_and_refuses_unsafe_outputs() {
    let scripts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
    let result = std::process::Command::new("bash")
        .arg(scripts.join("build-candidate.sh"))
        .arg("--self-test")
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    assert!(
        String::from_utf8(result.stdout)
            .unwrap()
            .ends_with("candidate archive checks passed\n")
    );
}

/// The beta installer (scripts/install.sh) and its packaging (scripts/package-beta.sh) exercised with synthetic files, never a model or a GPU.
#[cfg(unix)]
mod beta {
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn write(path: &Path, text: &str) {
        std::fs::write(path, text).unwrap();
    }

    fn executable(path: &Path, text: &str) {
        write(path, text);
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// The SHA-256 of a file, as the installer's own tools compute it.
    fn sha256(path: &Path) -> String {
        let tool = if Command::new("sha256sum").arg("--version").output().is_ok() {
            vec!["sha256sum"]
        } else {
            vec!["shasum", "-a", "256"]
        };
        let out = Command::new(tool[0])
            .args(&tool[1..])
            .arg(path)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .to_string()
    }

    struct Setup {
        root: PathBuf,
        bundle: PathBuf,
        mock: PathBuf,
        lib: PathBuf,
        bin: PathBuf,
        path: String,
    }

    impl Setup {
        fn binary(&self, version: &str) {
            executable(
                &self.bundle.join("starlings"),
                &format!("#!/bin/sh\nprintf 'starlings {version}\\n'\n"),
            );
        }

        fn sums(&self) {
            let names = [
                "starlings",
                "glyd-engine",
                "LICENSE-glyd-engine",
                "install.sh",
            ];
            let text: String = names
                .iter()
                .map(|n| format!("{}  {n}\n", sha256(&self.bundle.join(n))))
                .collect();
            write(&self.bundle.join("SHA256SUMS"), &text);
        }

        /// install.sh with these arguments (the bundle's, or `script`), its exit as asked, within ten seconds.
        fn install(&self, args: &[&str], script: Option<&Path>, success: bool, lib: Option<&Path>) {
            let script = script.map_or(self.bundle.join("install.sh"), Path::to_path_buf);
            let mut child = Command::new("bash")
                .arg(&script)
                .args(args)
                .env("STARLINGS_LIB", lib.unwrap_or(&self.lib))
                .env("STARLINGS_BIN", &self.bin)
                .env("PATH", &self.path)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            let t = std::time::Instant::now();
            let status = loop {
                if let Some(s) = child.try_wait().unwrap() {
                    break s;
                }
                assert!(
                    t.elapsed() < std::time::Duration::from_secs(10),
                    "install.sh {args:?} did not end in 10 s"
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            };
            let out = child.wait_with_output().unwrap();
            assert_eq!(status.success(), success, "install.sh {args:?}: {out:?}");
        }
    }

    #[test]
    fn beta_installation_preserves_notices_and_rolls_back_failed_upgrades() {
        let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
        // (private whatever the umask, as the state directory's checks want its parents)
        let tmp = tempfile::Builder::new()
            .prefix("starlings-installer-")
            .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .tempdir()
            .unwrap();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let (bundle, mock) = (root.join("bundle"), root.join("mock"));
        std::fs::create_dir(&bundle).unwrap();
        std::fs::create_dir(&mock).unwrap();
        std::fs::copy(scripts.join("install.sh"), bundle.join("install.sh")).unwrap();
        write(
            &bundle.join("glyd-engine"),
            "synthetic engine; never executed\n",
        );
        write(&bundle.join("LICENSE-glyd-engine"), "synthetic notice\n");
        executable(&mock.join("nvidia-smi"), "#!/bin/sh\nexit 99\n");
        let (lib, bin) = (root.join("prefix/lib"), root.join("prefix/bin"));
        let state = root.join("prefix/state/keep");
        std::fs::create_dir_all(state.parent().unwrap()).unwrap();
        write(&state, "retained");
        let path = format!(
            "{}:{}",
            mock.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let s = Setup {
            root: root.clone(),
            bundle: bundle.clone(),
            mock: mock.clone(),
            lib: lib.clone(),
            bin: bin.clone(),
            path,
        };
        let failing_ln = || executable(&s.mock.join("ln"), "#!/bin/sh\nexit 1\n");
        let read = |p: &Path| std::fs::read(p).unwrap();

        s.binary("0.1.0");
        s.sums();
        failing_ln();
        s.install(&[], None, false, None);
        assert!(!lib.exists());
        std::fs::remove_file(mock.join("ln")).unwrap();
        std::fs::create_dir_all(&bin).unwrap();
        symlink(s.root.join("missing-foreign-target"), bin.join("starlings")).unwrap();
        s.install(&[], None, false, None);
        assert_eq!(
            std::fs::read_link(bin.join("starlings")).unwrap(),
            root.join("missing-foreign-target")
        );
        std::fs::remove_file(bin.join("starlings")).unwrap();
        s.install(&[], None, true, None);
        assert_eq!(
            read(&lib.join("LICENSE-glyd-engine")),
            b"synthetic notice\n"
        );
        assert!(lib.join("install.sh").is_file() && lib.join("SHA256SUMS").is_file());
        assert_eq!(
            std::fs::canonicalize(bin.join("starlings")).unwrap(),
            lib.join("starlings")
        );
        // (an engine's bundle without the credits of others' work installs; the next one has them)
        assert!(!lib.join("NOTICE-glyd-engine").exists());
        write(&bundle.join("NOTICE-glyd-engine"), "synthetic credits\n");
        s.binary("0.2.0");
        s.sums();
        s.install(&[], None, true, None);
        assert_eq!(
            read(&lib.join("NOTICE-glyd-engine")),
            b"synthetic credits\n"
        );
        let previous = read(&lib.join("starlings"));
        assert!(String::from_utf8_lossy(&previous).contains("0.2.0"));
        write(&bundle.join("starlings"), "tampered");
        s.install(&[], None, false, None);
        assert_eq!(read(&lib.join("starlings")), previous);
        write(&bundle.join("starlings"), "#!/bin/sh\nexit 1\n");
        s.sums();
        s.install(&[], None, false, None);
        assert_eq!(read(&lib.join("starlings")), previous);

        // Failure after activation also restores the old installation.
        s.binary("0.3.0");
        s.sums();
        failing_ln();
        s.install(&[], None, false, None);
        assert_eq!(read(&lib.join("starlings")), previous);
        std::fs::remove_file(mock.join("ln")).unwrap();
        let staged = std::fs::read_dir(lib.parent().unwrap())
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with("lib.new.")
            })
            .count();
        assert_eq!(staged, 0);

        let foreign = root.join("foreign");
        std::fs::create_dir(&foreign).unwrap();
        write(&foreign.join("keep"), "untouched");
        s.install(&[], None, false, Some(&foreign));
        assert_eq!(read(&foreign.join("keep")), b"untouched");
        s.install(&["--unknown"], None, false, None);
        s.install(&["--uninstall"], Some(&lib.join("install.sh")), true, None);
        assert!(
            !lib.exists()
                && !std::fs::symlink_metadata(bin.join("starlings"))
                    .is_ok_and(|m| m.file_type().is_symlink())
        );
        assert_eq!(read(&state), b"retained");

        // Packaging uses GNU tar and targets Linux; other Unix systems check installation.
        if cfg!(target_os = "linux") {
            let engine = root.join("engine");
            std::fs::create_dir(&engine).unwrap();
            // as an unpacked engine bundle of release-gpu.yml: glyd, glyd-engine a link to it, LICENSE, NOTICE; no GPU library
            std::fs::copy(bundle.join("glyd-engine"), engine.join("glyd")).unwrap();
            symlink("glyd", engine.join("glyd-engine")).unwrap();
            std::fs::copy(bundle.join("LICENSE-glyd-engine"), engine.join("LICENSE")).unwrap();
            std::fs::copy(bundle.join("NOTICE-glyd-engine"), engine.join("NOTICE")).unwrap();
            let output = root.join("output");
            let result = Command::new("bash")
                .arg(scripts.join("package-beta.sh"))
                .arg(bundle.join("starlings"))
                .arg(&engine)
                .arg(&output)
                .output()
                .unwrap();
            assert!(result.status.success(), "{result:?}");
            let archive = std::fs::read_dir(&output)
                .unwrap()
                .map(|e| e.unwrap().path())
                .find(|p| p.to_string_lossy().ends_with(".tar.gz"))
                .unwrap();
            let checksum =
                std::fs::read_to_string(format!("{}.sha256", archive.display())).unwrap();
            assert_eq!(
                sha256(&archive),
                checksum.split_whitespace().next().unwrap()
            );
            // (each member's type and name, as GNU tar lists them)
            let listed = Command::new("tar")
                .arg("-tvzf")
                .arg(&archive)
                .output()
                .unwrap();
            assert!(listed.status.success(), "{listed:?}");
            let listed = String::from_utf8(listed.stdout).unwrap();
            let members: Vec<(char, &str)> = listed
                .lines()
                .map(|l| {
                    let path = l.split_whitespace().nth(5).unwrap();
                    (l.chars().next().unwrap(), path)
                })
                .collect();
            let names: std::collections::BTreeSet<&str> = members
                .iter()
                .map(|(_, p)| p.trim_end_matches('/').rsplit('/').next().unwrap())
                .collect();
            for n in [
                "starlings",
                "glyd-engine",
                "LICENSE-glyd-engine",
                "NOTICE-glyd-engine",
                "SHA256SUMS",
                "install.sh",
            ] {
                assert!(names.contains(n), "{n} is not in the package: {listed}");
            }
            assert!(
                !members.iter().any(|(_, p)| p.contains("libglyd_gpu")),
                "{listed}"
            );
            assert!(
                members
                    .iter()
                    .filter(|(_, p)| p.ends_with("/glyd-engine"))
                    .all(|(t, _)| *t == '-'),
                "{listed}"
            );
        }
    }
}
