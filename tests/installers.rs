//! The installers' scripts, read as text.
//!
//! `scripts/install.ps1 -Uninstall` was written without a PowerShell to run it on, so this file does what a reading can: it takes the script apart as text and holds
//! to what the uninstall may touch. It proves nothing about how PowerShell runs the script: the first run on Windows is still to come.

use std::path::Path;

fn script(name: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The text of `function NAME { ... }`: from its line to the closing brace at the start of a line.
fn function_body(text: &str, name: &str) -> String {
    let start = text.find(&format!("function {name} {{")).unwrap_or_else(|| panic!("no function {name}"));
    let rest = &text[start..];
    let end = rest.find("\n}\n").unwrap_or_else(|| panic!("function {name} does not end with a brace at the start of a line"));
    rest[..end + 2].to_string()
}

/// The single-quoted words of one line.
fn quoted(line: &str) -> Vec<String> {
    line.split('\'').skip(1).step_by(2).map(str::to_string).collect()
}

/// The braces of PowerShell text that are code: the ones in strings and comments are not. (PowerShell's strings: `'...'` with `''` for a quote, `"..."` with a
/// backtick to escape; a `#` outside a string begins a comment.) Err: where they do not pair.
fn braces_pair(text: &str) -> Result<(), String> {
    let (mut depth, mut line) = (0i32, 1);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\n' => line += 1,
            '#' => {
                for d in chars.by_ref() {
                    if d == '\n' {
                        line += 1;
                        break;
                    }
                }
            }
            '\'' => {
                while let Some(d) = chars.next() {
                    match d {
                        '\n' => line += 1,
                        '\'' if chars.peek() == Some(&'\'') => {
                            chars.next();
                        }
                        '\'' => break,
                        _ => {}
                    }
                }
            }
            '"' => {
                while let Some(d) = chars.next() {
                    match d {
                        '\n' => line += 1,
                        '`' => {
                            chars.next();
                        }
                        '"' => break,
                        _ => {}
                    }
                }
            }
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!("a closing brace with none open, at line {line}"));
                }
            }
            _ => {}
        }
    }
    if depth == 0 {
        Ok(())
    } else {
        Err(format!("{depth} brace(s) left open at the end"))
    }
}

/// The endings under which one of the installer's files may lie beside itself in the install folder, and who puts it there.
const BESIDE_ITSELF: [(&str, &str); 3] = [
    (".old", "the program that runs, moved aside by install.ps1 and by glyd update"),
    (".new", "the next one, copied beside it first by install.ps1 and by glyd update"),
    (".writing", "the next one while glyd update still writes it"),
];

/// The endings with which the uninstall removes each file `$f` of the installer's: "" for its own name. They are read from its one `foreach ($p in ...) {` with lines of its own
/// (one that is a line by itself may say something of `$p`, and removes nothing). Err: a name there that is not made of the install folder and `$f`, or an ending that nothing of
/// Glyd's writes.
fn endings_removed(body: &str) -> Result<Vec<String>, String> {
    let (says, lines): (Vec<&str>, Vec<&str>) = body.lines().filter(|l| l.contains("foreach ($p in")).partition(|l| l.trim_end().ends_with('}'));
    if let Some(l) = says.iter().find(|l| l.contains("Remove-")) {
        return Err(format!("a removal in a loop of one line: {l}"));
    }
    let [line] = lines[..] else { return Err(format!("{} lists of names to remove: {lines:?}", lines.len())) };
    let list = line.trim().strip_prefix("foreach ($p in ").and_then(|l| l.strip_suffix(") {")).ok_or_else(|| format!("not a list of names: {line}"))?;
    let mut all = Vec::new();
    for name in list.split(", ") {
        let of_f = name.strip_prefix("(Join-Path $Home_ ").and_then(|n| n.strip_suffix(')'));
        let ending = match of_f {
            Some("$f") => "",
            Some(n) => n.strip_prefix("\"$f").and_then(|n| n.strip_suffix('"')).filter(|e| BESIDE_ITSELF.iter().any(|(is, _)| is == e)).unwrap_or("?"),
            None => "?",
        };
        if ending == "?" {
            return Err(format!("{name} is not one of the installer's files in its folder, nor what Glyd puts beside one: {line}"));
        }
        all.push(ending.to_string());
    }
    Ok(all)
}

/// What `install.ps1 -Uninstall` may remove: the files the installer itself writes in its folder, the folder's entry on the PATH and the folder when it is empty;
/// never a model, the cache or the config file, and nothing by wildcard or recursively. Read as text (this was not run: there is no PowerShell here).
#[test]
fn install_ps1_uninstall_takes_out_what_the_installer_put_in_and_never_the_models_the_cache_or_the_config() {
    let ps1 = script("install.ps1");
    let body = function_body(&ps1, "Uninstall-Glyd");
    let install = &ps1[ps1.find(&body).unwrap() + body.len()..];

    // the option is the first statement of the script (PowerShell takes `param` nowhere else), and the function is what it and the variable call
    let first = ps1.lines().find(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#')).unwrap();
    assert_eq!(first, "param([switch]$Uninstall)");
    assert!(install.contains("if ($Uninstall -or $env:GLYD_UNINSTALL -eq '1') { Uninstall-Glyd }"), "the option and the variable run the function");
    braces_pair(&ps1).expect("the script's braces pair");
    braces_pair(&body).expect("the function's braces pair");

    // the background service is taken out before any file, and only where it is this folder's program that the logon starts (run on Windows Server 2022 with the
    // service as the scheduled task and as the Run key's value: benchmarks/gates/windows-2026-12-23)
    let service = body.find("& $exe service uninstall").expect("the uninstall takes the service out");
    assert!(service < body.find("Remove-Item").unwrap(), "the service goes before its program");
    assert!(
        body.contains("$exe = Join-Path $Home_ 'glyd.exe'") && body.contains("StartsWith($exe, [StringComparison]::OrdinalIgnoreCase)"),
        "this folder's alone"
    );
    assert!(body[service..].contains("Get-Process glyd") && body[service..].contains("$_.Path -eq $exe"), "its program is waited for, by its path");

    // the files it removes are the ones the installer writes in the install folder, no more and no fewer
    let ours_line = body.lines().find(|l| l.trim_start().starts_with("$ours =")).expect("a list of the installer's files");
    let mut ours = quoted(ours_line);
    let mut written: Vec<String> = install
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .flat_map(quoted)
        .filter(|w| w.ends_with(".exe") || w.ends_with(".dll") || w == "LICENSE-engine" || w == "NOTICE-engine")
        .collect();
    ours.sort();
    written.sort();
    written.dedup();
    assert_eq!(ours, written, "the uninstall's list is what the install writes");
    assert!(ours.iter().all(|f| !f.contains(['*', '?', '\\', '/'])), "a name, not a pattern or a path: {ours:?}");

    // every removal is of one name in the install folder (`$p` is made from it alone) or of the folder itself, once it is empty, or of one of glyd update's two
    // folders beside it (`$d`); none is by pattern, and only glyd update's folders are removed by tree
    let removals: Vec<&str> = body.lines().filter(|l| l.contains("Remove-Item")).collect();
    assert!(!removals.is_empty());
    for l in &removals {
        assert!(l.contains("-LiteralPath $p") || l.contains("-LiteralPath $Home_") || l.contains("-LiteralPath $d"), "a removal of something else: {l}");
        assert!(!l.contains('*') && !l.contains("-Path "), "a pattern removal: {l}");
        assert!(!l.contains("-Recurse") || l.contains("-LiteralPath $d"), "a recursive removal of something not glyd update's: {l}");
    }
    assert!(body.matches("-Recurse").count() == 1 && !body.contains("-Include") && !body.contains("-Exclude"), "one removal by tree, none by pattern");
    // (glyd update's folders: NAME.previous and .NAME.update beside the install folder, each taken out only where it holds the file glyd update puts there:
    // src/bin/glyd/update.rs, previous_of with glyd.exe, staging_of with its lock)
    let updates = body.lines().find(|l| l.trim_start().starts_with("$updates =")).expect("glyd update's folders");
    assert_eq!(
        updates.trim(),
        "$updates = @{ (Join-Path $beside \"$leaf.previous\") = 'glyd.exe'; (Join-Path $beside \".$leaf.update\") = 'lock' }",
        "{updates}"
    );
    assert!(body.contains("$leaf = Split-Path -Leaf $Home_.TrimEnd('\\')") && body.contains("$beside = Split-Path -Parent $Home_.TrimEnd('\\')"));
    assert!(body.contains("if (-not (Test-Path -LiteralPath (Join-Path $d $updates[$d]))) { continue }"), "each only where its file is");
    let update_rs = include_str!("../src/bin/glyd/update.rs");
    assert!(update_rs.contains("format!(\"{}.previous\", base_of(dir))") && update_rs.contains("format!(\".{}.update\", base_of(dir))"), "update.rs's names");
    assert!(update_rs.contains("w.join(\"lock\")") && update_rs.contains("[\"glyd.exe\", \"glyd-engine.exe\", \"LICENSE-engine\""), "update.rs's files");
    for other in ["Remove-ItemProperty", "rmdir", "[IO.", "[System.IO", "Clear-Content", "Set-Content", "Out-File", "Move-Item", "Rename-Item"] {
        assert!(!body.contains(other), "{other} in the uninstall");
    }
    // (each of those names is one of the installer's files in its folder, as it is or with an ending that Glyd itself gives it there, and none of these is left behind)
    let mut endings = endings_removed(&body).unwrap();
    endings.sort();
    assert_eq!(endings, ["", ".new", ".old", ".writing"], "{BESIDE_ITSELF:?}");
    // (and who gives them does: the install part of this script, and glyd update, which gives no other)
    let update = include_str!("../src/bin/glyd/update.rs");
    assert!(update.contains("let beside = |n: &str, what: &str| dir.join(format!(\"{n}.{what}\"));"), "how glyd update names a file beside another");
    let mut by_update: Vec<String> = update.split("beside(n, \"").skip(1).map(|r| format!(".{}", r.split('"').next().unwrap())).collect();
    by_update.sort();
    by_update.dedup();
    assert_eq!(by_update, endings[1..], "what glyd update puts beside a file");
    for (ending, who) in BESIDE_ITSELF.iter().filter(|(_, who)| who.contains("install.ps1")) {
        let puts = |l: &str| l.contains(&format!("\"$f{ending}\"")) || l.contains(&format!("\"$dest{ending}\""));
        assert!(install.lines().any(|l| puts(l) && (l.contains("Copy-Item") || l.contains("Move-Item"))), "{ending}: {who}");
    }
    // (and the reading sees what would not be: a name from elsewhere, one that leads out of the folder, an ending that nobody writes, a pattern, a second list)
    let planted = |by: &str| endings_removed(&body.replacen("(Join-Path $Home_ \"$f.writing\")) {", &format!("(Join-Path $Home_ \"$f.writing\"), {by}) {{"), 1));
    for by in [
        "(Join-Path $env:USERPROFILE $f)",
        "(Join-Path $env:TEMP \"$f.new\")",
        "(Join-Path $Home_ \"..\\$f\")",
        "(Join-Path $Home_ \"$f.bak\")",
        "(Join-Path $Home_ \"$f*\")",
        "(Join-Path $Home_ 'config.toml')",
        "$Home_",
    ] {
        assert!(planted(by).is_err_and(|e| e.contains(by)), "{by}: {:?}", planted(by));
    }
    assert!(endings_removed(&format!("{body}\n    foreach ($p in (Join-Path $Home_ $f)) {{")).is_err_and(|e| e.starts_with("2 lists")));
    let in_a_line = format!("{body}\n    foreach ($p in $hub, $cache) {{ Remove-Item -LiteralPath $p }}");
    assert!(endings_removed(&in_a_line).is_err_and(|e| e.starts_with("a removal in a loop of one line")));
    let empty_first = body.lines().find(|l| l.contains("Get-ChildItem")).expect("the folder is removed only when it is empty");
    assert!(empty_first.contains("-not (Get-ChildItem") && empty_first.contains("-LiteralPath $Home_"), "{empty_first}");

    // the three folders the models need are named only to be said as kept: never in a line that removes, lists to remove, or sets the PATH
    let folders = ["cache", "hub", "huggingface", "hf_", "config", "model", "appdata", "userprofile", "xdg_", ".cache"];
    for l in removals.iter().chain(std::iter::once(&ours_line)) {
        let low = l.to_ascii_lowercase();
        assert!(!folders.iter().any(|f| low.contains(f)), "a line that removes names models, the cache or the config: {l}");
    }
    let kept = body.lines().find(|l| l.contains("Say \"Kept:")).expect("it says what it keeps");
    assert!(kept.contains("$hub") && kept.contains("$cache") && kept.contains("the config file") && kept.contains("$configBase"), "{kept}");
    for var in ["$cache =", "$hub =", "$configBase ="] {
        let l = body.lines().find(|l| l.trim_start().starts_with(var)).unwrap_or_else(|| panic!("no {var}"));
        assert!(!l.contains("Remove-") && !l.contains("$gone") && !l.contains("$stuck"), "a folder that is kept is only named: {l}");
    }
    // (and the places they are looked for are where the engine keeps them: the Hub's cache, Glyd's cache, %APPDATA%\glyd)
    for place in ["HF_HUB_CACHE", "HF_HOME", "GLYD_CACHE", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "$env:APPDATA", ".cache\\glyd", ".cache\\huggingface\\hub"] {
        assert!(body.contains(place), "the kept folders are named by {place}");
    }

    // the PATH loses the install folder's entry and no other
    let rest = body.lines().find(|l| l.trim_start().starts_with("$rest =")).expect("the PATH without the install folder");
    assert!(rest.contains("Where-Object { -not (Test-Home $_) }"), "{rest}");
    let is_home = ps1.lines().find(|l| l.starts_with("function Test-Home(")).expect("what the folder's entry is");
    assert!(is_home.contains("ExpandEnvironmentVariables($Entry).TrimEnd('\\') -eq $Home_.TrimEnd('\\')"), "{is_home}");
    let sets: Vec<&str> = body.lines().filter(|l| l.contains("Set-UserPath") || l.contains("SetEnvironmentVariable")).collect();
    assert!(sets.len() == 1 && sets[0].trim() == "Set-UserPath ($rest -join ';')", "one write of the user's PATH from the rest: {sets:?}");
    // (it is written to this account's part of the registry, as it stands there, and as that value alone)
    let write = function_body(&ps1, "Set-UserPath([string]$Value)");
    assert!(write.contains("[Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')"), "{write}");
    let changes: Vec<&str> = write.lines().flat_map(|l| l.match_indices("$k.").map(move |(at, _)| &l[at..])).collect();
    assert!(
        changes.iter().filter(|c| c.starts_with("$k.SetValue('Path', ") || c.starts_with("$k.DeleteValue('Path', ")).count() == 2
            && changes.iter().all(|c| !c.starts_with("$k.Set") && !c.starts_with("$k.Delete") || c.contains("Value('Path', ")),
        "{changes:?}"
    );
    assert!(ps1.contains("DoNotExpandEnvironmentNames") && write.contains("$k.GetValueKind('Path')"), "its names and its kind stay");
    assert!(!ps1.contains("'Machine'") && !ps1.contains("LocalMachine"), "the machine's PATH needs administrator rights and is not touched");
}

/// scripts/winget_manifest.sh makes the three manifests from a release's `SHA256SUMS-engine`, and scripts/check_winget.sh holds them to it: their files, their
/// package and version, the schema they name, the release's zip and its sha256 as the list has it. Run here against a made-up release in a folder
/// (GLYD_RELEASE_URL=file:///DIR), with a `cosign` that says yes or no standing in for the real one, and against the manifests this repository keeps (the structure,
/// with their own hash as the list: the release's run, .github/workflows/release.yml, makes them from the real release).
#[cfg(unix)]
#[test]
fn the_winget_manifests_are_made_from_a_releases_list_and_the_check_holds_them_to_it() {
    use std::process::{Command, Output};
    if Command::new("curl").arg("--version").output().is_err() {
        eprintln!("no curl on this computer: the winget scripts' test is not run");
        return;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let d = std::env::temp_dir().join(format!("glyd-winget-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let (release, bin, out) = (d.join("release"), d.join("bin"), d.join("out"));
    for p in [&release, &bin] {
        std::fs::create_dir_all(p).unwrap();
    }
    let v = "0.98.1";
    let zip = format!("glyd-engine-v{v}-windows-x86_64.zip");
    let sha = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
    let list = |zip_line: bool| {
        let mut t = format!("{}  glyd-engine-v{v}-linux-x86_64.tar.gz\n", "0".repeat(64));
        if zip_line {
            t.push_str(&format!("{sha}  {zip}\n"));
        }
        std::fs::write(release.join("SHA256SUMS-engine"), t).unwrap();
    };
    list(true);
    std::fs::write(release.join("SHA256SUMS-engine.sigstore.json"), "{}").unwrap();
    // (a cosign that is on the PATH ahead of any real one: the script checks the list's signature where it finds one)
    let cosign = |ok: bool| {
        use std::os::unix::fs::PermissionsExt;
        let p = bin.join("cosign");
        std::fs::write(&p, format!("#!/bin/sh\nexit {}\n", if ok { 0 } else { 1 })).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let sh = |script: &str, args: &[&str], url: &Path| -> Output {
        let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap_or_default());
        Command::new("sh")
            .arg(root.join("scripts").join(script))
            .args(args)
            .env("PATH", path)
            .env("GLYD_RELEASE_URL", format!("file://{}", url.display()))
            .output()
            .unwrap()
    };
    let said = |o: &Output| format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    let out_s = out.to_str().unwrap();
    let manifests = out.join("manifests/g/Glyd/Glyd").join(v);

    // a signed list: the three manifests, the zip's hash as the list has it, in capitals as winget's own files have it
    cosign(true);
    let o = sh("winget_manifest.sh", &[v, out_s], &release);
    assert!(o.status.success(), "{}", said(&o));
    assert!(said(&o).contains("signature checked"), "{}", said(&o));
    let installer = std::fs::read_to_string(manifests.join("Glyd.Glyd.installer.yaml")).unwrap();
    assert!(installer.contains(&format!("InstallerSha256: {}\n", sha.to_ascii_uppercase())), "{installer}");
    assert!(installer.contains(&format!("InstallerUrl: https://github.com/surya-koritala/Glyd/releases/download/v{v}/{zip}\n")), "{installer}");
    let o = sh("check_winget.sh", &[v, out_s], &release);
    assert!(o.status.success() && said(&o).contains("are ok"), "{}", said(&o));

    // each way a manifest can be wrong is said, and fails the check
    let edit = |file: &str, from: &str, to: &str| {
        let p = manifests.join(file);
        let t = std::fs::read_to_string(&p).unwrap();
        assert!(t.contains(from), "{file} has no {from}");
        std::fs::write(&p, t.replace(from, to)).unwrap();
        (p, t)
    };
    let fails = |words: &str| {
        let o = sh("check_winget.sh", &[v, out_s], &release);
        assert!(!o.status.success() && said(&o).contains(words), "wanted {words:?}: {}", said(&o));
    };
    let (p, t) = edit("Glyd.Glyd.installer.yaml", &sha.to_ascii_uppercase(), &"A".repeat(64));
    fails("SHA256SUMS-engine of v0.98.1 lists");
    std::fs::write(p, t).unwrap();
    let (p, t) = edit("Glyd.Glyd.installer.yaml", &format!("releases/download/v{v}/"), "releases/download/v0.0.1/");
    fails("InstallerUrl");
    std::fs::write(p, t).unwrap();
    let (p, t) = edit("Glyd.Glyd.yaml", &format!("PackageVersion: {v}"), "PackageVersion: 0.0.1");
    fails("Glyd.Glyd.yaml does not say: PackageVersion");
    std::fs::write(p, t).unwrap();
    let (p, t) = edit("Glyd.Glyd.locale.en-US.yaml", "ManifestVersion: 1.10.0", "ManifestVersion: 1.9.0");
    fails("does not say: ManifestVersion: 1.10.0");
    std::fs::write(p, t).unwrap();
    let (p, t) = edit("Glyd.Glyd.yaml", "winget-manifest.version.1.10.0", "winget-manifest.installer.1.10.0");
    fails("does not name the schema");
    std::fs::write(p, t).unwrap();
    let gone = manifests.join("Glyd.Glyd.locale.en-US.yaml");
    let kept = std::fs::read(&gone).unwrap();
    std::fs::remove_file(&gone).unwrap();
    fails("Glyd.Glyd.locale.en-US.yaml is missing");
    std::fs::write(&gone, kept).unwrap();
    // a list that does not name the zip: no manifest is made and the check has nothing to compare with
    list(false);
    let o = sh("winget_manifest.sh", &[v, d.join("none").to_str().unwrap()], &release);
    assert!(!o.status.success() && said(&o).contains("does not list"), "{}", said(&o));
    fails("does not list");
    list(true);
    // a list whose signature does not verify makes no manifest
    cosign(false);
    let o = sh("winget_manifest.sh", &[v, d.join("unsigned").to_str().unwrap()], &release);
    assert!(!o.status.success() && said(&o).contains("is not signed by release-gpu.yml"), "{}", said(&o));
    assert!(!d.join("unsigned").exists(), "nothing was made of an unsigned list");

    // the manifests this repository keeps: each release's three files are well formed, with their own hash as the list's
    let kept_dir = root.join("winget/manifests/g/Glyd/Glyd");
    let mut versions = 0;
    for e in std::fs::read_dir(&kept_dir).unwrap().flatten() {
        let ver = e.file_name().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(e.path().join("Glyd.Glyd.installer.yaml")).unwrap();
        let own = text.lines().find_map(|l| l.trim_start().strip_prefix("InstallerSha256: ")).expect("a hash").to_ascii_lowercase();
        let own_release = d.join(format!("own-{ver}"));
        std::fs::create_dir_all(&own_release).unwrap();
        std::fs::write(own_release.join("SHA256SUMS-engine"), format!("{own}  glyd-engine-v{ver}-windows-x86_64.zip\n")).unwrap();
        let o = sh("check_winget.sh", &[&ver, root.join("winget").to_str().unwrap()], &own_release);
        assert!(o.status.success(), "winget/ holds a manifest of {ver} that is not well formed: {}", said(&o));
        versions += 1;
    }
    assert!(versions >= 1, "winget/ holds no release's manifests");
    let _ = std::fs::remove_dir_all(&d);
}

/// Who signed a release's file is checked by the workflow file whose job signed it, at the release's tag: scripts/install.sh, `glyd update`
/// (src/bin/glyd/update.rs, in every release from 0.37.0 on), docker/fetch.sh and scripts/winget_manifest.sh name release.yml for the compression program's
/// files and release-gpu.yml for the engine's. Every signed release (0.34.0 on) was signed so, and the release, now one run of release.yml, still signs under
/// those two names: release.yml's own job the compression program's list, and release-gpu.yml (a piece it calls, which starts on nothing of its own) the
/// engine's. Were the engine's files signed by release.yml, every installed glyd's `glyd update` would refuse the next release. Read here as text.
#[test]
fn the_release_signs_each_file_under_the_name_every_verifier_checks() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    // the verifiers: the compression program's files by release.yml, the engine's by release-gpu.yml, each at the release's tag
    let install = script("install.sh");
    assert!(install.contains(r#"verify_signature "$url" "$tmp/$name.tar.gz" "$name.tar.gz" release.yml"#), "install.sh: the compression program's tarball");
    assert!(install.contains(r#"verify_signature "$eurl" "$tmp/$ename.tar.gz" "$ename.tar.gz" release-gpu.yml"#), "install.sh: the engine's tarball");
    assert!(install.contains("$REPO/.github/workflows/$4@${GLYD_VERIFY_REF:-refs/tags/v$GLYD_VERSION}"), "install.sh: the workflow at the release's tag");
    let fetch = read("docker/fetch.sh");
    assert!(fetch.contains("signed_list SHA256SUMS release.yml\n") && fetch.contains("signed_list SHA256SUMS-engine release-gpu.yml\n"), "docker/fetch.sh");
    assert!(script("winget_manifest.sh").contains("$REPO/.github/workflows/release-gpu.yml@refs/tags/v$v"), "winget_manifest.sh");
    let update = read("src/bin/glyd/update.rs");
    assert!(
        update.contains(r#"sums: "SHA256SUMS", workflow: "release.yml""#) && update.contains(r#"sums: "SHA256SUMS-engine", workflow: "release-gpu.yml""#),
        "glyd update"
    );
    // the signers
    let release = read(".github/workflows/release.yml");
    let gpu = read(".github/workflows/release-gpu.yml");
    let signs = |text: &str, sums: &str| text.contains("uses: ./.github/actions/sign-release") && text.contains(&format!("sums: {sums}\n"));
    assert!(
        signs(&release, "SHA256SUMS") && !release.contains("sums: SHA256SUMS-engine"),
        "release.yml signs SHA256SUMS itself, and the engine's list only through release-gpu.yml"
    );
    assert!(release.contains("uses: ./.github/workflows/release-gpu.yml\n"), "release.yml calls release-gpu.yml");
    assert!(signs(&gpu, "SHA256SUMS-engine") && gpu.contains("pattern: engine-bundle-*"), "release-gpu.yml signs the engine's tarballs and zip and their list");
    let on = gpu.split("\non:\n").nth(1).and_then(|rest| rest.split("\n\n").next()).expect("release-gpu.yml's on:");
    assert!(
        on.trim_start().starts_with("workflow_call:") && !on.contains("push") && !on.contains("workflow_dispatch"),
        "release-gpu.yml starts on nothing of its own: {on}"
    );
}

/// What install.sh says it installs: on a Mac the release's glyd, whose engine is linked in and runs models on the Apple GPU or the CPU backend, not "the compression
/// program" (which the audit of 2026-12-09 read there); on Linux the compression program, which the engine's install follows. `cli_said` is run by sh.
#[cfg(unix)]
#[test]
fn install_sh_says_a_mac_gets_the_engine_not_the_compression_program_alone() {
    let install = script("install.sh");
    let start = install.find("\ncli_said() {").expect("install.sh has cli_said");
    let body = &install[start..start + install[start..].find("\n}\n").expect("cli_said ends with a brace at the start of a line") + 3];
    assert!(install.contains(r#"step "Installing $(cli_said "$plat") (the release's tarball"#), "install_cli says what cli_said says");
    let said = |plat: &str| {
        let out = std::process::Command::new("sh").arg("-c").arg(format!("GLYD_VERSION=0.39.0\n{body}\ncli_said {plat}")).output().expect("sh runs");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let mac = said("macos-arm64");
    assert!(
        mac.starts_with("glyd 0.39.0 for macos-arm64") && mac.contains("engine linked in") && mac.contains("Apple GPU") && mac.contains("CPU backend"),
        "{mac}"
    );
    assert!(!mac.contains("compression program"), "{mac}");
    for plat in ["linux-x86_64", "linux-aarch64"] {
        assert_eq!(said(plat), format!("the compression program, glyd 0.39.0 for {plat}"));
    }
}

/// The audit of 2026-12-10: install.sh said "Installing Glyd's engine and its GPU library" where the engine runs its own kernels (doctor says "GPU library none"), and
/// with `--engine=cpu` no GPU is involved at all.
#[test]
fn install_sh_names_no_gpu_library() {
    let install = script("install.sh");
    assert!(install.contains(r#"step "Installing Glyd's engine, $GLYD_VERSION for $eplat (the release's tarball, checked against its sha256)""#));
    assert!(!install.contains("Installing Glyd's engine and its GPU library"), "the engine loads no GPU library");
    assert!(
        install.contains(r#"then with=" with an AMD GPU"; else with=${found:+ with an NVIDIA GPU}; fi"#)
            && install.contains(r#"step "Installing Glyd on Linux$with: "#),
        "the GPU that answered is named, and none where none did"
    );
}

/// The end of install.sh for a GPU (`ended`), run by sh with a glyd of the test's own: doctor's short form where the release has one, all of doctor where it has
/// not; then one sentence that names no model and holds for every computer. Where typing glyd does not reach the one installed it says what does.
#[cfg(unix)]
#[test]
fn install_sh_ends_on_what_doctor_finds_in_short_and_one_sentence() {
    use std::os::unix::fs::PermissionsExt;
    let install = script("install.sh");
    assert!(install.contains("\n    ended\n"), "main ends an install for a GPU by `ended`");
    let funcs = ["glyd_reached", "check_first", "path_line", "on_path", "installed", "goes_on", "type_glyd", "ended"].map(|n| sh_function(&install, n)).concat();
    let dir = std::env::temp_dir().join(format!("glyd-install-end-{}", std::process::id()));
    let (bin, other) = (dir.join("bin"), dir.join("other"));
    let program = |d: &Path, text: &str| {
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join("glyd"), text).unwrap();
        std::fs::set_permissions(d.join("glyd"), std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    program(
        &bin,
        "#!/bin/sh\ncase \"$1 ${2:-}\" in\n  'help doctor') echo \"Usage: glyd doctor $FORMS\" ;;\n  *) echo \"asked: $*\"; exit $MISSING ;;\nesac\n",
    );
    program(&other, "#!/bin/sh\n");
    let run = |found: &str, path: &str, shell: &str, forms: &str, missing: &str, no_path: &str| {
        let head = "set -eu\nsay() { printf '==> %s\\n' \"$*\"; }\nwarn() { printf 'warn: %s\\n' \"$*\"; }\nos=Linux DRIVER_MIN=580\n";
        let out = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("{head}{funcs}\ncheck_first\nended"))
            .env("PATH", format!("{path}/usr/bin:/bin"))
            .envs([("bin", bin.to_str().unwrap()), ("found", found), ("SHELL", shell), ("FORMS", forms), ("MISSING", missing)])
            .envs([("HOME", dir.to_str().unwrap()), ("GLYD_NO_PATH", no_path)])
            .output()
            .expect("sh runs");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let here = format!("{}:", bin.display());
    let (gpu, glyd) = ("NVIDIA L4|580.1|8.9", bin.join("glyd").display().to_string());

    let all_well = run(gpu, &here, "/bin/bash", "[--short]", "0", "1");
    assert_eq!(all_well, "==> This computer (glyd doctor says all of it):\nasked: doctor --short\n==> Type glyd to start.\n");
    // (a release from before the short form: all of doctor)
    assert_eq!(run(gpu, &here, "/bin/bash", "", "0", "1"), "==> This computer:\nasked: doctor\n==> Type glyd to start.\n");

    // (the folder is not on PATH, and the startup file is left as it is or is another shell's: the whole path)
    let whole = format!("==> Type {glyd} to start.\n");
    for (shell, no_path) in [("/usr/bin/bash", "1"), ("", "")] {
        let said = run(gpu, "", shell, "[--short]", "0", no_path);
        assert!(said.ends_with(&whole), "{said}");
    }
    // (another glyd comes first: said, and the same)
    let second = run(gpu, &format!("{}:{here}", other.display()), "/bin/bash", "[--short]", "0", "1");
    assert!(second.starts_with("warn: another glyd comes first on your PATH: ") && second.ends_with(&whole), "{second}");
    // (a new terminal finds it by the line that the installer writes, and this one by the path)
    let new = run(gpu, "", "/bin/bash", "[--short]", "0", "");
    assert!(new.ends_with(&format!("==> Open a new terminal and type glyd to start. (In this one: {glyd})\n")), "{new}");

    // (something is missing: its fixes come first; no GPU answered: the driver)
    let missing = run(gpu, &here, "/bin/bash", "[--short]", "1", "1");
    assert!(missing.ends_with("==> Something is missing: do what each fix: line above says first.\n==> Type glyd to start.\n"), "{missing}");
    let none = run("", &here, "/bin/bash", "[--short]", "0", "1");
    assert!(none.contains("==> No NVIDIA GPU answered here (nvidia-smi), so Glyd uses the CPU backend") && none.contains("sudo apt install nvidia-driver-580"));
    assert!(none.ends_with("==> Type glyd to start.\n"), "{none}");
    // (with options of the command's own)
    let words = |args: &str| {
        let head = "set -eu\nsay() { printf '==> %s\\n' \"$*\"; }\n";
        let text = format!("{head}{}{}type_glyd {args}", sh_function(&install, "glyd_reached"), sh_function(&install, "type_glyd"));
        let out = std::process::Command::new("/bin/sh").args(["-c", &text]).env("PATH", format!("{here}/usr/bin:/bin")).env("bin", &bin).output().unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    assert_eq!(words("' again' 'run --device cpu'"), "==> Type glyd run --device cpu to start again.\n");
    let _ = std::fs::remove_dir_all(&dir);
}

/// install.sh makes every new terminal find glyd: one line at the end of the startup file of this account's own shell, once, and `--uninstall` takes that line out
/// and leaves the rest of the file as it was. Not with GLYD_NO_PATH=1, in a shell it does not know, or for a folder whose name the line would not hold as it is.
#[cfg(unix)]
#[test]
fn install_sh_puts_one_line_in_the_shells_startup_file_and_takes_it_out_again() {
    let install = script("install.sh");
    let funcs = ["path_line", "on_path", "off_path"].map(|n| sh_function(&install, n)).concat();
    assert!(sh_function(&install, "next_is").contains("\n  if on_path; then") && sh_function(&install, "first_chat").contains("elif on_path; then"));
    assert!(sh_function(&install, "uninstall").contains("&& off_path\n"));
    let dir = std::env::temp_dir().join(format!("glyd-install-path-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let run = |what: &str, os: &str, shell: &str, bin: &str, no: &str| {
        let head = "set -eu\nsay() { printf '==> %s\\n' \"$*\"; }\ngone= tmp=$HOME\n";
        let out = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("{head}{funcs}\n{what}"))
            .env_clear()
            .envs([("PATH", "/usr/bin:/bin"), ("HOME", dir.to_str().unwrap()), ("os", os), ("SHELL", shell), ("bin", bin), ("GLYD_NO_PATH", no)])
            .output()
            .expect("sh runs");
        (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let text = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap_or_default();
    let line = "export PATH=\"/h/.local/bin:$PATH\"  # Glyd's installer\n";
    for (os, shell, file, own) in [
        ("Linux", "/bin/bash", ".bashrc", "alias ll='ls -l'"),
        ("Darwin", "/bin/bash", ".bash_profile", "export PATH=\"/h/.local/bin:$PATH\""),
        ("Darwin", "/bin/zsh", ".zshrc", "autoload -U compinit"),
    ] {
        // (the last line of the person's file has no end)
        std::fs::write(dir.join(file), own).unwrap();
        let (ok, said) = run("on_path", os, shell, "/h/.local/bin", "");
        assert!(ok && said == format!("==> New terminals find glyd: one line was added to {}/{file}\n", dir.display()), "{said}");
        assert_eq!(text(file), format!("{own}\n{line}"));
        assert_eq!(run("on_path", os, shell, "/h/.local/bin", ""), (true, String::new()), "once");
        assert_eq!(text(file), format!("{own}\n{line}"));
        assert!(run("off_path; echo \"$gone\"", os, "", "/h/.local/bin", "").1.contains(file));
        assert_eq!(text(file), format!("{own}\n"), "the person's own lines stay");
    }
    // (fish reads a folder of files: one of its own, which goes whole)
    let fish = ".config/fish/conf.d/glyd.fish";
    assert!(run("on_path", "Linux", "/usr/bin/fish", "/h/.local/bin", "").0);
    assert_eq!(text(fish), "fish_add_path --path \"/h/.local/bin\"  # Glyd's installer\n");
    assert!(run("off_path", "Linux", "", "/h/.local/bin", "").0 && !dir.join(fish).exists());
    let before = text(".bashrc");
    for (shell, bin, no) in [("/bin/bash", "/h/.local/bin", "1"), ("/bin/tcsh", "/h/.local/bin", ""), ("", "/h/.local/bin", "")]
        .into_iter()
        .chain(["/h/a\"b", "/h/$(id)", "/h/`id`", "/h/a\\b", "/h/a:b", "/h/a\nb"].map(|b| ("/bin/bash", b, "")))
    {
        assert!(!run("on_path", "Linux", shell, bin, no).0, "{shell} {bin}");
    }
    assert_eq!(text(".bashrc"), before);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--uninstall` takes out the folders it leaves empty, and none that holds a file: a conversation, a setting or a link to somewhere else stays.
#[cfg(unix)]
#[test]
fn install_sh_uninstall_takes_out_empty_folders_alone() {
    let install = script("install.sh");
    let un = sh_function(&install, "uninstall");
    assert!(un.find("  empty_dirs\n").unwrap() > un.find("rm -rf \"$cli\"").unwrap(), "after the files");
    let home = std::env::temp_dir().join(format!("glyd-install-empty-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    let run = || {
        let out = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("set -eu\ngone=\n{}\nempty_dirs\nprintf '%s' \"$gone\"", sh_function(&install, "empty_dirs")))
            .env_clear()
            .envs([("PATH", "/usr/bin:/bin"), ("HOME", home.to_str().unwrap())])
            .output()
            .expect("sh runs");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let [data, state, conf] = [".local/share/glyd", ".local/state/glyd", ".config/glyd"].map(|d| home.join(d));
    for d in [data.clone(), state.join("logs"), conf.join("code")] {
        std::fs::create_dir_all(d).unwrap();
    }
    assert!(run().contains(".local/share/glyd"));
    assert!(!data.exists() && !state.exists() && !conf.exists() && home.join(".local/share").exists());
    assert_eq!(run(), "", "nothing left to take out");
    std::fs::create_dir_all(data.join("code")).unwrap();
    std::fs::write(data.join("code/opencode.db"), "a conversation").unwrap();
    std::fs::create_dir_all(&conf).unwrap();
    std::fs::write(conf.join("config.toml"), "x").unwrap();
    std::fs::create_dir_all(home.join("elsewhere")).unwrap();
    std::os::unix::fs::symlink(home.join("elsewhere"), &state).unwrap();
    assert_eq!(run(), "");
    assert!(data.join("code/opencode.db").exists() && conf.join("config.toml").exists() && state.exists());
    let _ = std::fs::remove_dir_all(&home);
}

/// Both installers ask a person alone whether to start now (a terminal or a window, no CI, not asked to stop), where nothing is missing and the program installed says
/// that its run needs no name: the words `With no MODEL` in `glyd help run`. install.sh reads from the terminal, as in `curl ... | sh` the input is the script.
#[test]
fn the_installers_ask_a_person_alone_whether_to_start() {
    let sh = script("install.sh");
    let goes = sh_function(&sh, "goes_on");
    for t in ["[ -n \"${brief:-}\" ]", "\"${GLYD_NO_START:-}\" != 1", "[ -z \"${CI:-}\" ]", "(: </dev/tty) 2>/dev/null", "help run", "'With no MODEL'"] {
        assert!(goes.contains(t), "{t}");
    }
    let start = sh_function(&sh, "start_now");
    assert!(start.contains("printf 'Start now? [Y/n] '") && start.contains("read -r answer </dev/tty") && start.contains("\"$bin/glyd\" \"$@\" </dev/tty || true"));
    assert!(sh_function(&sh, "ended").contains("[ -n \"${found:-}\" ] && goes_on && \"$bin/glyd\" doctor $short"));
    let ps1 = script("install.ps1");
    assert!(ps1.contains("if ($Brief -and $env:GLYD_NO_START -ne '1' -and -not $env:CI -and (& $exe help run | Out-String) -match 'With no MODEL') {"));
    assert!(ps1.contains("if ((Read-Host 'Start now? [Y/n]') -match '^\\s*n') { Say \"Type $glyd to start.\"; return }"));
    // (no installer sends everybody to one model)
    for text in [&sh, &ps1] {
        assert!(!text.contains("granite") && !text.contains("glyd ls --all"), "a model's name");
    }
    // (commands of modules that a Windows PowerShell started by a program of PowerShell 7's does not find)
    for line in ps1.lines().filter(|l| !l.trim_start().starts_with('#')) {
        assert!(!["Get-FileHash", "Expand-Archive", "Add-Type"].iter().any(|c| line.contains(c)), "{line}");
    }
    assert!(ps1.contains("$Brief = -not [Console]::IsOutputRedirected -and -not [Console]::IsInputRedirected"));
}

/// The end of install.ps1, read as text: the short form where the release has one, doctor's exit code the last there is, and the sentence of every install, with the
/// path where typing glyd does not reach the program installed.
#[test]
fn install_ps1_ends_on_what_doctor_finds_in_short_and_one_sentence() {
    let ps1 = script("install.ps1");
    let end = &ps1[ps1.find("        $exe = Join-Path $Home_ 'glyd.exe'\n        # (nvidia-smi").expect("the end of the install")..];
    let at = |t: &str| end.find(t).unwrap_or_else(|| panic!("no {t}"));
    assert!(at("nvidia-smi -L") < at("& $exe doctor --short") && at("& $exe doctor --short") < at("if ($LASTEXITCODE) { Say 'Something is missing"));
    assert!(end.contains("else { Say 'This computer:'; & $exe doctor }") && end.contains("& $exe help doctor | Out-String) -match '--short'"));
    assert!(end.contains("$reached.Source -eq $exe) { 'glyd' }"), "the command works as it is copied");
    assert!(at("elseif (-not $gpu -and -not $Brief)") < end.rfind("        Say \"Type $glyd to start.\"\n").unwrap(), "the sentence is the last");
    assert!(!ps1.contains("marked NO"), "doctor marks no line NO");
}

/// #160: install.sh on Linux takes the engine without its GPU kernels where the release has it, and asks the glyd it put in for this GPU's; a release from before
/// that has the whole engine alone, which is taken as it was; and GLYD_ENGINE_TARBALL is either. `install_engine` is run by sh against releases in a folder, whose
/// glyd writes down what it is asked.
#[cfg(unix)]
#[test]
fn install_sh_takes_the_engine_without_its_kernels_and_asks_for_this_gpus() {
    use std::os::unix::fs::PermissionsExt;
    let install = script("install.sh");
    let funcs = ["step", "fetch", "sha256_of", "verify_signature", "install_engine"].map(|n| sh_function(&install, n)).concat();
    let dir = std::env::temp_dir().join(format!("glyd-install-core-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let release = dir.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let sh = |line: String, env: &[(&str, String)]| {
        let mut c = std::process::Command::new("sh");
        c.arg("-c").arg(line).envs(env.iter().map(|(k, v)| (*k, v.as_str())));
        let o = c.output().expect("sh runs");
        (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
    };
    for (kind, version) in [("engine", "0.41.0"), ("engine", "0.42.0"), ("core", "0.42.0")] {
        let name = format!("glyd-{kind}-v{version}-linux-x86_64");
        let d = release.join(&name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("glyd"), format!("#!/bin/sh\necho \"{kind} $*\" >> \"$ASKED\"\necho 'glyd {version}'\n")).unwrap();
        std::fs::set_permissions(d.join("glyd"), std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(d.join("LICENSE"), "license").unwrap();
        // (the credits of others' work: in the later release's alone, as the releases before it had none)
        if version != "0.41.0" {
            std::fs::write(d.join("NOTICE"), "notice").unwrap();
        }
        let line = format!(
            "{}\ncd '{}' && tar -czf {name}.tar.gz {name} && sha256_of {name}.tar.gz > {name}.tar.gz.sha256",
            sh_function(&install, "sha256_of"),
            release.display()
        );
        assert!(sh(line, &[]).0);
    }
    let run = |version: &str, more: &[(&str, String)]| {
        let (cli, bin, tmp, asked) = (dir.join("cli"), dir.join("bin"), dir.join("tmp"), dir.join("asked"));
        for d in [&cli, &bin, &tmp] {
            let _ = std::fs::remove_dir_all(d);
            std::fs::create_dir_all(d).unwrap();
        }
        let _ = std::fs::remove_file(&asked);
        let head = "set -eu\nsay() { printf '==> %s\\n' \"$*\"; }\nwarn() { printf 'warn: %s\\n' \"$*\"; }\ndie() { printf 'die: %s\\n' \"$*\"; exit 1; }\narch=x86_64 REPO=none\n";
        let mut env = vec![
            ("GLYD_VERSION", version.to_string()),
            ("GLYD_RELEASE_URL", format!("file://{}", release.display())),
            ("GLYD_SKIP_VERIFY", "1".into()),
            ("GLYD_NO_SERVICE", "1".into()),
            ("ASKED", asked.display().to_string()),
            ("cli", cli.display().to_string()),
            ("bin", bin.display().to_string()),
            ("tmp", tmp.display().to_string()),
        ];
        env.extend(more.iter().cloned());
        let (ok, said) = sh(format!("{head}{funcs}\ninstall_engine"), &env);
        assert!(ok, "{said}");
        std::fs::read_to_string(&asked).unwrap_or_default()
    };
    let credits = || std::fs::read_to_string(dir.join("cli/NOTICE-engine")).ok();
    let core = run("0.42.0", &[]);
    assert_eq!(credits().as_deref(), Some("notice"));
    assert!(core.contains("core backend fetch\n") && !core.contains("engine "), "{core}");
    let before = run("0.41.0", &[]);
    assert_eq!(credits(), None, "a release without the file installs as it did");
    assert!(before.contains("engine --version") && !before.contains("backend"), "{before}");
    let tarball = |kind: &str| [("GLYD_ENGINE_TARBALL", release.join(format!("glyd-{kind}-v0.42.0-linux-x86_64.tar.gz")).display().to_string())];
    assert!(run("0.42.0", &tarball("core")).contains("core backend fetch\n"));
    let whole = run("0.42.0", &tarball("engine"));
    assert!(whole.contains("engine --version") && !whole.contains("backend"), "{whole}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The text of the sh function `NAME() { ... }` of a script: from its line to the closing brace at the start of a line.
fn sh_function(text: &str, name: &str) -> String {
    let start = text.find(&format!("\n{name}() {{")).unwrap_or_else(|| panic!("no sh function {name}"));
    let rest = &text[start..];
    rest[..rest.find("\n}\n").unwrap_or_else(|| panic!("{name} does not end with a brace at the start of a line")) + 3].to_string()
}

/// install.sh on Linux says in one line the GPU it found, by nvidia-smi (name, driver, compute capability), and what it installs for it, and
/// `--engine=gpu|cpu|none` (GLYD_ENGINE) chooses instead: the engine for a GPU of Turing or newer; the compression program, with one line that says
/// what to do, where no GPU answers or the GPU is older than the engine runs on; a driver before R510, which has no compute capability to give, is
/// taken at its word. `gpu_found` and `choose` are run by sh, with an nvidia-smi of the test's own.
#[cfg(unix)]
#[test]
fn install_sh_says_the_gpu_it_found_and_what_it_chose() {
    use std::os::unix::fs::PermissionsExt;
    let install = script("install.sh");
    // (step: with quietly, the function after it)
    let funcs = ["step", "gpu_found", "nvidia_card", "amd_card", "choose"].map(|n| sh_function(&install, n)).concat();
    assert!(install.contains("      --engine=*) GLYD_ENGINE=${a#--engine=} ;;"), "install.sh takes --engine=");
    assert!(install.contains("\n  choose\n  if [ \"$choice\" = cpu ]; then"), "main installs by the choice");
    let dir = std::env::temp_dir().join(format!("glyd-install-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // (the -L query answers where FAKE_L is set; the three-field query prints FAKE_Q3, or fails as a driver before R510 does; the two-field one FAKE_Q2)
    let smi = dir.join("nvidia-smi");
    std::fs::write(
        &smi,
        "#!/bin/sh\ncase \"$*\" in\n  *-L*) [ -n \"$FAKE_L\" ] || exit 9; echo 'GPU 0: x' ;;\n  \
         *compute_cap*) [ -n \"$FAKE_Q3\" ] || { echo 'Field \"compute_cap\" is not a valid field to query.'; exit 2; }; echo \"$FAKE_Q3\" ;;\n  \
         *) echo \"$FAKE_Q2\" ;;\nesac\n",
    )
    .unwrap();
    std::fs::set_permissions(&smi, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = format!("{}:{}", dir.display(), std::env::var("PATH").unwrap_or_default());
    let run = |env: &[(&str, &str)]| {
        let mut c = std::process::Command::new("sh");
        c.arg("-c")
            .arg(format!(
                "set -eu\nsay() {{ printf '==> %s\\n' \"$*\"; }}\ndie() {{ printf 'die: %s\\n' \"$*\"; exit 1; }}\nDRIVER_MIN=580 GLYD_VERSION=9.9.9\narch=${{FAKE_ARCH:-x86_64}}\n{funcs}\nchoose\necho \"choice=$choice\""
            ))
            .env("PATH", &path)
            .env_remove("GLYD_ENGINE")
            .env_remove("GLYD_CPU_ENGINE")
            .env_remove("brief")
            .env("GLYD_PCI", &dir)
            .env("GLYD_KFD", dir.join("kfd"));
        for (k, v) in env {
            c.env(k, v);
        }
        let out = c.output().expect("sh runs");
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let ada = [("FAKE_L", "1"), ("FAKE_Q3", "NVIDIA GeForce RTX 4080 SUPER, 580.95.05, 8.9")];
    assert_eq!(
        run(&ada),
        "==> GPU: NVIDIA GeForce RTX 4080 SUPER, driver 580.95.05, compute capability 8.9: installing the compression program and Glyd's engine for this GPU.\nchoice=gpu"
    );
    let none = run(&[]);
    assert!(none.starts_with("==> GPU: none answered here (nvidia-smi): installing the compression program. --engine=cpu installs"), "{none}");
    assert!(none.contains("sudo apt install nvidia-driver-580") && none.ends_with("\nchoice=none") && none.lines().count() == 2, "one line: {none}");
    let volta = run(&[("FAKE_L", "1"), ("FAKE_Q3", "Tesla V100-SXM2-16GB, 570.86.15, 7.0")]);
    assert!(
        volta.starts_with("==> GPU: Tesla V100-SXM2-16GB, driver 570.86.15, compute capability 7.0, older than Glyd's engine runs on (Turing or newer)"),
        "{volta}"
    );
    for (name, cc) in [("Tesla T4", "7.5"), ("NVIDIA B200", "10.0"), ("NVIDIA GeForce RTX 5090", "12.0")] {
        let new = run(&[("FAKE_L", "1"), ("FAKE_Q3", &format!("{name}, 580.86.15, {cc}"))]);
        assert!(
            new.starts_with(&format!("==> GPU: {name}, driver 580.86.15, compute capability {cc}: installing the compression program and Glyd's engine")),
            "{new}"
        );
    }
    assert!(volta.ends_with("choice=none") && volta.lines().count() == 2, "{volta}");
    // (a person at a terminal gets the engine where no GPU answers, and is told of a card that has no driver yet)
    let person = [("brief", "1")];
    let slow = run(&person);
    assert!(
        slow.starts_with("==> No graphics card here that Glyd runs on: installing Glyd to run models on this computer's processor")
            && slow.ends_with("choice=cpu"),
        "{slow}"
    );
    let card = |name: &str, vendor: &str, class: &str| {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        std::fs::write(dir.join(name).join("vendor"), vendor).unwrap();
        std::fs::write(dir.join(name).join("class"), class).unwrap();
    };
    card("0000:01:00.1", "0x10de\n", "0x040300\n");
    card("0000:0d:00.0", "0x1002\n", "0x030000\n");
    assert_eq!(run(&person), slow, "the card's sound part and another maker's card are no NVIDIA card");
    card("0000:01:00.0", "0x10de\n", "0x030000\n");
    let undriven = run(&person);
    assert!(undriven.starts_with("==> This computer has an NVIDIA card, but its driver is not installed") && undriven.ends_with("choice=cpu"), "{undriven}");
    let aged = run(&[("FAKE_L", "1"), ("FAKE_Q3", "Tesla V100-SXM2-16GB, 570.86.15, 7.0"), person[0]]);
    assert!(aged.starts_with("==> Tesla V100-SXM2-16GB is older than Glyd can use") && aged.ends_with("choice=cpu"), "{aged}");
    assert_eq!(run(&[]), none, "a log reads what it did");
    assert_eq!(run(&[ada[0], ada[1], person[0]]), "==> NVIDIA GeForce RTX 4080 SUPER: downloading Glyd 9.9.9 for it\nchoice=gpu");
    // (AMD's, by what Linux's driver says of each: gfx_target_version, simd_count, simd_per_cu. Node 0 is the processor, which has none)
    let amd = |gfx: &str, simds: u32| {
        let _ = std::fs::remove_dir_all(dir.join("kfd"));
        for (node, gfx, simds) in [("0", "0", 0), ("1", gfx, simds)] {
            std::fs::create_dir_all(dir.join("kfd").join(node)).unwrap();
            let text = format!("cpu_cores_count 0\nsimd_count {simds}\nsimd_per_cu 2\nvendor_id 4098\ngfx_target_version {gfx}\ndrm_render_minor 128\n");
            std::fs::write(dir.join("kfd").join(node).join("properties"), text).unwrap();
        }
    };
    for (gfx, simds) in [("100300", 160), ("110000", 192), ("110501", 80), ("120001", 128), ("90402", 456), ("90500", 256)] {
        amd(gfx, simds);
        assert_eq!(run(&person), "==> AMD graphics card: downloading Glyd 9.9.9 for it\nchoice=gpu", "{gfx}");
    }
    assert_eq!(run(&[]), "==> GPU: AMD graphics card: installing the compression program and Glyd's engine for this GPU.\nchoice=gpu");
    assert!(run(&[ada[0], ada[1], person[0]]).starts_with("==> NVIDIA GeForce RTX 4080 SUPER: downloading"), "one of NVIDIA's that answers is the one");
    // (none for it: an ARM computer, the two units inside a desktop Ryzen, a GPU before the RX 6000, and the processor's own node alone)
    assert_eq!(run(&[("FAKE_ARCH", "aarch64"), person[0]]), undriven);
    for (gfx, simds) in [("100306", 4), ("100100", 80), ("90008", 240), ("0", 0)] {
        amd(gfx, simds);
        assert_eq!(run(&person), undriven, "{gfx}");
    }
    // (a driver before R510: no compute capability; the GPU is taken at its word, and doctor says its age)
    let old = run(&[("FAKE_L", "1"), ("FAKE_Q2", "NVIDIA A10, 470.82.01")]);
    assert_eq!(old, "==> GPU: NVIDIA A10, driver 470.82.01: installing the compression program and Glyd's engine for this GPU.\nchoice=gpu");
    // (the override: each choice whatever was found; GLYD_CPU_ENGINE=1 where no GPU answers is --engine=cpu, and does not override a GPU)
    let cpu = run(&[ada[0], ada[1], ("GLYD_ENGINE", "cpu")]);
    assert!(
        cpu.starts_with("==> GPU: NVIDIA GeForce RTX 4080 SUPER, driver 580.95.05, compute capability 8.9; --engine=cpu:") && cpu.ends_with("choice=cpu"),
        "{cpu}"
    );
    let gpu = run(&[("GLYD_ENGINE", "gpu")]);
    assert!(gpu.starts_with("==> GPU: none answered here (nvidia-smi); --engine=gpu:") && gpu.ends_with("choice=gpu"), "{gpu}");
    assert!(run(&[ada[0], ada[1], ("GLYD_ENGINE", "none")]).ends_with("--engine=none: installing the compression program alone.\nchoice=none"));
    assert!(run(&[("GLYD_CPU_ENGINE", "1")]).ends_with("choice=cpu"));
    assert!(run(&[ada[0], ada[1], ("GLYD_CPU_ENGINE", "1")]).ends_with("choice=gpu"));
    assert_eq!(run(&[("GLYD_ENGINE", "rocm")]), "die: --engine=rocm: one of gpu, cpu or none.");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The sum that a release holds Glyd Code's page to (code/page.sh) is of the files in the packed page: the same whoever packed it and in what order, and another one where a file is
/// more or less, has another name or another byte. What is no plain file is refused.
#[cfg(unix)]
#[test]
fn the_sum_of_glyd_codes_page_is_of_the_files_in_it() {
    let at = std::env::temp_dir().join(format!("glyd-page-sum-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&at);
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("code/page.sh");
    // (`made`: what is done with the folder before it is packed; `pack`: tar's own words)
    let of = |name: &str, pack: &[&str], made: &dyn Fn(&std::path::Path)| {
        let page = at.join(name);
        std::fs::create_dir_all(page.join("web/plugins")).unwrap();
        for (file, text) in [("licences.json", "[]"), ("web/app.js", "one"), ("web/index.html", "two"), ("web/plugins/glyd.txt", "three")] {
            std::fs::write(page.join(file), text).unwrap();
        }
        made(&page);
        let packed = at.join(format!("{name}.tar.gz"));
        assert!(std::process::Command::new("tar").arg("-czf").arg(&packed).arg("-C").arg(&page).args(pack).status().unwrap().success());
        let out = std::process::Command::new("bash").arg(&script).arg("of").arg(&packed).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(if out.status.success() { &out.stdout } else { &out.stderr }).trim().to_string())
    };
    let whole = ["licences.json", "web"];
    let (ok, sum) = of("page", &whole, &|_| {});
    assert!(ok && sum.len() == 64 && sum.bytes().all(|b| b.is_ascii_hexdigit()), "{sum}");
    // (another order, other times and rights: another archive of the same files)
    let again = of("again", &["web", "licences.json"], &|p| {
        std::fs::write(p.join("web/app.js"), "one").unwrap();
        std::fs::set_permissions(p.join("web/app.js"), std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    });
    assert_eq!(again, (true, sum.clone()));
    let others: [(&str, &dyn Fn(&std::path::Path)); 6] = [
        ("more", &|p| std::fs::write(p.join("web/more.js"), "").unwrap()),
        ("less", &|p| std::fs::remove_file(p.join("web/index.html")).unwrap()),
        ("name", &|p| std::fs::rename(p.join("web/app.js"), p.join("web/App.js.txt")).unwrap()),
        ("place", &|p| std::fs::rename(p.join("web/app.js"), p.join("web/plugins/app.js")).unwrap()),
        ("byte", &|p| std::fs::write(p.join("web/app.js"), "onf").unwrap()),
        ("swapped", &|p| {
            std::fs::write(p.join("web/app.js"), "two").unwrap();
            std::fs::write(p.join("web/index.html"), "one").unwrap();
        }),
    ];
    let mut all = vec![sum];
    for (name, made) in others {
        let (ok, sum) = of(name, &whole, made);
        assert!(ok && !all.contains(&sum), "{name}: {sum}");
        all.push(sum);
    }
    for (name, made) in [
        ("link", &(|p: &std::path::Path| std::os::unix::fs::symlink("app.js", p.join("web/link.js")).unwrap()) as &dyn Fn(&std::path::Path)),
        ("lines", &|p| std::fs::write(p.join("web/two\nlines.js"), "").unwrap()),
    ] {
        let (ok, why) = of(name, &whole, made);
        assert!(!ok && why.contains("no plain file"), "{name}: {why}");
    }
    let _ = std::fs::remove_dir_all(&at);
}
