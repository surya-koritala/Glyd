//! The menu as a value: made of the state, the same on every system, and each system's own code (ui/) only draws it.

use crate::state::{size, Model, Service, State};

/// What a click asks for (act.rs does it).
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// The service installed where it is not, else started.
    Start,
    Stop,
    Restart,
    /// The chat page in the browser, with this model chosen.
    Chat(Option<String>),
    Load(String),
    Unload(String),
    Pin(String, bool),
    Delete(String),
    Pull(String),
    /// The model whose name is on the clipboard.
    PullCopied,
    CancelPull(String),
    /// The model a request that names none gets.
    DefaultModel(Option<String>),
    KeepAlive(&'static str),
    /// Downloads over HTTP allowed, which this menu's are.
    AllowPull,
    ServiceAtLogin(bool),
    IconAtLogin(bool),
    OpenConfig,
    CheckUpdate,
    Update,
    Dismiss,
    Quit,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    /// A line that says something and does nothing.
    Text(String),
    /// A line to click; `checked` is a tick beside it where it has one.
    Click {
        text: String,
        checked: Option<bool>,
        action: Action,
    },
    Menu {
        text: String,
        items: Vec<Item>,
    },
    Line,
}

fn click(text: impl Into<String>, action: Action) -> Item {
    Item::Click { text: text.into(), checked: None, action }
}

fn tick(text: impl Into<String>, on: bool, action: Action) -> Item {
    Item::Click { text: text.into(), checked: Some(on), action }
}

fn menu(text: impl Into<String>, items: Vec<Item>) -> Item {
    Item::Menu { text: text.into(), items }
}

/// The idle times the settings offer, as `keep_alive` takes them, and in words.
const KEEP: [(&str, &str); 6] =
    [("0", "At once"), ("5m", "After 5 minutes"), ("30m", "After 30 minutes"), ("2h", "After 2 hours"), ("24h", "After a day"), ("never", "Never")];

/// The most letters of a line the service or `glyd` said.
const WIDE: usize = 110;

fn short(s: &str) -> String {
    let line = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= WIDE {
        return line;
    }
    line.chars().take(WIDE - 1).chain(['\u{2026}']).collect()
}

pub fn build(s: &State) -> Vec<Item> {
    let running = s.service == Service::Running;
    let mut m = vec![Item::Text(s.line())];
    for p in &s.pulls {
        let done = match p.total {
            0 => String::new(),
            t => format!(": {} of {} ({}%)", size(p.completed), size(t), p.completed.min(t) * 100 / t),
        };
        let text = format!("Downloading {}{done}", p.name);
        m.push(if p.ours { menu(text, vec![click("Stop this download", Action::CancelPull(p.name.clone()))]) } else { Item::Text(text) });
    }
    if let Some(n) = &s.note {
        m.push(menu(short(n), vec![click("Dismiss", Action::Dismiss)]));
    }
    if running && s.restart {
        m.push(match s.at_login {
            Some(_) => click("Restart the service to use the new settings", Action::Restart),
            None => Item::Text("The new settings are read when the service starts again".into()),
        });
    }
    m.push(Item::Line);
    if running {
        m.push(click("Open the chat page", Action::Chat(None)));
        m.push(Item::Line);
        m.push(models(s));
        m.push(downloads(s));
        if !s.models.is_empty() {
            m.push(deletes(s));
        }
        m.push(Item::Line);
    }
    match s.service {
        Service::NotInstalled => m.push(click("Install the service and start it", Action::Start)),
        Service::Stopped => m.push(click("Start the service", Action::Start)),
        Service::Running => {
            m.push(click("Stop the service", Action::Stop));
            // (one that is not installed was started by hand: there is nothing here that starts it again)
            if s.at_login.is_some() {
                m.push(click("Restart the service", Action::Restart));
            }
        }
        Service::NoGlyd => m.push(Item::Text("Install Glyd first: getglyd.com".into())),
        Service::KeyWanted => m.push(Item::Text("Start this program with GLYD_API_KEY set".into())),
        Service::Unknown | Service::Moving(_) | Service::PortTaken => {}
    }
    if s.service != Service::NoGlyd {
        m.push(settings(s));
        m.push(Item::Line);
        match &s.update {
            Some((said, true)) => m.push(menu(short(said), vec![click("Update now", Action::Update)])),
            Some((said, false)) => m.push(Item::Text(short(said))),
            None => {}
        }
        m.push(click("Look for an update", Action::CheckUpdate));
    }
    m.push(click("Quit this icon", Action::Quit));
    m
}

/// What a model is doing, beside its name.
fn doing(m: &Model) -> String {
    let mut words = Vec::new();
    match m.status.as_str() {
        "loaded" if m.in_flight > 0 => words.push("answering".to_string()),
        "loaded" => words.push("loaded".to_string()),
        "loading" => words.push("loading\u{2026}".to_string()),
        "sleeping" => words.push("asleep".to_string()),
        _ => {}
    }
    words.extend(m.gpu_bytes.map(|b| format!("{} of GPU memory", size(b))));
    if m.pinned {
        words.push("kept loaded".into());
    }
    words.extend(m.unload_in.map(|n| match n {
        1 => "unloads within a minute if idle".to_string(),
        2..=119 => format!("unloads in {n} minutes if idle"),
        _ => format!("unloads in {} hours if idle", (n + 30) / 60),
    }));
    if words.is_empty() {
        m.name.clone()
    } else {
        format!("{}  ({})", m.name, words.join(", "))
    }
}

fn models(s: &State) -> Item {
    if s.models.is_empty() {
        return menu("Models", vec![Item::Text("No model is downloaded yet".into())]);
    }
    let one = |m: &Model| {
        let name = || m.name.clone();
        let mut v = vec![click("Chat with it", Action::Chat(Some(name())))];
        match m.status.as_str() {
            "loaded" => v.push(click("Unload it", Action::Unload(name()))),
            "loading" => v.push(Item::Text("Loading\u{2026}".into())),
            _ => v.push(click("Load it", Action::Load(name()))),
        }
        v.push(tick("Keep it loaded", m.pinned, Action::Pin(name(), !m.pinned)));
        v.push(tick("Use it where a request names no model", m.default, Action::DefaultModel((!m.default).then(name))));
        menu(doing(m), v)
    };
    // (what is loaded first, then the rest in the service's order)
    let (up, rest): (Vec<&Model>, Vec<&Model>) = s.models.iter().partition(|m| m.status == "loaded" || m.status == "loading");
    let mut items: Vec<Item> = up.iter().map(|m| one(m)).collect();
    if !up.is_empty() && !rest.is_empty() {
        items.push(Item::Line);
    }
    items.extend(rest.iter().map(|m| one(m)));
    menu("Models", items)
}

/// The models by name, a click on one deletes its files: a menu of its own beside the downloads', which says what it does (there is no question after the click). Not
/// among what a model can do: a panel that opens its menus inside each other (GNOME's) has no height left for a fourth level on a small screen.
fn deletes(s: &State) -> Item {
    let one = |m: &Model| click(m.disk_bytes.map_or_else(|| m.name.clone(), |b| format!("{}  ({})", m.name, size(b))), Action::Delete(m.name.clone()));
    menu("Delete a model's files", s.models.iter().map(one).collect())
}

fn downloads(s: &State) -> Item {
    if !s.settings.allow_pull {
        return menu(
            "Download a model",
            vec![Item::Text("Downloads over the service's API are off".into()), click("Allow them for this account", Action::AllowPull)],
        );
    }
    let here = |n: &str| s.models.iter().any(|m| m.name == n || m.name.starts_with(&format!("{n}:"))) || s.pulls.iter().any(|p| p.name == n);
    let mut items = vec![click("The name on the clipboard (NAME, or ORG/NAME from Hugging Face)", Action::PullCopied), Item::Line];
    let mut families: Vec<&str> = s.names.iter().map(|n| n.family.as_str()).collect();
    families.dedup();
    for f in families {
        let sizes: Vec<_> = s.names.iter().filter(|n| n.family == f).collect();
        let one = |n: &crate::state::Name, text: String| match here(&n.full()) {
            true => Item::Text(format!("{text}  (here)")),
            false => click(text, Action::Pull(n.full())),
        };
        items.push(match sizes[..] {
            [n] => one(n, n.full()),
            _ => menu(f, sizes.iter().map(|n| one(n, n.full())).collect()),
        });
    }
    menu("Download a model", items)
}

fn settings(s: &State) -> Item {
    let mut keep: Vec<Item> = KEEP.iter().map(|&(v, words)| tick(words, s.settings.keep_alive == v, Action::KeepAlive(v))).collect();
    if !KEEP.iter().any(|(v, _)| *v == s.settings.keep_alive) && !s.settings.keep_alive.is_empty() {
        keep.insert(0, Item::Text(format!("Now: after {}", s.settings.keep_alive)));
    }
    let mut v = vec![menu("Unload an idle model", keep), Item::Line];
    if let Some(on) = s.at_login {
        v.push(tick("Start the service at login", on, Action::ServiceAtLogin(!on)));
    }
    v.push(tick("Show this icon at login", s.icon_at_login, Action::IconAtLogin(!s.icon_at_login)));
    v.extend([Item::Line, click("Open the config file", Action::OpenConfig)]);
    menu("Settings", v)
}

/// The menu as lines of text, a level's lines indented under it: what the tests read, and `glyd-tray --print`.
pub fn text(items: &[Item]) -> String {
    fn put(items: &[Item], deep: usize, out: &mut String) {
        for i in items {
            let pad = "  ".repeat(deep);
            match i {
                Item::Line => *out += &format!("{pad}---\n"),
                Item::Text(t) => *out += &format!("{pad}{t}\n"),
                Item::Click { text, checked, .. } => *out += &format!("{pad}{}{text}\n", checked.map_or("> ", |c| if c { "[x] " } else { "[ ] " })),
                Item::Menu { text, items } => {
                    *out += &format!("{pad}{text}:\n");
                    put(items, deep + 1, out);
                }
            }
        }
    }
    let mut out = String::new();
    put(items, 0, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{tests::running, Name, Settings};

    #[test]
    fn a_running_services_menu() {
        let mut s = running();
        s.settings = Settings { keep_alive: "5m".into(), allow_pull: true };
        s.names = ["a:3b", "d:2b", "d:9b"]
            .iter()
            .map(|n| n.split_once(':').unwrap())
            .map(|(f, z)| Name { family: f.into(), size: z.into(), default: false })
            .collect();
        *s.pull("org/x") = crate::state::Pull { name: "org/x".into(), completed: 1_000_000_000, total: 4_000_000_000, ours: true };
        s.at_login = Some(true);
        let want = "\
Glyd: running, 1 model loaded
Downloading org/x: 1.0 GB of 4.0 GB (25%):
  > Stop this download
---
> Open the chat page
---
Models:
  a:3b  (answering, 3.2 GB of GPU memory, kept loaded):
    > Chat with it
    > Unload it
    [x] Keep it loaded
    [x] Use it where a request names no model
  ---
  org/b:
    > Chat with it
    > Load it
    [ ] Keep it loaded
    [ ] Use it where a request names no model
  c:8b:linnet  (asleep):
    > Chat with it
    > Load it
    [ ] Keep it loaded
    [ ] Use it where a request names no model
Download a model:
  > The name on the clipboard (NAME, or ORG/NAME from Hugging Face)
  ---
  a:3b  (here)
  d:
    > d:2b
    > d:9b
Delete a model's files:
  > a:3b  (2.9 GB)
  > org/b
  > c:8b:linnet
---
> Stop the service
> Restart the service
Settings:
  Unload an idle model:
    [ ] At once
    [x] After 5 minutes
    [ ] After 30 minutes
    [ ] After 2 hours
    [ ] After a day
    [ ] Never
  ---
  [x] Start the service at login
  [ ] Show this icon at login
  ---
  > Open the config file
---
> Look for an update
> Quit this icon
";
        assert_eq!(text(&build(&s)), want);
    }

    #[test]
    fn a_model_that_idles_says_when_it_is_unloaded() {
        let mut m = running().models.remove(0);
        (m.pinned, m.in_flight, m.unload_in) = (false, 0, Some(28));
        assert_eq!(doing(&m), "a:3b  (loaded, 3.2 GB of GPU memory, unloads in 28 minutes if idle)");
        m.unload_in = Some(24 * 60);
        assert!(doing(&m).ends_with("unloads in 24 hours if idle)"));
        m.unload_in = Some(1);
        assert!(doing(&m).ends_with("unloads within a minute if idle)"));
    }

    /// Without the service there is nothing of its models to click, and the one thing that gets it back is.
    #[test]
    fn a_menu_without_the_service() {
        let shown = |service: Service| {
            let mut s = running();
            s.gone(service);
            text(&build(&s))
        };
        let m = shown(Service::Stopped);
        assert!(m.starts_with("Glyd: the service is stopped\n---\n> Start the service\nSettings:\n"), "{m}");
        assert!(!m.contains("Models") && !m.contains("chat page"), "{m}");
        assert!(shown(Service::NotInstalled).contains("> Install the service and start it\n"));
        assert!(!shown(Service::PortTaken).contains("the service\n>"));
        let none = shown(Service::NoGlyd);
        assert!(none.contains("getglyd.com") && !none.contains("Settings") && none.ends_with("> Quit this icon\n"), "{none}");
    }

    #[test]
    fn what_was_said_is_shown_until_it_is_dismissed_and_never_wider_than_a_menu() {
        let mut s = running();
        s.note = Some(format!("a line\nand another {}", "long ".repeat(60)));
        s.update = Some(("glyd update moves this install to 0.42.0".into(), true));
        s.restart = true;
        assert!(text(&build(&s)).contains("\nThe new settings are read when the service starts again\n"));
        assert!(!text(&build(&s)).contains("> Restart"));
        s.at_login = Some(false);
        let m = build(&s);
        let Item::Menu { text: note, items } = &m[1] else { panic!("{m:?}") };
        assert!(note.starts_with("a line and another long") && note.chars().count() == WIDE, "{note}");
        assert_eq!(items[..], [click("Dismiss", Action::Dismiss)]);
        let t = text(&m);
        assert!(t.contains("> Restart the service to use the new settings\n") && t.contains("0.42.0:\n  > Update now\n"), "{t}");
        // (downloads over the API are off until they are allowed)
        assert!(t.contains("Download a model:\n  Downloads over the service's API are off\n  > Allow them for this account\n"), "{t}");
    }
}
