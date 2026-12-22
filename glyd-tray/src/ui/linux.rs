//! Linux: a StatusNotifierItem with its menu, over the session's D-Bus (KDE, XFCE, Cinnamon, and GNOME with its AppIndicator extension, which Ubuntu has on).
//! The panel's own program (the watcher and its host) draws both from what is said here: `org.kde.StatusNotifierItem` is the icon and its words,
//! `com.canonical.dbusmenu` the menu, whose lines the panel asks for by number and tells the clicks of.

use crate::app::App;
use crate::menu::{Action, Item};
use crate::{icon, state::Mark};
use std::collections::{BTreeSet, HashMap};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use zbus::export::futures_core::Stream;
use zbus::object_server::SignalEmitter;
use zbus::{fdo, interface, Connection, MatchRule, MessageStream, ObjectPath, OwnedVariant, Variant};

const WATCHER: &str = "org.kde.StatusNotifierWatcher";
const ICON_AT: &str = "/StatusNotifierItem";
const MENU_AT: &str = "/MenuBar";

type Pixmap = (i32, i32, Vec<u8>);
type Props = HashMap<String, OwnedVariant>;
/// A line as the panel's protocol has it: its number, what it is, and the lines in it.
type Line = (i32, Props, Vec<OwnedVariant>);

/// The icon as it is drawn, in the sizes panels ask for: ARGB, the first byte the alpha.
fn pixmaps(mark: Mark) -> Vec<Pixmap> {
    [16, 22, 24, 32, 48, 64].map(|n| (n, n, icon::tile(n as usize, mark).iter().flat_map(|&[r, g, b, a]| [a, r, g, b]).collect())).into()
}

struct Icon(Arc<App>);

#[interface(name = "org.kde.StatusNotifierItem")]
impl Icon {
    #[zbus(property)]
    fn category(&self) -> &str {
        "ApplicationStatus"
    }

    #[zbus(property)]
    fn id(&self) -> &str {
        "glyd"
    }

    #[zbus(property)]
    fn title(&self) -> String {
        self.0.shown().1
    }

    #[zbus(property)]
    fn status(&self) -> &str {
        "Active"
    }

    #[zbus(property)]
    fn window_id(&self) -> i32 {
        0
    }

    #[zbus(property)]
    fn icon_theme_path(&self) -> &str {
        ""
    }

    #[zbus(property)]
    fn icon_name(&self) -> &str {
        ""
    }

    #[zbus(property)]
    fn icon_pixmap(&self) -> Vec<Pixmap> {
        pixmaps(self.0.shown().0)
    }

    #[zbus(property)]
    fn overlay_icon_name(&self) -> &str {
        ""
    }

    #[zbus(property)]
    fn overlay_icon_pixmap(&self) -> Vec<Pixmap> {
        vec![]
    }

    #[zbus(property)]
    fn attention_icon_name(&self) -> &str {
        ""
    }

    #[zbus(property)]
    fn attention_icon_pixmap(&self) -> Vec<Pixmap> {
        vec![]
    }

    #[zbus(property)]
    fn attention_movie_name(&self) -> &str {
        ""
    }

    #[zbus(property)]
    fn tool_tip(&self) -> (String, Vec<Pixmap>, String, String) {
        (String::new(), vec![], self.0.shown().1, String::new())
    }

    /// (a click of either button opens the menu)
    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        true
    }

    #[zbus(property)]
    fn menu(&self) -> ObjectPath<'static> {
        ObjectPath::from_static_str_unchecked(MENU_AT)
    }

    /// A panel that asks for this all the same is told there is none, and opens the menu.
    fn activate(&self, _x: i32, _y: i32) -> fdo::Result<()> {
        Err(fdo::Error::UnknownMethod("the icon is a menu".into()))
    }

    fn secondary_activate(&self, _x: i32, _y: i32) {}

    fn context_menu(&self, _x: i32, _y: i32) -> fdo::Result<()> {
        Err(fdo::Error::UnknownMethod("the panel draws the menu".into()))
    }

    fn scroll(&self, _delta: i32, _orientation: &str) {}

    #[zbus(signal)]
    async fn new_title(at: &SignalEmitter<'_>) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn new_icon(at: &SignalEmitter<'_>) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn new_tool_tip(at: &SignalEmitter<'_>) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn new_status(at: &SignalEmitter<'_>, status: &str) -> zbus::Result<()>;
}

/// A line of the menu with its number.
#[derive(Debug, Clone, PartialEq)]
struct Node {
    id: i32,
    item: Item,
    lines: Vec<Node>,
}

/// The menu as it was last told, and what each number there has been does: a number means one line for as long as this program runs, so that a click told while the
/// menu changes is never taken for another line's.
#[derive(Default)]
struct Told {
    last: i32,
    actions: HashMap<i32, Action>,
    lines: Vec<Node>,
    revision: u32,
    /// The revision the panel asked for last.
    asked: u32,
    /// What the panel is still to be told: that there are other lines, and which of those it has say something else.
    other: bool,
    words: BTreeSet<i32>,
}

/// Every line of a menu, those of its menus among them.
fn flat(lines: &[Node]) -> Vec<&Node> {
    lines.iter().flat_map(|n| std::iter::once(n).chain(flat(&n.lines))).collect()
}

/// What a line shows: its words, and its tick where it has one.
fn says(item: &Item) -> (&str, Option<bool>) {
    match item {
        Item::Line => ("", None),
        Item::Text(t) | Item::Menu { text: t, .. } => (t, None),
        Item::Click { text, checked, .. } => (text, *checked),
    }
}

/// What a line is, whatever its words say of the moment: what it does, or its words up to a model's state in brackets.
fn what(item: &Item) -> String {
    match item {
        Item::Line => "line".into(),
        Item::Text(_) => "words".into(),
        Item::Click { action, .. } => format!("{action:?}"),
        Item::Menu { text, .. } => format!("menu {}", text.split("  (").next().unwrap_or(text)),
    }
}

impl Told {
    /// The menu is `items` now. (The panel asks for the lines again where there are others, and for a line's words alone where only those changed.)
    fn change(&mut self, items: Vec<Item>) {
        let before = std::mem::take(&mut self.lines);
        self.lines = self.number(&before, items);
        let said: HashMap<i32, &Item> = flat(&before).into_iter().map(|n| (n.id, &n.item)).collect();
        let now = flat(&self.lines);
        if now.len() != said.len() || !now.iter().all(|n| said.contains_key(&n.id)) {
            self.revision += 1;
            self.other = true;
        }
        self.words.extend(now.iter().filter(|n| said.get(&n.id).is_some_and(|b| says(b) != says(&n.item))).map(|n| n.id));
    }

    /// The lines with their numbers: those of `before` where they are the same lines in the same places, with other words at most, and new ones for all of them where one
    /// came, went or moved (GNOME's extension puts a line that keeps its number and moves in the wrong place).
    fn number(&mut self, before: &[Node], items: Vec<Item>) -> Vec<Node> {
        let same = before.len() == items.len() && before.iter().zip(&items).all(|(b, i)| what(&b.item) == what(i));
        items
            .into_iter()
            .enumerate()
            .map(|(n, item)| {
                let was = before.get(n).filter(|_| same);
                let id = was.map_or_else(
                    || {
                        self.last += 1;
                        self.last
                    },
                    |b| b.id,
                );
                if let Item::Click { action, .. } = &item {
                    self.actions.insert(id, action.clone());
                }
                let lines = if let Item::Menu { items, .. } = &item { self.number(was.map_or(&[], |b| &b.lines), items.clone()) } else { vec![] };
                Node { id, item, lines }
            })
            .collect()
    }

    fn find(&self, id: i32) -> Option<&Node> {
        fn among(lines: &[Node], id: i32) -> Option<&Node> {
            lines.iter().find_map(|n| if n.id == id { Some(n) } else { among(&n.lines, id) })
        }
        among(&self.lines, id)
    }
}

/// What the panel is told of a line: those of `names` alone, where it names any.
fn props(item: &Item, names: &[String]) -> Props {
    // (an underline marks the next letter as a menu's shortcut, two of them one underline)
    let label = |t: &str| Variant::from(t.replace('_', "__"));
    let all: Vec<(&str, Variant)> = match item {
        Item::Line => vec![("type", "separator".into())],
        Item::Text(t) => vec![("label", label(t)), ("enabled", false.into())],
        Item::Click { text, checked: None, .. } => vec![("label", label(text))],
        Item::Click { text, checked: Some(on), .. } => {
            vec![("label", label(text)), ("toggle-type", "checkmark".into()), ("toggle-state", i32::from(*on).into())]
        }
        Item::Menu { text, .. } => vec![("label", label(text)), ("children-display", "submenu".into())],
    };
    all.into_iter()
        .filter(|(k, _)| names.is_empty() || names.iter().any(|n| n == k))
        .filter_map(|(k, v)| Some((k.to_string(), OwnedVariant::try_from(v).ok()?)))
        .collect()
}

/// What the panel is told of the menu itself, whose number is 0.
fn whole(names: &[String]) -> Props {
    let mut p = props(&Item::Menu { text: String::new(), items: vec![] }, names);
    p.remove("label");
    p
}

/// The lines as the panel's protocol nests them: each its number, what it is, and the lines in it, to `depth` (-1: all).
fn nested(lines: &[Node], depth: i32, names: &[String]) -> Vec<OwnedVariant> {
    if depth == 0 {
        return vec![];
    }
    lines
        .iter()
        .filter_map(|n| {
            let inner: Vec<Variant> = nested(&n.lines, depth - 1, names).into_iter().map(Variant::from).collect();
            OwnedVariant::try_from(Variant::from((n.id, props(&n.item, names), inner))).ok()
        })
        .collect()
}

#[derive(Clone)]
struct Menu {
    app: Arc<App>,
    told: Arc<Mutex<Told>>,
    quit: mpsc::Sender<()>,
}

impl Menu {
    fn told(&self) -> MutexGuard<'_, Told> {
        self.told.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The menu made of the state as it is now.
    fn make(&self) {
        let items = self.app.shown().2;
        self.told().change(items);
    }

    /// Whether the panel's copy of the menu is an older one than the state's now (a signal that came before the panel listened is one it never saw).
    fn old(&self) -> bool {
        self.make();
        let told = self.told();
        told.asked != told.revision
    }

    fn happened(&self, id: i32, event: &str) -> bool {
        let known = (0..=self.told().last).contains(&id);
        let action = if event == "clicked" { self.told().actions.get(&id).cloned() } else { None };
        match action {
            Some(Action::Quit) => {
                let _ = self.quit.send(());
            }
            Some(a) => self.app.act(a),
            None => {}
        }
        known
    }
}

fn no_line(id: i32) -> fdo::Error {
    fdo::Error::InvalidArgs(format!("the menu has no line {id}"))
}

#[interface(name = "com.canonical.dbusmenu")]
impl Menu {
    #[zbus(property)]
    fn version(&self) -> u32 {
        3
    }

    #[zbus(property)]
    fn text_direction(&self) -> &str {
        "ltr"
    }

    #[zbus(property)]
    fn status(&self) -> &str {
        "normal"
    }

    #[zbus(property)]
    fn icon_theme_path(&self) -> Vec<String> {
        vec![]
    }

    fn get_layout(&self, parent: i32, depth: i32, names: Vec<String>) -> fdo::Result<(u32, Line)> {
        let mut told = self.told();
        if parent == 0 {
            told.asked = told.revision;
            return Ok((told.revision, (0, whole(&[]), nested(&told.lines, depth, &names))));
        }
        let n = told.find(parent).ok_or_else(|| no_line(parent))?;
        Ok((told.revision, (n.id, props(&n.item, &names), nested(&n.lines, depth, &names))))
    }

    fn get_group_properties(&self, ids: Vec<i32>, names: Vec<String>) -> Vec<(i32, Props)> {
        let told = self.told();
        ids.into_iter().filter_map(|id| Some((id, if id == 0 { whole(&names) } else { props(&told.find(id)?.item, &names) }))).collect()
    }

    fn get_property(&self, id: i32, name: String) -> fdo::Result<OwnedVariant> {
        let told = self.told();
        let of = props(&told.find(id).ok_or_else(|| no_line(id))?.item, std::slice::from_ref(&name));
        of.into_values().next().ok_or_else(|| fdo::Error::InvalidArgs(format!("line {id} has no {name}")))
    }

    fn event(&self, id: i32, event: &str, _data: Variant<'_>, _at: u32) -> fdo::Result<()> {
        self.happened(id, event).then_some(()).ok_or_else(|| no_line(id))
    }

    fn event_group(&self, events: Vec<(i32, String, OwnedVariant, u32)>) -> Vec<i32> {
        events.into_iter().filter(|(id, event, ..)| !self.happened(*id, event)).map(|(id, ..)| id).collect()
    }

    /// The menu is about to be shown: whether it is to be asked for again.
    fn about_to_show(&self, _id: i32) -> bool {
        self.old()
    }

    fn about_to_show_group(&self, _ids: Vec<i32>) -> (Vec<i32>, Vec<i32>) {
        (if self.old() { vec![0] } else { vec![] }, vec![])
    }

    #[zbus(signal)]
    async fn layout_updated(at: &SignalEmitter<'_>, revision: u32, parent: i32) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn items_properties_updated(at: &SignalEmitter<'_>, updated: Vec<(i32, Props)>, removed: Vec<(i32, Vec<String>)>) -> zbus::Result<()>;
}

/// The icon made known to the desktop's watcher; an error where there is none, or none that shows it.
async fn register(bus: &Connection, name: &str) -> zbus::Result<()> {
    bus.call_method(Some(WATCHER), "/StatusNotifierWatcher", Some(WATCHER), "RegisterStatusNotifierItem", &(name,)).await?;
    Ok(())
}

async fn put_up(menu: &Menu) -> zbus::Result<(Connection, String)> {
    let name = format!("org.kde.StatusNotifierItem-{}-1", std::process::id());
    let bus = zbus::connection::Builder::session().serve_at(ICON_AT, Icon(menu.app.clone())).serve_at(MENU_AT, menu.clone()).name(name.clone()).build().await?;
    register(&bus, &name).await?;
    Ok((bus, name))
}

/// The panel's program comes and goes (a restart of the desktop's shell): the icon is made known to each. It returns when the session's bus is gone.
async fn stay(bus: &Connection, name: &str, known: impl Fn()) -> zbus::Result<()> {
    let rule = MatchRule::builder()
        .msg_type(zbus::message::Type::Signal)
        .sender("org.freedesktop.DBus")
        .interface("org.freedesktop.DBus")
        .member("NameOwnerChanged")
        .arg(0, WATCHER)
        .build()?;
    let mut changes = std::pin::pin!(MessageStream::for_match_rule(rule, bus, None).await?);
    while let Some(change) = std::future::poll_fn(|cx| changes.as_mut().poll_next(cx)).await {
        let (_, _, owner): (String, String, String) = change?.body().deserialize()?;
        if !owner.is_empty() {
            let _ = register(bus, name).await;
            known();
        }
    }
    Ok(())
}

/// The panel told what changed since it was told last: all of it where `last` is none.
async fn tell(bus: &Connection, menu: &Menu, last: &mut Option<(Mark, String)>) -> zbus::Result<()> {
    let (mark, line, _) = menu.app.shown();
    let at = SignalEmitter::new(bus, ICON_AT)?;
    if last.as_ref().is_none_or(|(m, _)| *m != mark) {
        Icon::new_icon(&at).await?;
    }
    if last.as_ref().is_none_or(|(_, l)| *l != line) {
        Icon::new_title(&at).await?;
        Icon::new_tool_tip(&at).await?;
    }
    let all = last.replace((mark, line)).is_none();
    menu.make();
    let (other, words) = {
        let mut told = menu.told();
        // (a panel may take no notice of a revision it knows)
        told.revision += u32::from(all);
        let other = std::mem::take(&mut told.other) || all;
        let words: Vec<(i32, Props)> = std::mem::take(&mut told.words).into_iter().filter_map(|id| Some((id, props(&told.find(id)?.item, &[])))).collect();
        (other.then_some(told.revision), words)
    };
    let at = SignalEmitter::new(bus, MENU_AT)?;
    if let Some(revision) = other {
        Menu::layout_updated(&at, revision, 0).await?;
    }
    if !words.is_empty() {
        Menu::items_properties_updated(&at, words, vec![]).await?;
    }
    Ok(())
}

pub fn run(app: Arc<App>) -> Result<(), String> {
    let (quit, quits) = mpsc::channel();
    let menu = Menu { app: app.clone(), told: Arc::default(), quit: quit.clone() };
    menu.make();
    let (bus, name) = zbus::block_on(put_up(&menu)).map_err(|e| {
        format!("this desktop shows no tray icons ({e}). GNOME needs its AppIndicator extension (Ubuntu has it); without a desktop there is glyd ps and glyd service")
    })?;
    // (the state changes on the app's threads, and the bus is told from this one: a change says only that there is one. A panel that was just met reads the icon and
    // the menu first and listens a moment later, so what changed between the two is told again: `true`, and all of it twice in the seconds after)
    let (changed, changes) = mpsc::channel();
    let met = changed.clone();
    app.on_change(move || {
        let _ = changed.send(false);
    });
    let to = bus.clone();
    std::thread::spawn(move || {
        let soon = || [Duration::from_secs(5), Duration::from_secs(1)].map(|t| Instant::now() + t).to_vec();
        let (mut last, mut again) = (None, soon());
        loop {
            let rest = again.last().map_or(Duration::MAX, |t| t.saturating_duration_since(Instant::now()));
            match changes.recv_timeout(rest) {
                Ok(met) => {
                    if met || changes.try_iter().any(|m| m) {
                        again = soon();
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    again.pop();
                    last = None;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            let _ = zbus::block_on(tell(&to, &menu, &mut last));
        }
    });
    std::thread::spawn(move || {
        let known = || {
            let _ = met.send(true);
        };
        let _ = zbus::block_on(stay(&bus, &name, known));
        // (the session ended)
        let _ = quit.send(());
    });
    app.follow();
    let _ = quits.recv();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn click(text: &str, action: Action) -> Item {
        Item::Click { text: text.into(), checked: None, action }
    }

    fn model(name: &str, state: &str) -> Item {
        Item::Menu {
            text: format!("{name}{state}"),
            items: vec![click("Load it", Action::Load(name.into())), Item::Line, click("Delete its files", Action::Delete(name.into()))],
        }
    }

    #[test]
    fn a_number_is_one_lines_for_good() {
        let mut t = Told::default();
        t.change(vec![model("a", ""), model("b", ""), Item::Line, click("Quit", Action::Quit)]);
        let before = t.lines.clone();
        t.change(vec![model("a", ""), model("b", ""), Item::Line, click("Quit", Action::Quit)]);
        assert_eq!((t.revision, std::mem::take(&mut t.other), t.words.len()), (1, true, 0));
        let ids = |lines: &[Node]| lines.iter().flat_map(|n| std::iter::once(n.id).chain(n.lines.iter().map(|m| m.id))).collect::<Vec<_>>();
        // (b is being loaded: the same lines with other words)
        t.change(vec![model("a", ""), model("b", "  (loading…)"), Item::Line, click("Quit", Action::Quit)]);
        assert_eq!((t.revision, t.other, ids(&t.lines)), (1, false, ids(&before)));
        assert_eq!(t.words, BTreeSet::from([before[1].id]));
        // (a is gone: every line is a new one, and a click that was on its way is still a's)
        t.change(vec![model("b", ""), Item::Line, click("Quit", Action::Quit)]);
        assert!(t.revision == 2 && t.other && ids(&t.lines).iter().all(|n| !ids(&before).contains(n)), "{:?}", t.lines);
        assert_eq!(t.actions[&before[0].lines[2].id], Action::Delete("a".into()));
        assert!(t.find(before[0].id).is_none() && t.find(t.lines[0].lines[0].id).is_some());
    }

    #[test]
    fn the_layout_nests_as_deep_as_it_is_asked_for() {
        let mut t = Told::default();
        t.change(vec![model("org/a_b", ""), Item::Text("nothing to do".into())]);
        assert!(nested(&t.lines, 0, &[]).is_empty());
        let whole = format!("{:?}", nested(&t.lines, -1, &[]));
        assert!(whole.contains("org/a__b") && whole.contains("Load it") && whole.contains("separator") && whole.contains("submenu"), "{whole}");
        let top = format!("{:?}", nested(&t.lines, 1, &["label".into()]));
        assert!(top.contains("org/a__b") && !top.contains("Load it") && !top.contains("submenu"), "{top}");
    }
}
