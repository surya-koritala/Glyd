//! macOS: an item of the menu bar (NSStatusItem) with its menu, and no icon in the Dock.

use crate::app::App;
use crate::icon;
use crate::menu::{Action, Item};
use crate::state::Mark;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{define_class, msg_send, sel, AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSBitmapImageRep, NSControlStateValueOff, NSControlStateValueOn, NSDeviceRGBColorSpace, NSImage, NSMenu,
    NSMenuDelegate, NSMenuItem, NSStatusBar, NSStatusItem, NSVariableStatusItemLength,
};
use objc2_foundation::{NSObject, NSObjectProtocol, NSSize, NSString};
use std::cell::{Cell, OnceCell, RefCell};
use std::sync::Arc;

/// The height of the image in the menu bar, in points.
const TALL: usize = 18;

struct Held {
    app: Arc<App>,
    item: OnceCell<Retained<NSStatusItem>>,
    /// What each line of the menu that is open does, by the line's tag.
    actions: RefCell<Vec<Action>>,
    mark: Cell<Option<Mark>>,
}

define_class!(
    // SAFETY: NSObject has no rules for a subclass of it, and Target has no Drop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Held]
    struct Target;

    // SAFETY: NSObjectProtocol has no rules of its own.
    unsafe impl NSObjectProtocol for Target {}

    // SAFETY: the method has the protocol's own signature.
    unsafe impl NSMenuDelegate for Target {
        /// The menu is about to be shown: made again of the state as it is now.
        #[unsafe(method(menuNeedsUpdate:))]
        fn needs_update(&self, menu: &NSMenu) {
            self.fill(menu);
        }
    }

    impl Target {
        #[unsafe(method(pick:))]
        fn pick(&self, sender: &NSMenuItem) {
            let action = usize::try_from(sender.tag()).ok().and_then(|n| self.ivars().actions.borrow().get(n).cloned());
            match action {
                Some(Action::Quit) => NSApplication::sharedApplication(self.mtm()).terminate(None),
                Some(a) => self.ivars().app.act(a),
                None => {}
            }
        }
    }
);

impl Target {
    fn new(app: Arc<App>, mtm: MainThreadMarker) -> Retained<Target> {
        let this = Target::alloc(mtm).set_ivars(Held { app, item: OnceCell::new(), actions: RefCell::default(), mark: Cell::new(None) });
        // SAFETY: NSObject's init takes nothing and returns the object.
        unsafe { msg_send![super(this), init] }
    }

    fn fill(&self, menu: &NSMenu) {
        let (_, _, items) = self.ivars().app.shown();
        menu.removeAllItems();
        self.ivars().actions.borrow_mut().clear();
        self.put(menu, &items);
    }

    fn put(&self, menu: &NSMenu, items: &[Item]) {
        let mtm = self.mtm();
        for i in items {
            let line = match i {
                Item::Line => NSMenuItem::separatorItem(mtm),
                Item::Text(t) | Item::Click { text: t, .. } | Item::Menu { text: t, .. } => {
                    let line = NSMenuItem::new(mtm);
                    line.setTitle(&NSString::from_str(t));
                    line
                }
            };
            match i {
                Item::Text(_) => line.setEnabled(false),
                Item::Click { checked, action, .. } => {
                    let mut actions = self.ivars().actions.borrow_mut();
                    line.setTag(actions.len() as isize);
                    actions.push(action.clone());
                    let me: &AnyObject = self.as_ref();
                    // SAFETY: `pick:` is a method of Target that takes the menu's item, and Target lives as long as the program (run holds it).
                    unsafe {
                        line.setTarget(Some(me));
                        line.setAction(Some(sel!(pick:)));
                    }
                    line.setState(if *checked == Some(true) { NSControlStateValueOn } else { NSControlStateValueOff });
                }
                Item::Menu { items, .. } => {
                    let inner = NSMenu::new(mtm);
                    inner.setAutoenablesItems(false);
                    self.put(&inner, items);
                    line.setSubmenu(Some(&inner));
                }
                Item::Line => {}
            }
            menu.addItem(&line);
        }
    }

    /// The icon and its words, where they are not what is shown already.
    fn draw(&self) {
        let held = self.ivars();
        let (mark, line, _) = held.app.shown();
        let Some(button) = held.item.get().and_then(|i| i.button(self.mtm())) else { return };
        let line = NSString::from_str(&line);
        button.setToolTip(Some(&line));
        if held.mark.replace(Some(mark)) != Some(mark) {
            if let Some(image) = image(mark) {
                image.setAccessibilityDescription(Some(&NSString::from_str("Glyd")));
                button.setImage(Some(&image));
            } else {
                button.setTitle(&NSString::from_str("Glyd"));
            }
        }
    }
}

/// The mark as a template, for a screen of one pixel a point and one of two.
fn image(mark: Mark) -> Option<Retained<NSImage>> {
    let points = NSSize::new(TALL as f64, TALL as f64);
    let image = NSImage::initWithSize(NSImage::alloc(), points);
    for n in [TALL, 2 * TALL] {
        // SAFETY: no planes are given, so the representation makes its own of the size these numbers give: n rows of 4n bytes, four samples of 8 bits each.
        let rep = unsafe {
            NSBitmapImageRep::initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel(
                NSBitmapImageRep::alloc(), std::ptr::null_mut(), n as isize, n as isize, 8, 4, true, false, NSDeviceRGBColorSpace, 4 * n as isize, 32,
            )
        }?;
        let data = rep.bitmapData();
        if data.is_null() {
            return None;
        }
        // SAFETY: the representation's one plane is n rows of 4n bytes (above), written here alone before anything draws it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 4 * n * n) };
        for (p, a) in bytes.chunks_exact_mut(4).zip(icon::template(n, mark)) {
            p.copy_from_slice(&[0, 0, 0, a]);
        }
        rep.setSize(points);
        image.addRepresentation(&rep);
    }
    image.setTemplate(true);
    Some(image)
}

pub fn run(app: Arc<App>) -> Result<(), String> {
    let mtm = MainThreadMarker::new().ok_or("not the main thread")?;
    let ns = NSApplication::sharedApplication(mtm);
    ns.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    let _held = put_up(app, mtm);
    ns.run();
    Ok(())
}

/// The item in the menu bar and its menu, which follow the service from here on.
fn put_up(app: Arc<App>, mtm: MainThreadMarker) -> (Retained<Target>, Retained<NSMenu>) {
    let target = Target::new(app.clone(), mtm);
    let item = NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
    let menu = NSMenu::new(mtm);
    menu.setAutoenablesItems(false);
    menu.setDelegate(Some(ProtocolObject::from_ref(&*target)));
    item.setMenu(Some(&menu));
    let _ = target.ivars().item.set(item);
    target.draw();
    // (AppKit is the main thread's: a change on another thread asks it to draw)
    let shown = Arc::new(dispatch2::MainThreadBound::new(target.clone(), mtm));
    app.on_change(move || {
        let shown = shown.clone();
        dispatch2::DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                shown.get(mtm).draw();
            }
        });
    });
    app.follow();
    (target, menu)
}

/// `glyd-tray --try MODEL` of a debug build (a test's thread is never the main one, which AppKit's is): the real item of the menu bar over a service that runs
/// (this account's, or that of the HOME and GLYD_SERVICE_PORT given). Its lines are picked through AppKit as a click picks them, and what each does is seen in the
/// menu after it. MODEL is a downloaded one.
#[cfg(debug_assertions)]
pub mod check {
    use super::*;
    use objc2::Message;
    use objc2_foundation::{NSDate, NSRunLoop};

    /// The menu as a person opens it, with the lines on the way to `path` followed: the last one's menu and its place there.
    fn line(menu: &NSMenu, path: &[&str]) -> Option<(Retained<NSMenu>, isize)> {
        menu.delegate().unwrap().menuNeedsUpdate(menu);
        let mut at = menu.retain();
        for (n, want) in path.iter().enumerate() {
            let i = (0..at.numberOfItems()).find(|i| at.itemAtIndex(*i).is_some_and(|l| l.title().to_string().starts_with(want)))?;
            if n + 1 == path.len() {
                return Some((at, i));
            }
            let inner = at.itemAtIndex(i)?.submenu()?;
            at = inner;
        }
        None
    }

    fn until(what: &str, mut f: impl FnMut() -> bool) {
        let from = std::time::Instant::now();
        while !f() {
            assert!(from.elapsed().as_secs() < 120, "{what}: not in two minutes");
            NSRunLoop::currentRunLoop().runUntilDate(&NSDate::dateWithTimeIntervalSinceNow(0.05));
        }
        println!("{what}: after {:.1} s", from.elapsed().as_secs_f32());
    }

    pub fn run(model: &str) {
        let mtm = MainThreadMarker::new().expect("the main thread");
        NSApplication::sharedApplication(mtm).setActivationPolicy(NSApplicationActivationPolicy::Accessory);
        let (target, menu) = put_up(App::new(), mtm);
        let item = target.ivars().item.get().unwrap();
        assert!(item.isVisible() && item.button(mtm).unwrap().image().is_some());
        let has = |path: &[&str]| line(&menu, path).is_some();
        let checked = |path: &[&str]| line(&menu, path).is_some_and(|(m, i)| m.itemAtIndex(i).unwrap().state() == NSControlStateValueOn);
        let click = |path: &[&str]| {
            let (m, i) = line(&menu, path).unwrap_or_else(|| panic!("no line {path:?}"));
            m.performActionForItemAtIndex(i);
        };
        until("the service answers", || has(&["Glyd: running"]));
        let m = |l: &'static str| ["Models", model, l];
        if has(&m("Unload it")) {
            click(&m("Unload it"));
        }
        until("nothing loaded", || has(&["Glyd: running, no model loaded"]) && has(&m("Load it")));
        click(&m("Load it"));
        until("loaded", || has(&["Glyd: running, 1 model loaded"]) && has(&m("Unload it")));
        assert_eq!(target.ivars().app.shown().0, Mark::Loaded);
        click(&m("Keep it loaded"));
        until("kept loaded", || checked(&m("Keep it loaded")));
        click(&m("Keep it loaded"));
        until("kept no longer", || !checked(&m("Keep it loaded")));
        click(&m("Unload it"));
        until("unloaded", || has(&["Glyd: running, no model loaded"]));
        until("the icon says so", || target.ivars().mark.get() == Some(Mark::Up));
        let half = ["Settings", "Unload an idle model", "After 30 minutes"];
        click(&half);
        until("a setting in the config file", || checked(&half));
    }
}
