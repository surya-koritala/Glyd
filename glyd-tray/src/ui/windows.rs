//! Windows: an icon of the notification area (Shell_NotifyIconW) with its menu, owned by a window that is never shown.

use crate::app::App;
use crate::icon;
use crate::menu::{Action, Item};
use crate::state::Mark;
use std::ptr::{null, null_mut};
use std::sync::{Arc, OnceLock};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{CreateBitmap, CreateDIBSection, DeleteObject, GetDC, ReleaseDC, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows_sys::Win32::UI::Shell::{Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_SHOWTIP, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu, DispatchMessageW, GetCursorPos, GetMessageW,
    GetSystemMetrics, PostMessageW, PostQuitMessage, RegisterClassW, RegisterWindowMessageW, SetForegroundWindow, TrackPopupMenu, HICON, HMENU, ICONINFO,
    MF_CHECKED, MF_GRAYED, MF_POPUP, MF_SEPARATOR, MF_STRING, MSG, SM_CXSMICON, TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, WM_APP, WM_LBUTTONUP, WM_NULL,
    WM_RBUTTONUP, WNDCLASSW,
};

/// The icon's own message (a click on it), and the app's (its state changed).
const CLICKED: u32 = WM_APP + 1;
const CHANGED: u32 = WM_APP + 2;

/// What the window's procedure needs: the app, and the message Explorer sends every window when its taskbar is made again.
static APP: OnceLock<(Arc<App>, u32)> = OnceLock::new();

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// The mark as an icon of `n` pixels a side; the caller destroys it.
fn hicon(n: i32, mark: Mark) -> HICON {
    // SAFETY: the header describes `n` rows of `n` pixels of 32 bits, top row first, and `bits` is written within them alone, where the section was made; both
    // bitmaps are copied by CreateIconIndirect and deleted here.
    unsafe {
        let mut info: BITMAPINFO = std::mem::zeroed();
        info.bmiHeader = BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: n,
            biHeight: -n,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            ..std::mem::zeroed()
        };
        let dc = GetDC(null_mut());
        let mut bits: *mut core::ffi::c_void = null_mut();
        let colour = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        ReleaseDC(null_mut(), dc);
        if colour.is_null() || bits.is_null() {
            return null_mut();
        }
        let out = std::slice::from_raw_parts_mut(bits.cast::<[u8; 4]>(), (n * n) as usize);
        for (p, [r, g, b, a]) in out.iter_mut().zip(icon::tile(n as usize, mark)) {
            *p = [b, g, r, a];
        }
        // (an icon with alpha still wants a mask: all of it opaque; a row of one bit a pixel, in whole 16-bit words)
        let blank = vec![0u8; (n as usize).div_ceil(16) * 2 * n as usize];
        let mask = CreateBitmap(n, n, 1, 1, blank.as_ptr().cast());
        let i = CreateIconIndirect(&ICONINFO { fIcon: 1, xHotspot: 0, yHotspot: 0, hbmMask: mask, hbmColor: colour });
        DeleteObject(mask);
        DeleteObject(colour);
        i
    }
}

/// The icon added, changed or removed (`how`), as the app's state is now.
fn notify(window: HWND, how: u32) -> bool {
    let Some((app, _)) = APP.get() else { return false };
    let (mark, line, _) = app.shown();
    // SAFETY: the structure is zeroed and then filled; its tip is cut to the array and ends in a zero; the icon it names lives until the call is over (the shell
    // keeps a copy of its own).
    unsafe {
        let mut d: NOTIFYICONDATAW = std::mem::zeroed();
        d.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
        d.hWnd = window;
        d.uID = 1;
        d.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP;
        d.uCallbackMessage = CLICKED;
        d.hIcon = hicon(GetSystemMetrics(SM_CXSMICON).max(16), mark);
        let last = d.szTip.len() - 1;
        for (to, from) in d.szTip[..last].iter_mut().zip(line.encode_utf16()) {
            *to = from;
        }
        let done = Shell_NotifyIconW(how, &d) != 0;
        if !d.hIcon.is_null() {
            DestroyIcon(d.hIcon);
        }
        done
    }
}

/// The menu's items put into `menu`, each click's number its place in `actions`, counted from 1.
fn put(menu: HMENU, items: &[Item], actions: &mut Vec<Action>) {
    // (an ampersand marks the next letter as a shortcut, two of them one ampersand)
    let label = |t: &str| wide(&t.replace('&', "&&"));
    for i in items {
        // SAFETY: `menu` is a menu this thread made; each text ends in a zero and is copied by the call.
        unsafe {
            match i {
                Item::Line => AppendMenuW(menu, MF_SEPARATOR, 0, null()),
                Item::Text(t) => AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, label(t).as_ptr()),
                Item::Click { text, checked, action } => {
                    actions.push(action.clone());
                    AppendMenuW(menu, MF_STRING | if *checked == Some(true) { MF_CHECKED } else { 0 }, actions.len(), label(text).as_ptr())
                }
                Item::Menu { text, items } => {
                    let inner = CreatePopupMenu();
                    put(inner, items, actions);
                    AppendMenuW(menu, MF_POPUP, inner as usize, label(text).as_ptr())
                }
            };
        }
    }
}

/// The menu at the pointer, and what was picked of it.
fn pick(window: HWND) -> Option<Action> {
    let (_, _, items) = APP.get()?.0.shown();
    let mut actions = Vec::new();
    // SAFETY: the menu is made, shown and destroyed on this thread, with the menus inside it; `at` is written by GetCursorPos.
    let n = unsafe {
        let menu = CreatePopupMenu();
        put(menu, &items, &mut actions);
        let mut at = POINT { x: 0, y: 0 };
        GetCursorPos(&mut at);
        // (the window in front, or a click elsewhere does not close the menu; the empty message after it lets the next click open it: TrackPopupMenu's remarks)
        SetForegroundWindow(window);
        let n = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, at.x, at.y, 0, window, null());
        PostMessageW(window, WM_NULL, 0, 0);
        DestroyMenu(menu);
        n
    };
    actions.get((n as usize).checked_sub(1)?).cloned()
}

unsafe extern "system" fn procedure(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match message {
        CLICKED if matches!(l as u32 & 0xffff, WM_LBUTTONUP | WM_RBUTTONUP) => match pick(window) {
            Some(Action::Quit) => {
                notify(window, NIM_DELETE);
                // SAFETY: it only asks this thread's message loop to end.
                unsafe { PostQuitMessage(0) };
            }
            Some(a) => {
                if let Some((app, _)) = APP.get() {
                    app.act(a);
                }
            }
            None => {}
        },
        CHANGED => {
            notify(window, NIM_MODIFY);
        }
        m if APP.get().is_some_and(|(_, made)| *made == m) => {
            notify(window, NIM_ADD);
        }
        // SAFETY: the message is passed on as it came.
        _ => return unsafe { DefWindowProcW(window, message, w, l) },
    }
    0
}

pub fn run(app: Arc<App>) -> Result<(), String> {
    let class = wide("GlydTray");
    // SAFETY: the class's name and procedure live as long as the program; the window is this thread's, and so is its message loop.
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let _ = APP.set((app.clone(), RegisterWindowMessageW(wide("TaskbarCreated").as_ptr())));
        let module = GetModuleHandleW(null());
        let c = WNDCLASSW { lpfnWndProc: Some(procedure), hInstance: module, lpszClassName: class.as_ptr(), ..std::mem::zeroed() };
        RegisterClassW(&c);
        // (a window of the desktop and not a message-only one: those are not sent TaskbarCreated)
        let window = CreateWindowExW(0, class.as_ptr(), wide("Glyd").as_ptr(), 0, 0, 0, 0, 0, null_mut(), null_mut(), module, null());
        if window.is_null() {
            return Err(format!("the icon's window could not be made: {}", std::io::Error::last_os_error()));
        }
        // (at a logon the taskbar may not be there yet: it says so when it is, and the icon is added then)
        notify(window, NIM_ADD);
        let to = window as usize;
        app.on_change(move || {
            // (a message with no pointer in it, posted to a window that lives as long as the program)
            PostMessageW(to as HWND, CHANGED, 0, 0);
        });
        app.follow();
        let mut m: MSG = std::mem::zeroed();
        while GetMessageW(&mut m, null_mut(), 0, 0) > 0 {
            DispatchMessageW(&m);
        }
    }
    Ok(())
}
