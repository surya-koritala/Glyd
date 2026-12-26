//! Glyd's penguin and the name of Glyd Code, for the page. Our own file, not OpenCode's: the outline is docs/img/glyd-mark.svg in Glyd's repository.

use rune::{Direction, El, Icon, TextStyle, el, icon, row, text};

use crate::palette::Pal;

/// The outline is 873.4 by 1404: in the middle of a square of its height.
const HIGH: f32 = 1404.0;
const WIDE: f32 = 873.4;

pub static MARK: Icon = Icon {
    name: "glyd-mark",
    view: HIGH,
    body: r#"<g transform="translate(-58.3 -83.6)"><path fill-rule="evenodd" fill="currentColor" d="M 780.4 383.3 C 703.2 690.3 501.1 859.3 664.1 1187.1 C 733.2 1210 767.8 738.1 886.8 852.1 C 864.7 972.4 896 1127.3 905.6 1244.3 C 917.2 1383.8 685 1346.1 529.9 1476.9 C 764.5 1394.6 930.8 1400 1192 1434.7 C 991.2 1379.7 979.1 1314.8 982.4 1296.4 C 1113.8 554.6 789.6 468.7 814.3 386.7 C 833.5 322.7 927.8 265.1 1111 217.1 C 1084.6 186.6 1029.2 170.4 944.8 168.3 C 805.4 23.1 534.3 93 499.5 378 C 632.6 227.7 817.7 234.6 780.4 383.3 Z M 804 150.8 C 818.6 150.8 830.5 162.7 830.5 177.3 C 830.5 191.9 818.6 203.7 804 203.7 C 789.4 203.7 777.6 191.9 777.6 177.3 C 777.7 162.7 789.5 150.8 804 150.8 Z M 444.9 1240.9 C 336.4 1229.6 307.9 1120.9 359.7 914.7 C 378.9 1014 406.5 1101.8 442.3 1177.8 C 450.3 1206.3 451.2 1227.3 444.9 1240.9 Z"/></g>"#,
};

/// The penguin, `h` points high.
pub fn mark(p: &Pal, h: f32) -> El {
    let w = h * WIDE / HIGH;
    el().size(w, h).a11y_hidden().child(icon(&MARK, h).color(p.accent).absolute((w - h) / 2.0, 0.0))
}

/// The penguin with "glyd code" beside it, `h` points high.
pub fn wordmark(p: &Pal, h: f32) -> El {
    let letters = TextStyle::new(h * 0.6, 640.0).lh(h * 0.8).tracking(-h * 0.015);
    row()
        .key("glyd-wordmark")
        .role("img")
        .label("Glyd Code")
        .dir(Direction::Ltr)
        .h(h)
        .gap(h * 0.24)
        .center_y()
        .child(mark(p, h))
        .child(
            row()
                .gap(h * 0.16)
                .a11y_hidden()
                .child(text("glyd").font(letters).color(p.text).nowrap())
                .child(text("code").font(letters).color(p.accent).nowrap()),
        )
}
