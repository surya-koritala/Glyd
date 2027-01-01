// Settings > Glyd > Health: how this computer stands, as Glyd says it (service/health.rs in its code): a line for all of it, what a person should look at, each with its
// one button, and what is fine folded; then the version, start at login and the records. The words are Glyd's own; a mend is asked about with what it will do, and the
// person's yes carries back what was shown.

const ui = require("@opencode/ui");

/** Seconds between two looks at something that is at work. */
const LOOK = 0.5;
const LINE = { size: 12, lineHeight: 18, color: "text-muted", wrap: true, mono: true };

// `ask`: asks Glyd (`{said}` or `{trouble}`). `changed`: fires where there is something else to draw. `plain`: a model's name in plain words.
exports.part = (ctx, ask, changed, plain) => {
    const I18n = ctx.GetService("I18n");
    const Dialog = ctx.GetService("Dialog");
    const Toast = ctx.GetService("Toast");
    let now = null;
    let trouble = "";
    let looking = false;
    let ended = false;
    // (the row whose button this page was asked by, and Glyd's words of that mend)
    let busy = "";
    let doing = "";
    // (what is folded out)
    let fine = false;
    let cut = false;
    let records = null;
    ctx.Disposing.Connect(() => {
        ended = true;
    });

    // Looks how things stand until nothing is at work any more. `begin`: Glyd looks anew.
    async function look(begin) {
        if (looking) {
            return;
        }
        looking = true;
        let answer = await ask("health", begin ? { begin: true } : {});
        while (!ended) {
            [now, trouble] = answer.trouble ? [null, answer.trouble] : [answer.said, ""];
            changed.Fire();
            if (now == null || (!now.running && now.mending == null)) {
                break;
            }
            await task.wait(LOOK);
            answer = await ask("health", {});
        }
        looking = false;
        changed.Fire();
    }

    // `at`: the row that it is asked from, where that is not the mend's own.
    async function mend(title, name, about, at) {
        if (busy !== "") {
            return;
        }
        busy = at || name;
        doing = "";
        changed.Fire();
        const state = await asked(title, name, about || {});
        busy = "";
        changed.Fire();
        if (state == null || ended) {
            return;
        }
        // (that Glyd Code has to be opened again is to be read, not to fly by)
        if (state.done && name !== "install") {
            Toast.Success(title, state.words.join(" "));
        } else {
            await Dialog.AlertAsync({ title, body: state.words.join("\n\n") });
        }
        await look(true);
    }

    // What came of the mend; null where the person said no, or something stood in the way and was said.
    async function asked(title, name, about) {
        const take = async (input) => {
            const answer = await ask("mend", input);
            if (answer.trouble) {
                await Dialog.AlertAsync({ title, body: answer.trouble });
            }
            return answer.trouble ? null : answer.said;
        };
        let state = await take(Object.assign({}, about, { mend: name }));
        let again = false;
        while (state != null && state.ask) {
            const body = (again ? [I18n.T("health.changed")] : []).concat(state.words).join("\n\n");
            if (!(await Dialog.ConfirmAsync({ title, body, confirmLabel: state.label, cancelLabel: I18n.T("settings.no") }))) {
                return null;
            }
            again = true;
            state = await take(Object.assign({}, about, { mend: name, yes: state.shown }));
        }
        while (state != null && state.running && !ended) {
            doing = state.words[0];
            changed.Fire();
            await task.wait(LOOK);
            state = await take({});
        }
        return state;
    }

    async function show() {
        const answer = await ask("logs", {});
        records = answer.trouble ? { files: [], trouble: answer.trouble } : answer.said;
        changed.Fire();
    }

    const button = (key, text, title, press, more) => ui.button(Object.assign({ key, text, label: `${title}: ${text}`, variant: "neutral", size: "small", disabled: busy !== "", onPress: () => task.spawn(press) }, more));
    const row = (key, title, words, control) => ui.settingsRow({ key: `health-${key}`, id: `glyd-health-${key}`, title, description: words || undefined }, control);
    // (a mend at work stands where its button was)
    const working = (key) => ui.row({ key: `${key}-busy`, gap: 8, align: "center" }, [ui.loader({ size: 14 }), ui.text(doing || I18n.T("health.moment"), { size: 12, color: "text-muted" })]);

    // The downloads that were cut off, a row each.
    function downloads(title) {
        const free = now.downloads.filter((one) => one.free);
        const rows = now.downloads.map((one, at) => {
            const name = plain({ id: one.model });
            const controls = [];
            if (busy === one.file) {
                controls.push(working(`cut-${at}`));
            } else {
                if (one.resume) {
                    controls.push(button(`cut-${at}-on`, I18n.T("more.again"), name, () => mend(name, "resume", { file: one.file }, one.file)));
                }
                if (one.free) {
                    controls.push(button(`cut-${at}-away`, I18n.T("health.away"), name, () => mend(name, "downloads", { files: [one.file] }, one.file)));
                }
            }
            return row(`cut-${at}`, name, [name === one.model ? "" : one.model, one.words].filter(Boolean).join(" \u00b7 "), ui.row({ key: `cut-${at}-do`, gap: 8 }, controls));
        });
        if (free.length > 1) {
            rows.push(row("cut-all", I18n.T("health.all"), "", button("cut-all", I18n.T("health.away"), I18n.T("health.all"), () => mend(title, "downloads", { files: free.map((one) => one.file) }))));
        }
        return rows;
    }

    // One thing to look at: what is wrong, and its button; where Glyd has none, what the person can do.
    function wrong(one) {
        const words = [one.words, one.todo].filter(Boolean).join(" ");
        if (one.mend === "downloads") {
            const toggle = () => {
                cut = !cut;
                changed.Fire();
            };
            const open = button(`${one.id}-do`, cut ? I18n.T("settings.hide") : one.label, one.title, toggle, { disabled: false });
            return [row(one.id, one.title, words, open)].concat(cut ? downloads(one.title) : []);
        }
        if (one.mend == null) {
            // (what doctor says of it, for those who know)
            const more = () => Dialog.AlertAsync({ title: one.title, body: one.detail });
            return [row(one.id, one.title, words, one.detail ? button(`${one.id}-more`, I18n.T("health.details"), one.title, more, { variant: "ghost", disabled: false }) : null)];
        }
        return [row(one.id, one.title, words, busy === one.mend ? working(one.id) : button(`${one.id}-do`, one.label, one.title, () => mend(one.title, one.mend)))];
    }

    function log() {
        const lines = records.files.flatMap((file) => [ui.text(file.name, Object.assign({ key: `${file.name}-name` }, LINE, { color: "text-base" }))].concat(file.lines.map((line, at) => ui.text(line, Object.assign({ key: `${file.name}-${at}` }, LINE)))));
        const out = records.files.reduce((sum, file) => sum + file.left_out, 0);
        return ui.col({ key: "health-log", w: "full", gap: 8 }, [
            ui.col({ key: "health-log-lines", w: "full", maxH: 260, scrollY: true, px: 12, py: 4 }, lines.length > 0 ? lines : [ui.text(records.trouble || I18n.T("health.empty"), Object.assign({ key: "none" }, LINE))]),
            ...(out > 0 ? [ui.text(I18n.T("health.left", { count: out }), { key: "health-log-out", size: 12, color: "text-muted", wrap: true })] : []),
        ]);
    }

    /** The line for all of it. */
    const text = () => (now != null ? now.title : trouble || I18n.T("health.text"));

    function rows() {
        if (now == null) {
            if (!trouble && !looking) {
                task.spawn(() => look(true));
            }
            return trouble ? [] : [row("looks", I18n.T("health.looks"), "", ui.loader({ size: 14 }))];
        }
        const version = I18n.T("health.version");
        const login = I18n.T("health.login");
        const again = () => button("again", I18n.T("health.again"), I18n.T("health.title"), () => look(true), { variant: "ghost" });
        // (the line for all of it stands above, in the head of this part)
        const all = [];
        if (now.running) {
            all.push(row("looks", I18n.T("health.looks"), "", ui.loader({ key: "looks", size: 14 })));
        } else if (now.why) {
            all.push(row("why", now.title, now.why, again()));
        }
        if (now.mending != null && busy === "") {
            all.push(row("mending", now.mending.words, "", ui.loader({ key: "mending-looks", size: 14 })));
        }
        now.wrong.forEach((one) => all.push(...wrong(one)));
        if (now.fine.length > 0) {
            const toggle = () => {
                fine = !fine;
                changed.Fire();
            };
            all.push(row("fine", now.fine.length === 1 ? I18n.T("health.fine.one") : I18n.T("health.fine", { count: now.fine.length }), fine ? now.fine.join(" \u00b7 ") : "", ui.row({ key: "fine-do", gap: 8 }, [...(now.running ? [] : [again()]), button("fine-open", I18n.T(fine ? "settings.hide" : "settings.show"), I18n.T("health.title"), toggle, { disabled: false })])));
        }
        const next = now.update.mend;
        all.push(row("version", version, now.update.words, next == null ? null : busy === next ? working("version") : button("version-do", now.update.label, version, () => mend(version, next))));
        if (now.login != null) {
            const on = now.login.on;
            all.push(row("login", login, now.login.words, busy === "login" ? working("login") : ui.switch({ key: "login-on", checked: on, disabled: busy !== "", onChange: () => task.spawn(() => mend(login, "login", { on: !on })) })));
        }
        const open = () => {
            if (records == null) {
                return show();
            }
            records = null;
            changed.Fire();
        };
        all.push(row("records", I18n.T("health.records"), I18n.T("health.records.text"), button("records-open", I18n.T(records == null ? "settings.show" : "settings.hide"), I18n.T("health.records"), open, { disabled: false })));
        return records == null ? all : all.concat([log()]);
    }

    return {
        text,
        rows,
        /** Whether there is something to look at: the part is then open by itself. */
        asks: () => now != null && now.wrong.length > 0,
        /** Looks once, for the line above the folded part. */
        first: () => {
            if (now == null && !trouble && !looking) {
                task.spawn(() => look(true));
            }
        },
        /** Looks anew, where it has looked before: something that it tells of may be over. */
        again: () => {
            if (now != null && busy === "") {
                task.spawn(() => look(true));
            }
        },
    };
};
