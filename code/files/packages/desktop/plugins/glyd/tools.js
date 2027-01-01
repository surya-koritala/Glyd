// Settings > Glyd > Connect your apps, and Tool servers: the apps of this computer that can use Glyd's models, and what gives the model more tools, as Glyd says them
// (service/connecting.rs and code/tool_servers.rs in its code). The words are Glyd's own. Nothing changes before the person has seen the lines, or the whole command, and said
// yes; the yes carries back what was shown.

const ui = require("@opencode/ui");

/** Seconds between two looks at something that is at work. */
const LOOK = 0.5;

// `ask`: asks Glyd (`{said}` or `{trouble}`). `changed`: fires where there is something else to draw. `name`: the model the person works with.
exports.part = (ctx, ask, changed, name) => {
    const I18n = ctx.GetService("I18n");
    const Dialog = ctx.GetService("Dialog");
    const Toast = ctx.GetService("Toast");
    const System = ctx.GetService("System");
    let apps = null;
    let servers = null;
    // (what stood in the way, by the part)
    const trouble = { apps: "", servers: "" };
    const looking = { apps: false, servers: false };
    let missing = false;
    // (the row whose button was pressed, and what is said meanwhile)
    let busy = "";
    let doing = "";
    let ended = false;
    ctx.Disposing.Connect(() => {
        ended = true;
    });

    async function look(what) {
        if (looking[what]) {
            return;
        }
        looking[what] = true;
        const answer = what === "apps" ? await ask("tools", { model: name() }) : await ask("tool_servers", {});
        looking[what] = false;
        trouble[what] = answer.trouble || "";
        if (what === "apps") {
            apps = answer.said || null;
        } else {
            servers = answer.said || null;
        }
        changed.Fire();
    }

    const told = (title, body) => Dialog.AlertAsync({ title, body });

    const copy = (title, text) => {
        System.CopyText(text);
        Toast.Success(title, I18n.T("apps.copied"));
    };

    // Words with a text in them that the person needs elsewhere, and a button that copies it.
    async function handed(title, body, text) {
        if (await Dialog.ConfirmAsync({ title, body, confirmLabel: I18n.T("apps.copy"), cancelLabel: I18n.T("apps.close") })) {
            copy(title, text);
        }
    }

    // Runs `what` for the row `key`: one thing at a time.
    async function run(key, what) {
        if (busy !== "") {
            return;
        }
        busy = key;
        doing = "";
        changed.Fire();
        try {
            await what();
        } finally {
            busy = "";
            changed.Fire();
        }
    }

    const say = (words) => {
        doing = words;
        changed.Fire();
    };

    // The lines of a file, or a command, between the words that are about them.
    const body = (said, lines) => (said.changed ? [I18n.T("health.changed")] : []).concat(lines.length > 0 ? [said.words[0], lines.join("\n")].concat(said.words.slice(1)) : said.words).join("\n\n");

    // Connects an app, or takes that back. Where Glyd has to run in the background first, that is asked, done and gone on from.
    async function change(app, what) {
        let input = Object.assign({ tool: app.name, model: name() }, what === "switch" ? { switch: true } : {});
        while (!ended) {
            const answer = await ask(what === "switch" ? "connect" : what, input);
            if (answer.trouble) {
                return told(app.title, answer.trouble);
            }
            const said = answer.said;
            if (!said.ask) {
                await (said.start ? handed(app.title, said.words.concat([I18n.T("apps.start", { command: said.start })]).join("\n\n"), said.start) : told(app.title, said.words.join("\n\n")));
                return look("apps");
            }
            if (!(await Dialog.ConfirmAsync({ title: app.title, body: body(said, said.change), confirmLabel: said.label, cancelLabel: I18n.T("settings.no") }))) {
                return;
            }
            if (said.first == null) {
                input = Object.assign({}, input, { yes: said.shown });
                continue;
            }
            if (!(await first(app.title, said.first))) {
                return;
            }
        }
    }

    // What has to be done before it, by Health's own mend.
    async function first(title, mend) {
        let answer = await ask("mend", mend);
        while (!ended && !answer.trouble && answer.said.running) {
            say(answer.said.words[0]);
            await task.wait(LOOK);
            answer = await ask("mend", {});
        }
        say("");
        // (what it asks anew is asked from the start)
        if (!answer.trouble && (answer.said.done || answer.said.ask)) {
            return true;
        }
        await told(title, answer.trouble || answer.said.words.join(" "));
        return false;
    }

    async function test(app) {
        let answer = await ask("works", { tool: app.name, begin: true });
        while (!ended && !answer.trouble && answer.said.running) {
            say(answer.said.words);
            await task.wait(LOOK);
            answer = await ask("works", {});
        }
        await told(app.title, answer.trouble || answer.said.words);
    }

    const button = (key, text, title, press, more) => ui.button(Object.assign({ key, text, label: `${title}: ${text}`, variant: "neutral", size: "small", disabled: busy !== "", onPress: () => task.spawn(press) }, more));
    const row = (key, title, words, control) => ui.settingsRow({ key, id: `glyd-${key}`, title, description: words || undefined }, control);
    const working = (key) => ui.row({ key: `${key}-busy`, gap: 8, align: "center" }, [ui.loader({ size: 14 }), ui.text(doing || I18n.T("health.moment"), { size: 12, color: "text-muted", wrap: true })]);

    function app(one) {
        const key = `app-${one.name}`;
        if (busy === key) {
            return row(key, one.title, one.words, working(key));
        }
        const does = (it) => () => run(key, () => (it.do === "works" ? test(one) : change(one, it.do)));
        const controls = one.does.map((it, at) => button(`${key}-${it.do}`, it.label, one.title, does(it), at > 0 || it.do === "works" ? { variant: "ghost" } : {}));
        if (one.connected && one.start) {
            controls.unshift(button(`${key}-copy`, I18n.T("apps.copy"), one.title, () => copy(one.title, one.start)));
        }
        if (controls.length === 0 && one.lines) {
            controls.push(button(`${key}-lines`, I18n.T("apps.lines"), one.title, () => handed(one.title, [one.words, one.lines.trimEnd()].join("\n\n"), one.lines.trimEnd())));
        }
        const words = one.group === "missing" ? one.what : one.connected && one.start ? `${one.words} ${I18n.T("apps.start", { command: one.start })}` : one.does.length === 0 || one.words === I18n.T("apps.not") ? one.what : one.words;
        return row(key, one.title, words, controls.length > 0 ? ui.row({ key: `${key}-do`, gap: 8 }, controls) : null);
    }

    const waits = (what) => {
        if (!trouble[what] && !looking[what]) {
            task.spawn(() => look(what));
        }
        return trouble[what] ? [row(`${what}-trouble`, trouble[what], "", button(`${what}-again`, I18n.T("health.again"), I18n.T(`${what}.title`), () => look(what)))] : [row(`${what}-looks`, I18n.T(`${what}.looks`), "", ui.loader({ size: 14 }))];
    };

    function appRows() {
        if (apps == null) {
            return waits("apps");
        }
        const of = (group) => apps.tools.filter((one) => one.group === group);
        const away = of("missing");
        const toggle = () => {
            missing = !missing;
            changed.Fire();
        };
        return of("here")
            .map(app)
            .concat(of("other").map(app))
            .concat(away.length > 0 ? [row("apps-missing", I18n.T("apps.missing", { count: away.length }), missing ? "" : away.map((one) => one.title).join(" \u00b7 "), button("apps-missing-open", I18n.T(missing ? "settings.hide" : "settings.show"), I18n.T("apps.title"), toggle, { disabled: false }))] : [])
            .concat(missing ? away.map(app) : []);
    }

    const given = (one) => {
        const all = (one.variables || []).concat(one.headers || []);
        return all.length > 0 ? [I18n.T("servers.given", { names: all.join(", ") })] : [];
    };

    // A change of a tool server: done, or asked about with the whole command or address. Whether it was done.
    async function serve(title, input) {
        let answer = await ask("tool_server", input);
        while (!answer.trouble && answer.said.ask && !ended) {
            const said = answer.said;
            const words = body(said, [said.line].concat(given(said)));
            const ways = said.ways.map((way) => ({ value: String(way.on), label: way.label }));
            const way =
                ways.length === 1
                    ? (await Dialog.ConfirmAsync({ title, body: words, confirmLabel: ways[0].label, cancelLabel: I18n.T("settings.no") })) && ways[0].value
                    : await Dialog.SelectAsync({ title, body: words, options: ways, value: ways[0].value });
            if (!way) {
                return false;
            }
            answer = await ask("tool_server", Object.assign({}, input, { yes: said.shown, on: way === "true" }));
        }
        if (answer.trouble) {
            await told(title, answer.trouble);
            return false;
        }
        Toast.Success(title, answer.said.words.join(" "));
        await look("servers");
        return true;
    }

    // One more: what starts it or where it is, the key that an address wants, and its name. What was refused is asked for again.
    async function add() {
        const title = I18n.T("servers.add");
        const prompt = (key, more) => Dialog.PromptAsync(Object.assign({ title, body: I18n.T(`servers.${key}`), confirmLabel: I18n.T("own.next") }, more));
        const typed = await prompt("what", { placeholder: "npx -y @modelcontextprotocol/server-filesystem ~/Documents" });
        if (typed == null || typed.trim() === "") {
            return;
        }
        const input = { change: "add", what: typed.trim() };
        if (input.what.includes("://") && !/\s/.test(input.what)) {
            const header = await prompt("header", { placeholder: "Authorization: Bearer KEY" });
            if (header == null) {
                return;
            }
            const at = header.indexOf(":");
            if (at > 0) {
                input.values = { [header.slice(0, at).trim()]: header.slice(at + 1).trim() };
            } else if (header.trim() !== "") {
                await told(title, I18n.T("servers.header.wrong"));
                return;
            }
        }
        const called = await prompt("name", { placeholder: "my-tools" });
        if (called == null) {
            return;
        }
        await serve(title, Object.assign({ name: called.trim() }, input));
    }

    function serverRows() {
        if (servers == null) {
            return waits("servers");
        }
        const rows = servers.servers.map((one) => {
            const key = `server-${one.name}`;
            const turn = (what) => () => run(key, () => serve(one.name, { change: what, name: one.name }));
            const controls = busy === key ? working(key) : ui.row({ key: `${key}-do`, gap: 8, align: "center" }, [button(`${key}-away`, I18n.T("health.away"), one.name, turn("remove"), { variant: "ghost" }), ui.switch({ key: `${key}-on`, label: one.name, checked: one.on, disabled: busy !== "", onChange: () => task.spawn(turn(one.on ? "off" : "on")) })]);
            return row(key, one.name, [one.line].concat(given(one)).join(" \u00b7 "), controls);
        });
        return rows.concat([row("servers-add", I18n.T("servers.add"), I18n.T("servers.add.text"), busy === "add" ? working("servers-add") : button("servers-add-do", I18n.T("servers.add.do"), I18n.T("servers.add"), () => run("add", add)))]);
    }

    return {
        apps: appRows,
        servers: serverRows,
        /** The line above the apps: how they reach Glyd, once that is known. */
        text: () => (apps != null ? apps.words : I18n.T("apps.text")),
        /** Looks again at what is shown already: another model, an app that came, or a file that was changed elsewhere since. */
        again: (what) => {
            if ((what === "apps" && apps != null) || (what === "servers" && servers != null)) {
                task.spawn(() => look(what));
            }
        },
    };
};
