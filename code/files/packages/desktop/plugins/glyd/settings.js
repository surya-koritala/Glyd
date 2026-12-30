// Settings > Glyd: Glyd's own settings, as Glyd says them (service/settings.rs in its code): which there are, their words, what holds and why, and what a change
// needs. The page has no list, no limit and no default of its own, and asks the server it came from, which has the key of this screen.

const ui = require("@opencode/ui");

const RPC = "glyd-settings";
/** Seconds between two looks at the file. */
const LOOK = 3;
const TEXT = { size: 13, lineHeight: 20, color: "text-muted", wrap: true };

// `moved`: fires where the model may be another, or is known only now.
exports.add = (ctx, current, moved) => {
    const I18n = ctx.GetService("I18n");
    const Server = ctx.GetService("Server");
    const Dialog = ctx.GetService("Dialog");
    const Toast = ctx.GetService("Toast");
    const Composer = ctx.GetService("Composer");
    const changed = ctx.CreateSignal();
    let now = null;
    let trouble = "";
    let fits = "";
    let more = false;
    let busy = "";
    let doing = "";
    let asked = null;
    let turn = 0;
    let closed = "";
    let found = null;
    let listed = "";
    let stopped = false;
    let ended = false;

    async function ask(method, input) {
        const answer = await Server.RpcAsync(RPC, method, input, { timeout: 200 });
        const out = answer && answer.ok && answer.json ? (answer.json.output != null ? answer.json.output : answer.json.data && answer.json.data.output) : null;
        return out != null ? out : { trouble: I18n.T("settings.silent") };
    }

    const name = () => {
        const model = current();
        return model == null ? "" : model.id;
    };

    async function read() {
        const [model, mine] = [name(), ++turn];
        asked = model;
        const answer = await ask("show", { model });
        if (mine !== turn) {
            return;
        }
        [now, trouble] = answer.trouble ? [null, answer.trouble] : [answer.said, ""];
        if (now != null) {
            const first = now.try ? [{ id: "glyd-try", title: now.try.title, description: now.try.text, keywords: "glyd best fastest speed tune" }] : [];
            entries(first.concat(now.parts.flatMap((part) => part.rows.map((row) => ({ id: anchor(part, row), title: row.title, description: row.text, keywords: `glyd ${row.key}` })))));
        }
        changed.Fire();
        if (now == null || model === "") {
            return;
        }
        const room = await ask("fits", { model });
        if (mine === turn) {
            fits = (room.said && room.said.context && room.said.context.words) || "";
            changed.Fire();
        }
    }

    // One change: looked at by Glyd, asked about where the model has to load again, then saved.
    async function change(row, value) {
        const model = name();
        busy = `${row.part}.${row.key}`;
        changed.Fire();
        const where = { model, key: row.key, part: row.part, value };
        const looked = await ask("check", where);
        busy = "";
        changed.Fire();
        if (looked.trouble) {
            if (looked.nearest == null) {
                await Dialog.AlertAsync({ title: row.title, body: looked.trouble });
                return;
            }
            const take = await Dialog.ConfirmAsync({ title: row.title, body: looked.trouble, confirmLabel: I18n.T("settings.take", { value: I18n.Number(Number(looked.nearest)) }) });
            return take ? change(row, looked.nearest) : undefined;
        }
        const plan = looked.said;
        let when = plan.ways[0].when;
        if (plan.ask) {
            const options = plan.ways.map((way) => ({ value: way.when, label: way.label }));
            when =
                options.length === 1
                    ? (await Dialog.ConfirmAsync({ title: row.title, body: plan.words, confirmLabel: options[0].label, cancelLabel: I18n.T("settings.no") })) && when
                    : await Dialog.SelectAsync({ title: row.title, body: plan.words, options, value: when });
            if (!when) {
                return;
            }
        }
        const saved = await ask("save", Object.assign({ when }, where));
        if (saved.trouble) {
            await Dialog.AlertAsync({ title: row.title, body: saved.trouble });
        } else {
            Toast.Success(row.title, saved.said.words);
        }
        if (saved.said && saved.said.again) {
            busy = `${row.part}.${row.key}`;
            doing = I18n.T("settings.loads");
            changed.Fire();
            const loaded = await ask("load", { model });
            [busy, doing] = ["", ""];
            if (loaded.trouble) {
                await Dialog.AlertAsync({ title: row.title, body: loaded.trouble });
            }
        }
        await read();
    }

    // Other settings are tried by Glyd, its words shown as they come; then the person chooses.
    async function best() {
        const model = name();
        busy = "try";
        doing = I18n.T("settings.tries");
        changed.Fire();
        let state = await ask("try", { model, begin: true });
        while (!ended && state.said && state.said.running) {
            const words = state.said.words;
            if (words.length > 0) {
                doing = words[words.length - 1];
                changed.Fire();
            }
            await task.wait(1);
            if (stopped) {
                break;
            }
            state = await ask("try", { model });
        }
        const title = now != null && now.try ? now.try.title : "";
        let done = null;
        if (state.trouble && !stopped) {
            await Dialog.AlertAsync({ title, body: state.trouble });
        } else if (!ended && !stopped && !state.trouble) {
            const body = state.said.words.join("\n");
            const options = state.said.choices.map((one) => ({ value: one.when, label: one.label }));
            const way = options.length > 0 ? await Dialog.SelectAsync({ title, body, options, value: options[0].value }) : (await Dialog.AlertAsync({ title, body }), null);
            done = await ask("try", { model, answer: way || "stop" });
            if (way) {
                if (done.trouble) {
                    await Dialog.AlertAsync({ title, body: done.trouble });
                } else {
                    Toast.Success(title, done.said.words);
                }
            }
        }
        stopped = false;
        if (!state.trouble || stopped) {
            // (the model made way for the ones that were tried)
            doing = I18n.T("settings.loads");
            changed.Fire();
            await ask("load", { model });
        }
        [busy, doing] = ["", ""];
        await read();
    }

    async function stop() {
        stopped = true;
        await ask("try", { model: name(), answer: "stop" });
    }

    async function type(row) {
        const typed = await Dialog.PromptAsync({
            title: row.title,
            body: [row.text, I18n.T("settings.now", { value: row.shown, usual: row.default }), row.key === "context" ? fits : ""].filter(Boolean).join("\n\n"),
            initial: row.value || "",
            placeholder: row.entry,
            confirmLabel: I18n.T("settings.save"),
        });
        if (typed != null && typed.trim() !== (row.value || "")) {
            await change(row, typed.trim() === "" ? null : typed.trim());
        }
    }

    // What the conversation itself asks for goes over the setting.
    function over(row) {
        const model = Composer.Model();
        const variant = model != null && model.providerId === "glyd" ? model.variant : null;
        return row.key === "no_think" && variant && variant !== "default" ? I18n.T("settings.over", { variant }) : "";
    }

    function control(row) {
        const id = `${row.part}.${row.key}`;
        if (busy === id) {
            return ui.row({ key: `${id}-busy`, gap: 8, align: "center" }, [ui.loader({ size: 14 }), ui.text(doing || I18n.T("settings.looks"), { size: 12, color: "text-muted" })]);
        }
        if (row.held) {
            return ui.text(row.shown, { key: `${id}-held`, size: 13, color: "text-muted" });
        }
        const parts = [];
        if (row.changed) {
            parts.push(ui.button({ key: `${id}-default`, text: I18n.T("settings.default"), variant: "ghost", size: "small", onPress: () => change(row, null) }));
        }
        parts.push(
            row.choices
                ? ui.select({
                      key: `${id}-select`,
                      label: row.title,
                      value: row.value || undefined,
                      placeholder: row.shown,
                      options: row.choices,
                      onChange: (event) => (event.value !== row.value ? change(row, event.value) : undefined),
                  })
                : ui.button({ key: `${id}-value`, text: row.shown, label: `${row.title}: ${row.shown}`, variant: "neutral", size: "small", onPress: () => type(row) }),
        );
        return ui.row({ key: `${id}-control`, gap: 8, align: "center" }, parts);
    }

    const anchor = (part, row) => `glyd-${part.id}-${row.key}`;

    const list = (part) =>
        ui.settingsList(
            { key: `glyd-${part.id}`, title: part.title },
            part.rows.map((row) =>
                ui.settingsRow(
                    {
                        key: `${part.id}.${row.key}`,
                        id: anchor(part, row),
                        title: row.title,
                        description: [row.text, row.held || over(row), row.key === "context" ? fits : "", row.source === "default" ? "" : I18n.T("settings.source", { source: row.source, usual: row.default })].filter(Boolean).join(" "),
                    },
                    control(row),
                ),
            ),
        );

    // `target`: the row that a search shows; one under More opens that, until it is closed again.
    function page(target) {
        if (asked !== name()) {
            task.spawn(read);
        }
        if (now == null) {
            return ui.col({ key: "glyd-settings", w: "full" }, [trouble ? ui.text(trouble, TEXT) : ui.loader({})]);
        }
        const rows = [];
        if (now.try) {
            const working = busy === "try";
            rows.push(
                ui.settingsList({ key: "glyd-try" }, [
                    ui.settingsRow(
                        { key: "try", id: "glyd-try", title: now.try.title, description: working ? doing : now.try.text },
                        working
                            ? ui.button({ key: "try-stop", text: I18n.T("settings.stop"), variant: "ghost", size: "small", onPress: () => task.spawn(stop) })
                            : ui.button({ key: "try-start", text: now.try.label, variant: "neutral", size: "small", disabled: busy !== "", onPress: () => task.spawn(best) }),
                    ),
                ]),
            );
        }
        for (const part of now.parts) {
            if (part.id !== "more") {
                rows.push(list(part));
                continue;
            }
            const open = more || (target != null && target !== closed && part.rows.some((row) => anchor(part, row) === target));
            rows.push(
                ui.collapsible(
                    {
                        key: "glyd-more",
                        title: part.title,
                        open,
                        arrow: "after-title",
                        ghost: true,
                        onToggle: () => {
                            more = !open;
                            closed = open ? target : "";
                            changed.Fire();
                        },
                    },
                    open ? [list(Object.assign({}, part, { title: undefined }))] : [],
                ),
            );
        }
        if (now.last) {
            rows.push(ui.text(now.last, Object.assign({ key: "last" }, TEXT)));
        }
        return ui.col({ key: "glyd-settings", w: "full", gap: 24 }, rows);
    }

    Composer.PickerChanged.Connect(() => changed.Fire());
    moved.Connect(() => {
        if (asked !== name()) {
            task.spawn(read);
        }
    });

    // Another program changed Glyd's settings file (a tool of the agent's, a script that it ran): the person is told, and asked whether to keep it, once for each
    // state of the file. Until they answer, no setting can be changed.
    let shown = "";
    async function look() {
        while (!ended) {
            await task.wait(LOOK);
            const change = Dialog.AnyOpen() ? null : (await ask("file", {})).said;
            if (ended || !change || !change.changed || change.sum === shown || Dialog.AnyOpen()) {
                continue;
            }
            shown = change.sum;
            const way = await Dialog.SelectAsync({
                title: change.title,
                body: [change.text, change.lines.join("\n")].join("\n\n"),
                options: change.ways.map((one) => ({ value: one.when, label: one.label })),
                value: change.ways[0].when,
            });
            if (way) {
                const done = await ask(way, { sum: change.sum });
                if (done.trouble) {
                    Toast.Error(change.title, done.trouble);
                } else {
                    Toast.Success(done.said.words);
                }
            }
        }
    }
    ctx.Disposing.Connect(() => {
        ended = true;
    });
    task.spawn(look);

    // The page, with what a search of the settings finds of it: every row, once Glyd has said which there are.
    function entries(rows) {
        const said = JSON.stringify(rows);
        if (said === listed) {
            return;
        }
        listed = said;
        if (found != null) {
            found.Withdraw();
        }
        found = ctx.AddSettingsPage({
            id: "settings",
            title: I18n.T("settings.title"),
            description: I18n.T("settings.description"),
            icon: "sliders",
            entries: rows,
            render: (view, props) => page(props && props.target),
        });
    }
    entries([]);
    task.spawn(read);

    ctx.AddCommand({
        id: "settings",
        title: I18n.T("settings.command"),
        slash: { name: "glyd" },
        run: () => {
            task.spawn(read);
            ctx.GetService("Layout").OpenSettings("settings");
        },
    });
};
