// Settings > Glyd: Glyd's own settings, as Glyd says them (service/settings.rs in its code): which there are, their words, what holds and why, and what a change
// needs. The page has no list, no limit and no default of its own, and asks the server it came from, which has the key of this screen.

const ui = require("@opencode/ui");

const RPC = "glyd-settings";
/** Seconds between two looks at the file. */
const LOOK = 3;
const TEXT = { size: 13, lineHeight: 20, color: "text-muted", wrap: true };

// `moved`: fires where the model may be another, or is known only now.
// `plain`: a model's name in plain words.
exports.add = (ctx, current, moved, plain) => {
    const I18n = ctx.GetService("I18n");
    const Server = ctx.GetService("Server");
    const Dialog = ctx.GetService("Dialog");
    const Toast = ctx.GetService("Toast");
    const Composer = ctx.GetService("Composer");
    const changed = ctx.CreateSignal();
    let now = null;
    let trouble = "";
    let fits = "";
    // (the groups that are open)
    const opened = new Set();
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
            const best = now.try ? [{ id: "glyd-try", title: now.try.title, description: now.try.text, keywords: "glyd best fastest speed tune" }] : [];
            entries(best.concat([
                { id: "glyd-model", title: I18n.T("first.model"), description: I18n.T("first.model.text"), keywords: "glyd choose model" },
                now.share ? { id: "glyd-share", title: now.share.title, description: now.share.text, keywords: "glyd network lan key host other computers" } : null,
                { id: "glyd-speed", title: I18n.T("first.speed"), description: I18n.T("first.speed.text"), keywords: "glyd tokens per second tok/s" },
                { id: "glyd-held", title: I18n.T("held.search"), description: I18n.T("held.search.text"), keywords: "glyd remove delete disk size load unload keep find hugging face own variant adapter lora" },
                { id: "glyd-get", title: I18n.T("more.title"), description: I18n.T("more.text"), keywords: "glyd download get add more model" }].filter(Boolean), now.parts.flatMap((part) => part.rows.map((row) => ({ id: anchor(part, row), title: row.title, description: row.text, keywords: `glyd ${row.key} ${row.flag || ""} ${part.title}` })))));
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

    // Everything back to its default: Glyd says what that would change, and the person says yes.
    async function back() {
        const model = name();
        const title = now.back;
        const asked = await ask("defaults", { model });
        if (asked.trouble || asked.said.none) {
            await Dialog.AlertAsync({ title, body: asked.trouble || asked.said.words });
            return;
        }
        if (!(await Dialog.ConfirmAsync({ title, body: asked.said.words, confirmLabel: asked.said.label, cancelLabel: I18n.T("settings.no") }))) {
            return;
        }
        const done = await ask("defaults", { model, yes: true });
        if (done.trouble) {
            await Dialog.AlertAsync({ title, body: done.trouble });
        } else {
            Toast.Success(title, done.said.words);
            if (done.said.again) {
                Toast.Info(I18n.T("settings.loads"));
                await ask("load", { model });
            }
        }
        await read();
    }

    // Letting other computers use Glyd: what it does is said, then the key is shown, this once.
    async function share() {
        const title = now.share.title;
        const on = now.share.door;
        const asked = on ? { said: { words: now.share.text, label: now.share.label } } : await ask("share", {});
        if (asked.trouble) {
            await Dialog.AlertAsync({ title, body: asked.trouble });
            return;
        }
        if (!(await Dialog.ConfirmAsync({ title, body: asked.said.words, confirmLabel: asked.said.label, cancelLabel: I18n.T("settings.no") }))) {
            return;
        }
        const done = await ask("share", { on: !on });
        if (done.trouble) {
            await Dialog.AlertAsync({ title, body: done.trouble });
        } else if (done.said.key) {
            // (in a field, from which it can be copied)
            await Dialog.PromptAsync({ title, body: done.said.words, initial: done.said.key, confirmLabel: I18n.T("settings.done") });
        } else {
            await Dialog.AlertAsync({ title, body: done.said.words });
        }
        await read();
    }
    const shared = () =>
        now.share == null
            ? []
            : [
                  ui.settingsRow(
                      { key: "share", id: "glyd-share", title: now.share.title, description: now.share.text },
                      now.share.label ? ui.button({ key: "share-turn", text: now.share.label, variant: "neutral", size: "small", onPress: () => task.spawn(share) }) : null,
                  ),
              ];

    // The model of the next message: one that is here, or the way to more.
    async function choose() {
        const list = ctx.GetService("Models").List().filter((one) => one.providerId === "glyd");
        const options = list.map((one) => ({ value: one.modelId, label: one.name === one.modelId ? one.name : `${one.name} \u00b7 ${one.modelId}` }));
        options.push({ value: "", label: I18n.T("more.command") });
        const taken = await Dialog.SelectAsync({ title: I18n.T("first.model"), body: I18n.T("first.model.text"), options, value: name() });
        if (taken === "") {
            ctx.GetService("Layout").OpenSettings("settings#glyd-get");
        } else if (taken) {
            Composer.SetModel("glyd", taken);
        }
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

    // The models that are not here: the list as Glyd finds them, and the one that is on its way.
    let offered = null;
    let looking = false;
    async function offers() {
        if (looking) {
            return;
        }
        looking = true;
        let waited = null;
        while (!ended) {
            const answer = await ask("more", {});
            const said = answer.said || { models: [], why: answer.trouble };
            if (JSON.stringify(said) !== JSON.stringify(offered)) {
                offered = said;
                changed.Fire();
            }
            const one = said.download;
            if (one != null && one.state === "running") {
                waited = one.model;
            } else if (waited != null) {
                if (one != null && one.model === waited && one.state === "done") {
                    task.spawn(holds);
                    task.spawn(() => use(waited));
                }
                waited = null;
            }
            if (!said.looking && waited == null) {
                break;
            }
            await task.wait(1);
        }
        looking = false;
    }

    async function get(one) {
        const again = offered != null && offered.download != null && offered.download.model === one.id && offered.download.state !== "done";
        if (!again && !(await Dialog.ConfirmAsync({ title: I18n.T("more.ask", { model: one.title || one.id }), body: one.about, confirmLabel: I18n.T("more.yes"), cancelLabel: I18n.T("settings.no") }))) {
            return;
        }
        const answer = await ask("pull", { model: one.id });
        if (answer.trouble) {
            await Dialog.AlertAsync({ title: one.title || one.id, body: answer.trouble });
        }
        task.spawn(offers);
    }

    // The model that came is loaded, and the conversation goes on with it where the person says so.
    async function use(model) {
        Toast.Success(I18n.T("more.here", { model }));
        if (!(await Dialog.ConfirmAsync({ title: I18n.T("more.here", { model }), body: I18n.T("more.use"), confirmLabel: I18n.T("more.take"), cancelLabel: I18n.T("settings.no") }))) {
            return;
        }
        Toast.Info(I18n.T("line.loading", { model }));
        const loaded = await ask("load", { model });
        if (loaded.trouble) {
            await Dialog.AlertAsync({ title: model, body: loaded.trouble });
            return;
        }
        // (the list of models has it some seconds later)
        for (let n = 0; n < 30 && !ended; n++) {
            if (ctx.GetService("Models").List().some((one) => one.providerId === "glyd" && one.modelId === model)) {
                Composer.SetModel("glyd", model);
                Toast.Success(I18n.T("more.now", { model }));
                return;
            }
            await task.wait(1);
        }
    }

    // The models that are here: what each takes, whether it is in memory, and what can be done with it.
    let held = null;
    let holding = false;
    async function holds() {
        if (holding) {
            return;
        }
        holding = true;
        const answer = await ask("models", {});
        holding = false;
        held = answer.said || { data: [], size: "" };
        changed.Fire();
    }
    const named = (one) => {
        const info = ctx.GetService("Models").Get("glyd", one.id);
        return info != null && info.name ? info.name : one.id;
    };
    async function told(title, done) {
        if (done.trouble) {
            await Dialog.AlertAsync({ title, body: done.trouble });
        } else {
            Toast.Success(title, done.said.words);
        }
        await holds();
    }
    async function tend(one) {
        const title = named(one);
        const loaded = one.status === "loaded";
        const way = await Dialog.SelectAsync({
            title,
            body: [one.id, one.own ? I18n.T("held.own", { from: one.from }) : I18n.T("held.size", { size: one.size })].join("\n"),
            options: [
                { value: "use", label: I18n.T("more.take") },
                loaded ? { value: "unload", label: I18n.T("held.unload") } : { value: "load", label: I18n.T("held.load") },
                { value: "pin", label: I18n.T(one.pinned ? "held.unpin" : "held.pin") },
                { value: "remove", label: I18n.T("held.remove") },
            ],
            value: "use",
        });
        if (way === "use") {
            await use(one.id);
        } else if (way === "remove") {
            const asked = await ask("remove", { model: one.id });
            if (asked.trouble) {
                await told(title, asked);
            } else if (await Dialog.ConfirmAsync({ title, body: asked.said.words, confirmLabel: asked.said.label, cancelLabel: I18n.T("settings.no") })) {
                await told(title, await ask("remove", { model: one.id, yes: true }));
            }
        } else if (way === "pin") {
            await told(title, await ask("save", { model: one.id, key: "pin", part: "memory.own", value: one.pinned ? null : "true", when: "after" }));
        } else if (way) {
            Toast.Info(I18n.T(way === "load" ? "line.loading" : "held.unloads", { model: title }));
            await told(title, await ask(way, { model: one.id }));
        }
    }

    // A model of any name: looked at first, downloaded at the person's yes.
    async function find() {
        const title = I18n.T("find.title");
        let typed = "";
        let trouble = "";
        while (!ended) {
            typed = await Dialog.PromptAsync({ title, body: [I18n.T("find.text"), trouble].filter(Boolean).join("\n\n"), initial: typed, placeholder: "ORG/NAME", confirmLabel: I18n.T("find.look") });
            if (typed == null || typed.trim() === "") {
                return;
            }
            Toast.Info(I18n.T("find.looks", { model: typed.trim() }));
            const found = await ask("look", { name: typed });
            if (found.said) {
                await get(found.said);
                offered = null;
                task.spawn(offers);
                return;
            }
            trouble = found.trouble;
        }
    }

    // A model of one's own: another one, with words that it is told each time.
    async function make() {
        const title = I18n.T("own.title");
        const list = (held == null ? [] : held.data).filter((one) => !one.own);
        const from = await Dialog.SelectAsync({ title, body: I18n.T("own.from"), options: list.map((one) => ({ value: one.id, label: `${named(one)} \u00b7 ${one.id}` })), value: name() });
        const all = { from };
        for (const [key, example] of [["name", "my-helper"], ["system", I18n.T("own.system.example")], ["temperature", "0.3"], ["adapter", ""]]) {
            if (all.from == null) {
                return;
            }
            const typed = await Dialog.PromptAsync({ title, body: I18n.T(`own.${key}`), placeholder: example, confirmLabel: I18n.T("own.next") });
            if (typed == null || (key === "name" && typed.trim() === "")) {
                return;
            }
            all[key] = typed;
        }
        let made = await ask("own", all);
        if (made.said && !made.said.done && (await Dialog.ConfirmAsync({ title, body: made.said.words, confirmLabel: made.said.label, cancelLabel: I18n.T("settings.no") }))) {
            made = await ask("own", Object.assign({ yes: true }, all));
        }
        if (made.trouble || made.said.done) {
            await told(title, made);
        }
    }

    function mine() {
        if (held == null) {
            task.spawn(holds);
            return ui.loader({ key: "glyd-held", size: 14 });
        }
        const state = (one) => (one.status === "loaded" ? I18n.T(one.pinned ? "held.always" : "held.memory") : one.status === "loading" ? I18n.T("state.loading") : "");
        return ui.col({ key: "glyd-held", w: "full", gap: 12 }, [
            ui.settingsList(
                { key: "glyd-held-list", title: held.size ? I18n.T("held.title", { size: held.size }) : I18n.T("held.none") },
                held.data.map((one, at) =>
                    ui.settingsRow(
                        { key: `held-${one.id}`, id: at === 0 ? "glyd-held" : undefined, title: named(one), description: [one.id, one.own ? I18n.T("held.own", { from: one.from }) : one.size, state(one)].filter(Boolean).join(" \u00b7 ") },
                        ui.button({ key: `held-${one.id}-do`, text: I18n.T("held.do"), label: `${named(one)}: ${I18n.T("held.do")}`, variant: "neutral", size: "small", onPress: () => task.spawn(() => tend(one)) }),
                    ),
                ),
            ),
            ui.row({ key: "glyd-held-more", gap: 8 }, [
                ui.button({ key: "find", text: I18n.T("find.title"), variant: "neutral", size: "small", onPress: () => task.spawn(find) }),
                ui.button({ key: "own", text: I18n.T("own.title"), variant: "neutral", size: "small", onPress: () => task.spawn(make) }),
            ]),
        ]);
    }

    function downloads() {
        if (offered == null) {
            task.spawn(offers);
            return ui.row({ key: "glyd-more-models", gap: 8, align: "center" }, [ui.loader({ size: 14 }), ui.text(I18n.T("more.looking"), TEXT)]);
        }
        const way = offered.download;
        const rows = offered.models.map((one, at) => {
            const mine = way != null && way.model === one.id ? way : null;
            const words = {
                running: () => (mine.all ? I18n.T("more.come", { here: gigabytes(mine.here), all: gigabytes(mine.all), part: Math.floor((100 * mine.here) / mine.all) }) : I18n.T("more.begins")),
                stopped: () => I18n.T("more.stopped"),
                failed: () => mine.trouble,
                done: () => I18n.T("more.done"),
            };
            const about = `${one.id} \u00b7 ${I18n.T("more.facts", { size: one.size, takes: one.takes, runs: one.runs })}`;
            const control =
                mine != null && mine.state === "running"
                    ? ui.button({ key: `${one.id}-stop`, text: I18n.T("settings.stop"), variant: "ghost", size: "small", onPress: () => task.spawn(() => ask("pull", { stop: true })) })
                    : mine != null && mine.state === "done"
                      ? ui.button({ key: `${one.id}-use`, text: I18n.T("more.take"), variant: "neutral", size: "small", onPress: () => task.spawn(() => use(one.id)) })
                      : ui.button({
                            key: `${one.id}-get`,
                            text: I18n.T(mine != null ? "more.again" : "more.get"),
                            variant: "neutral",
                            size: "small",
                            disabled: way != null && way.state === "running",
                            onPress: () => task.spawn(() => get(one)),
                        });
            return ui.settingsRow({ key: `get-${one.id}`, id: at === 0 ? "glyd-get" : undefined, title: one.title || one.id, description: mine != null ? words[mine.state]() : about }, control);
        });
        // (a look that stood in the way is begun again when the page is opened anew)
        const none = offered.looking ? I18n.T("more.looking") : offered.why ? I18n.T("more.none", { why: offered.why }) : rows.length === 0 ? I18n.T("more.all") : "";
        return ui.col({ key: "glyd-more-models", w: "full", gap: 8 }, [
            rows.length > 0 ? ui.settingsList({ key: "glyd-more-list", title: I18n.T("more.title") }, rows) : null,
            none ? ui.text(none, Object.assign({ key: "none" }, TEXT)) : null,
        ].filter(Boolean));
    }
    const gigabytes = (bytes) => (bytes / 1e9).toFixed(1);

    const anchor = (part, row) => `glyd-${part.id}-${row.key}`;

    // What the first screen has beside Glyd's own rows.
    const first = () => {
        const model = current();
        return [
            ui.settingsRow(
                { key: "first-model", id: "glyd-model", title: I18n.T("first.model"), description: I18n.T("first.model.text") },
                ui.button({ key: "first-model-choose", text: model == null ? I18n.T("first.none") : plain(model), variant: "neutral", size: "small", onPress: () => task.spawn(choose) }),
            ),
        ];
    };
    const speed = () =>
        ui.settingsRow(
            { key: "first-speed", id: "glyd-speed", title: I18n.T("first.speed"), description: I18n.T("first.speed.text") },
            ui.button({
                key: "first-speed-open",
                text: I18n.T("first.speed.open"),
                variant: "neutral",
                size: "small",
                onPress: () => ctx.GetService("Layout").OpenSettings("general#settings-show-tokens-per-second"),
            }),
        );

    const list = (part, before = [], after = []) =>
        ui.settingsList(
            { key: `glyd-${part.id}`, title: part.title },
            before.concat(part.rows.map((row) =>
                ui.settingsRow(
                    {
                        key: `${part.id}.${row.key}`,
                        id: anchor(part, row),
                        title: row.title,
                        description: [row.text, row.held || over(row), row.key === "context" ? fits : "", row.source === "default" ? "" : I18n.T("settings.source", { source: row.source, usual: row.default }), row.flag ? `(${row.flag})` : ""].filter(Boolean).join(" "),
                    },
                    control(row),
                ),
            ), after),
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
        const mine = now.parts.find((part) => part.first) || { id: "first", title: undefined, rows: [] };
        rows.push(list(mine, first(), [speed()]));
        rows.push(mine());
        rows.push(downloads());
        rows.push(ui.text(now.all || I18n.T("settings.all"), { key: "glyd-all", size: 15, lineHeight: 22, weight: "medium", color: "text-base" }));
        for (const part of now.parts) {
            if (part.first || part.rows.length === 0) {
                continue;
            }
            const shown = target != null && target !== closed && (part.rows.some((row) => anchor(part, row) === target) || (part.id === "network" && target === "glyd-share"));
            const open = opened.has(part.id) || shown;
            const set = part.rows.filter((row) => row.source !== "default").length;
            rows.push(
                ui.collapsible(
                    {
                        key: `glyd-group-${part.id}`,
                        title: set > 0 ? `${part.title} \u00b7 ${I18n.T("settings.set", { count: set })}` : part.title,
                        open,
                        arrow: "after-title",
                        ghost: true,
                        onToggle: () => {
                            if (open) {
                                opened.delete(part.id);
                                closed = shown ? target : closed;
                            } else {
                                opened.add(part.id);
                                closed = "";
                            }
                            changed.Fire();
                        },
                    },
                    open ? [part.text ? ui.text(part.text, Object.assign({ key: "text" }, TEXT)) : null, list(Object.assign({}, part, { title: undefined }), part.id === "network" ? shared() : [])].filter(Boolean) : [],
                ),
            );
        }
        if (now.back) {
            rows.push(ui.row({ key: "glyd-back" }, [ui.button({ key: "glyd-back-button", text: now.back, variant: "neutral", size: "small", onPress: () => task.spawn(back) })]));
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
        id: "models",
        title: I18n.T("more.command"),
        slash: { name: "download" },
        run: () => {
            offered = null;
            ctx.GetService("Layout").OpenSettings("settings#glyd-get");
        },
    });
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
