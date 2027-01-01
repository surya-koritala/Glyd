// Settings > Glyd: Glyd's own settings, as Glyd says them (service/settings.rs in its code): which there are, their words, what holds and why, and what a change
// needs. The page has no list, no limit and no default of its own, and asks the server it came from, which has the key of this screen.

const ui = require("@opencode/ui");
const health = require("./health");
const tools = require("./tools");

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
    const Theme = ctx.GetService("Theme");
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

    const stands = health.part(ctx, ask, changed, plain);

    const name = () => {
        const model = current();
        return model == null ? "" : model.id;
    };
    const others = tools.part(ctx, ask, changed, name);

    async function read() {
        const [model, mine] = [name(), ++turn];
        asked = model;
        const answer = await ask("show", { model });
        // (the models of this computer are there with the first that is drawn: after it, they would push the row that a search shows out of sight. A slow disk is not waited for)
        if (held == null) {
            await Promise.race([holds(), task.wait(2)]);
        }
        if (mine !== turn) {
            return;
        }
        [now, trouble] = answer.trouble ? [null, answer.trouble] : [answer.said, ""];
        if (now != null) {
            const best = now.try ? [{ id: "glyd-try", title: now.try.title, description: now.try.text, keywords: "glyd best fastest speed tune" }] : [];
            entries(best.concat([
                { id: "glyd-model", title: I18n.T("first.model"), description: I18n.T("first.model.text"), keywords: "glyd choose model" },
                { id: "glyd-speed", title: I18n.T("first.speed"), description: I18n.T("first.speed.text"), keywords: "glyd tokens per second tok/s" },
                { id: "glyd-held", title: I18n.T("held.search"), description: I18n.T("held.search.text"), keywords: "glyd remove delete disk size load unload keep find hugging face own variant adapter lora" },
                { id: "glyd-health", title: I18n.T("health.title"), description: I18n.T("health.text"), keywords: "glyd doctor check problem broken driver update upgrade version login autostart records log" },
                { id: "glyd-apps", title: I18n.T("apps.title"), description: I18n.T("apps.text"), keywords: "glyd connect codex continue cline kilo qwen goose claude aider webui ollama openai api tool" },
                { id: "glyd-servers", title: I18n.T("servers.title"), description: I18n.T("servers.text"), keywords: "glyd mcp model context protocol tool server add connect" },
                { id: "glyd-get", title: I18n.T("more.title"), description: I18n.T("more.text"), keywords: "glyd download get add more model" }], now.parts.flatMap((part) => part.rows.map((row) => ({ id: anchor(part, row), title: row.title, description: row.text, keywords: `glyd ${row.key} ${row.flag || ""} ${part.title}` })))));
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
    // (the model whose download is waited for: once it is here the person is asked whether to use it. `pulls`: how many were asked for, by which an answer that is older is told)
    let waited = null;
    let pulls = 0;
    async function offers() {
        if (looking) {
            return;
        }
        looking = true;
        // (how much of a stopped download is kept is known some seconds after)
        let settles = 20;
        while (!ended) {
            const at = pulls;
            const answer = await ask("more", {});
            const said = answer.said || { models: [], why: answer.trouble };
            if (JSON.stringify(said) !== JSON.stringify(offered)) {
                offered = said;
                changed.Fire();
            }
            const one = said.download;
            if (one != null && one.state === "running") {
                waited = one.model;
            } else if (waited != null && at === pulls) {
                const model = waited;
                waited = null;
                if (one != null && one.model === model && one.state === "done") {
                    task.spawn(holds);
                    task.spawn(() => use(model));
                }
            }
            const settled = one == null || one.state !== "stopped" || one.kept != null || settles-- <= 0;
            if (!said.looking && waited == null && settled) {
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
        } else {
            // (the last piece may come before anybody has seen it run)
            waited = one.id;
            pulls++;
        }
        task.spawn(offers);
    }

    // The model that came is loaded, and the conversation goes on with it where the person says so.
    async function use(model) {
        Toast.Success(I18n.T("more.here", { model: called(model) }));
        if (!(await Dialog.ConfirmAsync({ title: I18n.T("more.here", { model: called(model) }), body: I18n.T("more.use"), confirmLabel: I18n.T("more.take"), cancelLabel: I18n.T("settings.no") }))) {
            return;
        }
        Toast.Info(I18n.T("line.loading", { model: called(model) }));
        const loaded = await ask("load", { model });
        if (loaded.trouble) {
            await Dialog.AlertAsync({ title: model, body: loaded.trouble });
            return;
        }
        // (the list of models has it some seconds later)
        for (let n = 0; n < 30 && !ended; n++) {
            if (ctx.GetService("Models").List().some((one) => one.providerId === "glyd" && one.modelId === model)) {
                Composer.SetModel("glyd", model);
                Toast.Success(I18n.T("more.now", { model: called(model) }));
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
    const named = (one) => plain(one);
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
                        { key: `held-${one.id}`, id: at === 0 ? "glyd-held" : `held-${one.id}`, title: named(one), description: [one.id, one.own ? I18n.T("held.own", { from: one.from }) : one.size, state(one)].filter(Boolean).join(" \u00b7 ") },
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

    // How far a download is, where there is one.
    function way(mine) {
        const words = {
            running: () => (mine.all ? I18n.T("more.come", { here: amount(mine.here), all: amount(mine.all), part: Math.floor((100 * mine.here) / mine.all) }) : I18n.T("more.begins")),
            stopped: () => {
                if (mine.kept == null) return I18n.T("more.stopped");
                return mine.kept < 1e6 ? I18n.T("more.nothing") : I18n.T("more.kept", { kept: amount(mine.kept), all: amount(mine.all) });
            },
            failed: () => mine.trouble,
            done: () => I18n.T("more.done"),
        };
        return words[mine.state]();
    }

    // The models that can be downloaded, a row each. What stands in the way, or that Glyd still looks, is a row too.
    function downloads() {
        const none = (words, control) => ui.settingsRow({ key: "get-none", id: "get-none", title: words }, control);
        if (offered == null) {
            task.spawn(offers);
            return [none(I18n.T("more.looking"), ui.loader({ size: 14 }))];
        }
        const now = offered.download;
        // (one that was found by its name is on its way too, and is none of those that are offered: it has its row for as long as it comes)
        const found = now != null && now.state !== "done" && !offered.models.some((one) => one.id === now.model) ? [{ id: now.model, title: called(now.model) }] : [];
        const rows = [...found, ...offered.models].map((one) => {
            const mine = now != null && now.model === one.id ? now : null;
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
                            disabled: now != null && now.state === "running",
                            onPress: () => task.spawn(() => get(one)),
                        });
            return ui.settingsRow({ key: `get-${one.id}`, id: `get-${one.id}`, title: one.title || one.id, description: mine != null ? way(mine) : about }, control);
        });
        if (offered.looking) {
            rows.push(none(I18n.T("more.looking"), ui.loader({ size: 14 })));
        } else if (offered.why || rows.length === 0) {
            rows.push(none(offered.why ? I18n.T("more.none", { why: offered.why }) : I18n.T("more.all"), null));
        }
        return rows;
    }
    // (as `GlydMore.size` has it)
    const amount = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`);
    // A model that was offered here, in plain words: the program's own list has it only some seconds after it came.
    const called = (model) => {
        const one = offered == null ? null : offered.models.find((item) => item.id === model);
        return one != null && one.title ? one.title : plain({ id: model });
    };

    const anchor = (part, row) => `glyd-${part.id}-${row.key}`;

    // What the first screen has beside Glyd's own rows.
    const first = () => {
        const model = current();
        return [
            ui.settingsRow(
                // (its name is among the words: a long one in the button would leave them no room)
                { key: "first-model", id: "glyd-model", title: I18n.T("first.model"), description: model == null ? I18n.T("first.model.text") : I18n.T("first.model.now", { model: plain(model), text: I18n.T("first.model.text") }) },
                ui.button({ key: "first-model-choose", text: I18n.T(model == null ? "first.none" : "first.model.change"), label: `${I18n.T("first.model")}: ${I18n.T(model == null ? "first.none" : "first.model.change")}`, variant: "neutral", size: "small", onPress: () => task.spawn(choose) }),
            ),
        ];
    };
    // Whether an answer's speed is shown. (The page has a change a moment after it was made: until then what was chosen here holds.)
    let chosen = null;
    const fast = () => {
        const on = Theme.AnswerSpeed();
        if (chosen === on) {
            chosen = null;
        }
        return chosen == null ? on : chosen;
    };
    const speed = () =>
        ui.settingsRow(
            { key: "first-speed", id: "glyd-speed", title: I18n.T("first.speed"), description: I18n.T("first.speed.text") },
            ui.switch({
                key: "first-speed-on",
                checked: fast(),
                onChange: () => {
                    const on = !fast();
                    Theme.AnswerSpeed(on);
                    chosen = on;
                    changed.Fire();
                },
            }),
        );

    const lines = (part) =>
        part.rows.map((row) =>
            ui.settingsRow(
                {
                    key: `${part.id}.${row.key}`,
                    id: anchor(part, row),
                    title: row.title,
                    description: [row.text, row.held || over(row), row.key === "context" ? fits : "", row.source === "default" ? "" : I18n.T("settings.source", { source: row.source, usual: row.default }), row.flag ? `(${row.flag})` : ""].filter(Boolean).join(" "),
                },
                control(row),
            ),
        );

    // A group: a line on what is in it with the button that opens it, and its rows below that once it is open. `shown`: a search or a button leads to it or into it, which opens
    // it until it is closed again.
    function group(one, target, shown) {
        const leads = shown && target !== closed;
        const open = opened.has(one.id) || leads;
        const toggle = () => {
            if (open) {
                opened.delete(one.id);
                closed = leads ? target : closed;
            } else {
                opened.add(one.id);
                closed = "";
                others.again(one.id);
            }
            changed.Fire();
        };
        const label = I18n.T(open ? "settings.hide" : "settings.show");
        return ui.settingsList({ key: `glyd-group-${one.id}` }, [
            ui.settingsRow({ key: "head", id: one.anchor, title: one.title, description: one.text }, ui.button({ key: `${one.id}-open`, text: label, label: `${one.title}: ${label}`, variant: "neutral", size: "small", onPress: toggle })),
            ...(open ? one.rows() : []),
        ]);
    }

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
        const few = now.parts.find((part) => part.first) || { id: "first", title: undefined, rows: [] };
        rows.push(ui.settingsList({ key: "glyd-first", title: few.title }, first().concat(lines(few), [speed()])));
        stands.first();
        rows.push(group({ id: "health", anchor: "glyd-health", title: I18n.T("health.title"), text: stands.text(), rows: stands.rows }, target || "glyd-health", target === "glyd-health" || (!target && stands.asks())));
        rows.push(mine());
        const coming = offered != null && offered.download != null && offered.download.state !== "done" ? offered.download : null;
        const more = { id: "get", anchor: "glyd-get", title: I18n.T("more.title"), text: coming != null ? `${called(coming.model)}: ${way(coming)}` : I18n.T("more.text"), rows: downloads };
        rows.push(group(more, target, target === "glyd-get"));
        rows.push(group({ id: "apps", anchor: "glyd-apps", title: I18n.T("apps.title"), text: others.text(), rows: others.apps }, target, target === "glyd-apps"));
        rows.push(group({ id: "servers", anchor: "glyd-servers", title: I18n.T("servers.title"), text: I18n.T("servers.text"), rows: others.servers }, target, target === "glyd-servers"));
        rows.push(ui.text(now.all || I18n.T("settings.all"), { key: "glyd-all", size: 15, lineHeight: 22, weight: "medium", color: "text-base" }));
        const groups = now.parts
            .filter((part) => !part.first && part.rows.length > 0)
            .map((part) => {
                const set = part.rows.filter((row) => row.source !== "default").length;
                const text = [part.text, set > 0 ? I18n.T("settings.set", { count: set }) : ""].filter(Boolean).join(" ");
                return group({ id: part.id, anchor: `glyd-group-${part.id}`, title: part.title, text, rows: () => lines(part) }, target, part.rows.some((row) => anchor(part, row) === target));
            });
        rows.push(ui.col({ key: "glyd-groups", w: "full", gap: 8 }, groups));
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
    const partly = () => (held == null ? 0 : held.data.filter((one) => one.part).length);
    async function look() {
        while (!ended) {
            await task.wait(LOOK);
            // (a model that was here in part may be whole by now: a download that another window or a terminal has gone on with says nothing here)
            const coming = partly();
            if (coming > 0) {
                await holds();
                if (partly() < coming) {
                    stands.again();
                }
            }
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
        title: I18n.T("more.do"),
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
