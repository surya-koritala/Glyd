// Glyd's own plugin: what Glyd says of the model a conversation runs on. The server this page comes from asks Glyd (`plugin/provider/glyd.ts`) and
// tells it on: the browser has neither Glyd's address nor its key.

const plugin = require("@opencode/plugin");
const ui = require("@opencode/ui");
const running = require("./running");
const settings = require("./settings");

const RPC = "glyd";
const FACT = { size: 12, lineHeight: 18, color: "text-muted", truncate: true };

module.exports = plugin.defineWindow((ctx) => {
    const I18n = ctx.GetService("I18n");
    const Server = ctx.GetService("Server");
    const Sessions = ctx.GetService("Sessions");
    const Composer = ctx.GetService("Composer");
    const Models = ctx.GetService("Models");
    const changed = ctx.CreateSignal();
    let models = [];
    let chosen = "";
    let over = false;

    const gib = (bytes) => (bytes / 2 ** 30).toFixed(1);

    function take(list) {
        if (over || !Array.isArray(list) || JSON.stringify(list) === JSON.stringify(models)) {
            return;
        }
        models = list;
        changed.Fire();
    }

    async function read() {
        const answer = await Server.RpcAsync(RPC, "models", {});
        if (answer && answer.ok && answer.json) {
            take(answer.json.output != null ? answer.json.output : answer.json.data && answer.json.data.output);
        }
    }

    // The model the next message goes to; without one, the one that is in memory.
    function current() {
        const model = Composer.Model();
        if (model != null) {
            return model.providerId === "glyd" ? models.find((item) => item.id === model.modelId) || null : null;
        }
        return models.find((item) => item.state === "ready") || null;
    }

    // The name in plain words, as the list of models has it.
    function plain(model) {
        const one = Models.List().find((item) => item.providerId === "glyd" && item.modelId === model.id);
        return one != null && one.name ? one.name : model.id;
    }

    // The name that commands take, without its level, which stands beside it.
    function short(model) {
        const end = `:${model.level}`;
        return model.level && model.id.endsWith(end) ? model.id.slice(0, -end.length) : model.id;
    }

    function memory(model) {
        if (!model.held) {
            return null;
        }
        if (model.cards === 0) {
            return I18n.T("memory.computer", { held: gib(model.held) });
        }
        if (model.cards > 1 || !model.card) {
            return I18n.T("memory.cards", { held: gib(model.held), cards: model.cards });
        }
        return I18n.T("memory.card", { held: gib(model.held), card: gib(model.card) });
    }

    // (a choice in the picker redraws the composer and not the sidebar)
    function look() {
        const model = Composer.Model();
        const now = model == null ? "" : `${model.providerId}/${model.modelId}`;
        if (now !== chosen) {
            chosen = now;
            changed.Fire();
        }
    }

    // How fast the answer is written, asked once a second while the conversation of this window is at work.
    let speed = {};
    const rate = (value) => (value < 10 ? value.toFixed(1) : String(Math.round(value)));
    async function measure() {
        while (!over) {
            await task.wait(1);
            const session = Sessions.Routed();
            const model = current();
            let next = {};
            if (session != null && session.busy && session.providerId === "glyd" && model != null) {
                const answer = await Server.RpcAsync(RPC, "speed", { model: model.id });
                next = (answer && answer.ok && answer.json && (answer.json.output != null ? answer.json.output : answer.json.data && answer.json.data.output)) || {};
            } else if (speed.last != null) {
                next = { last: speed.last };
            }
            if (JSON.stringify(next) !== JSON.stringify(speed)) {
                speed = next;
                changed.Fire();
            }
        }
    }
    const pace = () =>
        speed.now != null ? I18n.T("speed.now", { speed: rate(speed.now) }) : speed.last != null ? I18n.T("speed.last", { speed: rate(speed.last) }) : null;

    ctx.Disposing.Connect(() => {
        over = true;
    });
    Server.OnEvent(`rpc.${RPC}.changed`).Connect((event) => take(event && event.data && event.data.models));
    Server.Connected.Connect((up) => {
        if (up) {
            task.spawn(read);
        }
    });
    Composer.PickerChanged.Connect(look);
    Sessions.RoutedChanged.Connect(look);
    task.spawn(read);
    task.spawn(measure);

    // The model and what Glyd says of it, a row each.
    function about() {
        const model = current();
        if (model == null) {
            return null;
        }
        const name = plain(model);
        const facts = [
            name !== model.id || model.level ? [name !== model.id ? short(model) : null, model.level ? I18n.T("level", { level: model.level }) : null].filter(Boolean).join(" \u00b7 ") : null,
            I18n.T(model.here ? "here" : "elsewhere"),
            model.window ? I18n.T("context", { tokens: I18n.Number(model.window) }) : null,
            memory(model),
            model.ram ? I18n.T("memory.rest", { held: gib(model.ram) }) : null,
            pace(),
        ].filter(Boolean);
        const rows = [
            ui.text(I18n.T("title"), { key: "title", size: 12, lineHeight: 18, weight: "medium", color: "text-base" }),
            ui.text(name, Object.assign({ key: "name" }, FACT)),
        ];
        facts.forEach((fact, at) => rows.push(ui.text(fact, Object.assign({ key: `fact-${at}` }, FACT))));
        if (model.state !== "ready") {
            const stopped = model.state === "failed" || model.state === "silent";
            rows.push(
                ui.text(I18n.T(`state.${model.state}`), Object.assign({ key: "state" }, FACT, { color: stopped ? "status-danger" : "text-muted", truncate: false, wrap: true }))
            );
        }
        return ui.col({ key: "glyd-model", w: "full", px: 12, py: 8, role: "region", label: I18n.T("title") }, rows);
    }

    // (at the foot of the list of conversations, and at the top of the panel beside one)
    ctx.AddSlot({ id: "model", at: "sidebar.footer", render: about });
    ctx.AddSlot({ id: "beside", at: "session.panel.new", render: about });

    // Three things to try, while the box is empty: a press writes the words into it, and the person sends them.
    const TRIES = ["explain", "build", "check"];
    let empty = true;
    function tries() {
        return ui.row(
            { key: "glyd-tries", gap: 8, align: "center", wrap: true, role: "group", label: I18n.T("try.title") },
            TRIES.map((one) =>
                ui.button({
                    key: `try-${one}`,
                    text: I18n.T(`try.${one}`),
                    variant: "neutral",
                    size: "small",
                    onPress: () => {
                        Composer.SetText(I18n.T(`try.${one}.words`));
                        Composer.Focus();
                    },
                }),
            ),
        );
    }
    Composer.TextChanged.Connect((text) => {
        if ((text === "") !== empty) {
            empty = text === "";
            changed.Fire();
        }
    });

    // The first screen's line, under the box.
    ctx.AddSlot({
        id: "line",
        at: "new-session.composer.after",
        render: () => {
            const model = current();
            if (model == null || model.state !== "ready") {
                return null;
            }
            const parts = [
                model.here ? I18n.T("here") : null,
                memory(model),
                model.ram ? I18n.T("memory.rest", { held: gib(model.ram) }) : null,
            ].filter(Boolean);
            const line = ui.text(parts.join(" \u00b7 "), Object.assign({ key: "glyd-line" }, FACT, { truncate: false, wrap: true }));
            return ui.col({ key: "glyd-first", w: "full", gap: 16 }, empty ? [line, tries()] : [line]);
        },
    });

    const command = running.part(ctx, changed);
    ctx.AddSlot({
        id: "state",
        at: "composer.before",
        render: () => {
            const model = current();
            const waits = command.line();
            if (waits != null) {
                return waits;
            }
            if (model != null && model.state === "ready" && speed.now != null) {
                return ui.text(I18n.T("speed.now", { speed: rate(speed.now) }), Object.assign({ key: "glyd-speed" }, FACT));
            }
            if (model == null || model.state === "ready") {
                return null;
            }
            const stopped = model.state === "failed" || model.state === "silent";
            return ui.text(I18n.T(`line.${model.state}`, { model: plain(model) }), {
                key: "glyd-state",
                size: 13,
                lineHeight: 20,
                color: stopped ? "status-danger" : "text-muted",
                wrap: true,
            });
        },
    });

    settings.add(ctx, current, changed, plain);
});
