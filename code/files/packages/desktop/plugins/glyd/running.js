// The command that the agent of this conversation waits for, above the message box: what it is, how long it has been running, and a button that stops that command alone. The agent then goes on
// without it. (A command in the background is not waited for: the page lists those itself. The terminal's own is util/glyd-running.ts of its package.)

const ui = require("@opencode/ui");

/** A command is one that a person waits for after this many milliseconds. */
const SOON = 3000;

/** A command in a line: its first, without the folder that it is run in. */
const short = (command) => {
    const line = command.trim().split("\n", 1)[0].trim();
    return line.replace(/^cd\s+("[^"]*"|'[^']*'|[^\s&;|]+)\s*&&\s*/, "") || line;
};

/** How long, as a clock says it: 0:07, 2:10, 1:02:10. */
const clock = (ms) => {
    const all = Math.max(0, Math.floor(ms / 1000));
    const [hours, minutes, seconds] = [Math.floor(all / 3600), Math.floor(all / 60) % 60, all % 60];
    const two = (value) => String(value).padStart(2, "0");
    return hours > 0 ? `${hours}:${two(minutes)}:${two(seconds)}` : `${minutes}:${two(seconds)}`;
};

// `changed`: fires where there is something else to draw.
exports.part = (ctx, changed) => {
    const I18n = ctx.GetService("I18n");
    const Server = ctx.GetService("Server");
    const Sessions = ctx.GetService("Sessions");
    const Toast = ctx.GetService("Toast");
    let now = null;
    let looking = false;
    let anew = false;
    let stopping = "";
    let ended = false;
    ctx.Disposing.Connect(() => {
        ended = true;
    });

    const at = (directory) => `location%5Bdirectory%5D=${Server.EncodeUri(directory)}`;
    const list = async (path) => {
        const answer = await Server.RequestAsync("GET", path);
        const data = answer && answer.ok && answer.json ? answer.json.data : null;
        return Array.isArray(data) ? data : [];
    };

    // The first command that runs and that a call of the agent waits for.
    async function find() {
        const session = Sessions.Routed();
        if (session == null || !session.busy) {
            return null;
        }
        const all = (await list(`/api/shell?${at(session.directory)}`)).filter((one) => one.status === "running" && one.metadata.sessionID === session.id && one.metadata.callID && one.metadata.background !== true);
        if (all.length === 0) {
            return null;
        }
        const beside = (await list(`/api/experimental/job?sessionID=${Server.EncodeUri(session.id)}&kind=shell`)).map((job) => job.shellID);
        const one = all.filter((shell) => !beside.includes(shell.id)).sort((a, b) => a.time.started - b.time.started)[0];
        return one == null ? null : { id: one.id, command: short(one.command), started: one.time.started, session: session.id, directory: session.directory };
    }

    // (what changes while it looks is looked at once more)
    async function look() {
        if (looking) {
            anew = true;
            return;
        }
        looking = true;
        do {
            anew = false;
            const next = await find();
            if ((next && next.id) !== (now && now.id)) {
                now = next;
                changed.Fire();
            }
        } while (anew && !ended);
        looking = false;
    }

    // Its time moves on by the second, while there is one.
    async function tick() {
        while (!ended) {
            await task.wait(1);
            const session = Sessions.Routed();
            if (session != null && session.busy) {
                await look();
            }
            if (now != null) {
                if (session == null || !session.busy || session.id !== now.session) {
                    now = null;
                }
                changed.Fire();
            }
        }
    }

    async function stop(one) {
        stopping = one.id;
        changed.Fire();
        const answer = await Server.RequestAsync("DELETE", `/api/shell/${Server.EncodeUri(one.id)}?${at(one.directory)}`);
        stopping = "";
        if (!answer || (!answer.ok && answer.status !== 404)) {
            Toast.Error(I18n.T("running.stop.failed"));
        }
        await look();
    }

    Server.OnEvent("shell.").Connect(() => task.spawn(look));
    task.spawn(tick);

    return {
        /** The line, or nothing. */
        line: () => {
            if (now == null || Date.now() - now.started < SOON) {
                return null;
            }
            const one = now;
            return ui.row({ key: "glyd-running", w: "full", gap: 8, align: "center" }, [
                ui.loader({ key: "running-loader", size: 12 }),
                ui.text(I18n.T("running.command", { command: one.command }), { key: "running-command", size: 13, lineHeight: 20, color: "text-muted", truncate: true }),
                ui.text(clock(Date.now() - one.started), { key: "running-time", size: 13, lineHeight: 20, color: "text-muted", noWrap: true }),
                ui.button({ key: "running-stop", text: I18n.T("settings.stop"), label: I18n.T("running.stop", { command: one.command }), variant: "ghost", size: "small", disabled: stopping === one.id, onPress: () => task.spawn(() => stop(one)) }),
            ]);
        },
    };
};
