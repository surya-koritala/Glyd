//! The models that an agent works on, in the background service. A window of Glyd Code, and the apps that a person connected (`glyd connect`), need more of a chat than a question does: their
//! models are loaded here as the service of a window's own loads them (`code::ForAgent`), unless the person set a chat length. And the models that a window works on stay in memory while a
//! window is open; once the last one has closed, the person's own time counts from then on, as if they had been used just then.

use super::*;

/// Which models those are, by their keys (`Spec::arg`).
#[derive(Default)]
pub(crate) struct Agents(Mutex<Who>);

#[derive(Default)]
struct Who {
    /// The windows of Glyd Code that are open on this service.
    windows: usize,
    /// The models that they asked for.
    theirs: HashSet<String>,
    /// The models of the apps that a person connected, as they were known at the last load.
    apps: HashSet<String>,
}

impl Agents {
    fn who(&self) -> std::sync::MutexGuard<'_, Who> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the model `key` is loaded for an agent.
    pub(super) fn want(&self, key: &str) -> bool {
        let w = self.who();
        w.theirs.contains(model_key(key)) || w.apps.contains(model_key(key))
    }

    /// Whether an open window keeps `key` in memory, whatever the time that an idle model stays.
    pub(super) fn hold(&self, key: &str) -> bool {
        self.who().theirs.contains(model_key(key))
    }

    pub(super) fn window_opens(&self) {
        self.who().windows += 1;
    }

    /// One window less. The models that no window holds any more, where it was the last.
    pub(super) fn window_closes(&self) -> HashSet<String> {
        let mut w = self.who();
        w.windows = w.windows.saturating_sub(1);
        if w.windows > 0 {
            return HashSet::new();
        }
        std::mem::take(&mut w.theirs)
    }

    /// A window asks for `key`. (With none open it is a word that nobody lets go of again: nothing is kept.)
    pub(super) fn window_asks(&self, key: &str) {
        let mut w = self.who();
        if w.windows > 0 && !w.theirs.contains(model_key(key)) {
            w.theirs.insert(model_key(key).to_string());
        }
    }

    pub(super) fn apps_are(&self, keys: HashSet<String>) {
        self.who().apps = keys;
    }
}

/// How the background service starts its models: one that an agent works on as `glyd code`'s own service would, any other as it always did.
pub(super) struct ByWho {
    pub(super) plain: Box<dyn Launcher>,
    pub(super) agent: Box<dyn Launcher>,
    pub(super) agents: Arc<Agents>,
}

impl ByWho {
    fn of(&self, spec: &Spec) -> &dyn Launcher {
        if self.agents.want(&spec.arg) {
            &*self.agent
        } else {
            &*self.plain
        }
    }
}

impl Launcher for ByWho {
    fn start(&self, spec: &Spec) -> Result<Box<dyn Handle>, String> {
        self.of(spec).start(spec)
    }

    fn plan(&self, spec: &Spec, room: u64) -> Option<Need> {
        self.of(spec).plan(spec, room)
    }

    fn says(&self, spec: &Spec, room: Option<u64>) -> Option<serde_json::Value> {
        self.of(spec).says(spec, room)
    }

    fn says_for_an_agent(&self, spec: &Spec, room: Option<u64>) -> Option<serde_json::Value> {
        self.agent.says(spec, room)
    }

    fn needs(&self, tokens: usize) {
        self.agent.needs(tokens)
    }

    fn least(&self) -> usize {
        self.agent.least()
    }

    fn files(&self, spec: &Spec) -> Vec<(PathBuf, u64)> {
        self.plain.files(spec)
    }

    fn seen(&self, port: u16) -> Option<Seen> {
        self.plain.seen(port)
    }
}

impl Server {
    /// Whether `spec`'s model is loaded for an agent: every one of `glyd code`'s own service, and here those that an agent works on.
    pub(super) fn for_agent(&self, spec: &Spec) -> bool {
        self.models().agent || self.pool.agents.want(&spec.arg)
    }

    /// The models of the connected apps, read anew: `glyd connect` in a terminal is another program.
    pub(super) fn look_at_the_apps(&self) {
        let (models, local) = (self.models(), (self.local)());
        let here = format!(":{}", self.port);
        let key = |e: crate::connect::files::Entry| {
            let spec = models.spec(&e.model, &self.manifest, &local, &crate::config::ident).ok().filter(|_| e.base.ends_with(&here))?;
            Some(model_key(&spec.arg).to_string())
        };
        self.pool.agents.apps_are(crate::connect::files::connected(&state_dir()).into_iter().filter_map(key).collect());
    }

    /// The model for a request, loaded if it is not (`Pool::acquire_asked`). `window`: it came from a window of Glyd Code.
    pub(super) fn lease(&self, spec: &Spec, asked: Option<bool>, window: bool) -> Result<Lease, (u16, String)> {
        if !self.models().agent {
            if window {
                self.pool.agents.window_asks(&spec.arg);
                self.longer_for_an_agent(spec);
            }
            if !self.pool.is_loaded(&spec.arg) {
                self.look_at_the_apps();
            }
        }
        self.pool.acquire_asked(spec, asked)
    }

    /// Lets go of `spec`'s model where it was loaded with no agent in mind, an agent would be given a longer chat, and nobody is being answered by it: the request that follows loads it
    /// again. One that answers somebody stays as it is.
    pub(super) fn longer_for_an_agent(&self, spec: &Spec) {
        if !self.pool.agents.want(&spec.arg) || !self.pool.loaded_plain(&spec.arg) {
            return;
        }
        let has = self.info_of(&spec.arg).and_then(|i| i["limits"]["context_tokens"].as_u64()).map(|n| n as usize);
        let gets = self.context_for_an_agent(spec);
        match (has, gets) {
            (Some(has), Some(gets)) if gets > has => {
                if self.pool.unload(Some(&spec.arg)) > 0 {
                    eprintln!("glyd service: {} is loaded again with a context of {gets} tokens in place of {has}, for an agent", spec.name);
                }
            }
            // (looked at once: what it has is what an agent would be given)
            (Some(_), Some(_)) => self.pool.is_the_agents(&spec.arg),
            _ => {}
        }
    }

    /// A window's project has instructions that need a chat of `tokens`: `spec`'s model is loaded with one from now on, where the person chose no length. One that is loaded already with
    /// a shorter chat, and answers nobody, is let go of where there is room for a longer one: the request that follows loads it again.
    pub(super) fn longer_for_a_project(&self, spec: &Spec, tokens: usize) {
        if context_of(spec).is_some() {
            return;
        }
        self.pool.launcher.needs(tokens);
        if !self.pool.is_loaded(&spec.arg) {
            return;
        }
        let has = self.info_of(&spec.arg).and_then(|i| i["limits"]["context_tokens"].as_u64()).map(|n| n as usize);
        if let Some((has, gets)) = has.filter(|has| *has < tokens).zip(self.context_for_an_agent(spec)).filter(|(has, gets)| gets > has) {
            if self.pool.unload(Some(&spec.arg)) > 0 {
                eprintln!("glyd service: {} is loaded again with a context of {gets} tokens in place of {has}, for a project's long instructions", spec.name);
            }
        }
    }

    /// The context that an agent's model `spec` is loaded with here, by the plan with the memory there is once a model that is idle has gone.
    pub(super) fn context_for_an_agent(&self, spec: &Spec) -> Option<usize> {
        let room = self.pool.room_without_idle(&spec.arg);
        settings::planned(&self.pool.launcher.says_for_an_agent(spec, room)?, true).ok()
    }

    /// A window of Glyd Code is open on this service for as long as the connection `s` is.
    pub(super) fn held_by_a_window(&self, s: &mut Stream) {
        self.pool.agents.window_opens();
        respond_kept(s, 200, "application/json", "{\"held\":true}", true);
        until_closed(s);
        self.pool.let_go_of(&self.pool.agents.window_closes());
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Fakes;
    use super::*;

    fn spec(arg: &str) -> Spec {
        Spec { arg: arg.into(), name: arg.into(), ..Spec::default() }
    }

    /// A pool whose launchers are stand-ins, one for each kind of load, with the idle time `keep`.
    fn pool(keep: Duration) -> (Pool, Arc<Fakes>, Arc<Fakes>) {
        let (plain, agent, agents) = (Fakes::new(), Fakes::new(), Arc::<Agents>::default());
        let by = ByWho { plain: Box::new(plain.clone()), agent: Box::new(agent.clone()), agents: agents.clone() };
        let cfg =
            Config { keep_alive: Some(keep), max_loaded: 4, margin: 0, wait_for_room: Duration::ZERO, autoload: true, max_queue: None, busy_timeout: None };
        (Pool::new(Box::new(by), Box::new(NoProbe), cfg).with_agents(agents), plain, agent)
    }

    fn used(p: &Pool, model: &str) {
        let l = p.acquire(&spec(model)).unwrap();
        p.release(l);
    }

    /// Without a window and without a connected app everything is as it was: the plain start for every model, and the idle time for each.
    #[test]
    fn nobody_without_an_agent_notices_anything() {
        let (p, plain, agent) = pool(Duration::from_millis(60));
        // (a word of a window that is not open is none)
        p.agents.window_asks("a/x");
        used(&p, "a/x");
        assert_eq!((plain.log.lock().unwrap().clone(), agent.log.lock().unwrap().len()), (vec!["start a/x".to_string()], 0));
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!((p.reap(), p.loaded().len()), (1, 0));
        p.shutdown();
    }

    /// A model that a window works on is started for an agent, and stays while the window is open however long nobody asks; another one goes. When the last window closes its idle time
    /// begins, and what other windows still work on stays.
    #[test]
    fn an_open_window_keeps_its_model_and_a_closed_one_lets_go() {
        let (p, plain, agent) = pool(Duration::from_millis(150));
        p.agents.window_opens();
        p.agents.window_opens();
        p.agents.window_asks("a/x");
        for m in ["a/x", "a/other"] {
            used(&p, m);
        }
        assert_eq!((agent.log.lock().unwrap().clone(), plain.log.lock().unwrap().clone()), (vec!["start a/x".to_string()], vec!["start a/other".to_string()]));
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!((p.reap(), p.loaded()), (1, vec!["a/x".to_string()]));
        // a request that says to unload it as it ends does not take it from the window; the status says no time
        let l = p.acquire(&spec("a/x")).unwrap();
        p.release_with(l, Keep::For(Some(Duration::ZERO)));
        assert_eq!(p.loaded(), ["a/x"]);
        let st: serde_json::Value = serde_json::from_str(&p.status_json(1)).unwrap();
        assert!(st["models"][0]["unload_in_secs"].is_null() && st["models"][0]["pinned"] == false, "{st}");
        used(&p, "a/x");
        let l = p.acquire(&spec("a/x")).unwrap();
        p.release_with(l, Keep::Own);
        std::thread::sleep(Duration::from_millis(200));
        assert!(p.agents.window_closes().is_empty(), "the other window is open");
        assert_eq!(p.reap(), 0);
        let gone = p.agents.window_closes();
        assert_eq!(gone, HashSet::from(["a/x".to_string()]));
        p.let_go_of(&gone);
        assert_eq!(p.reap(), 0, "its idle time begins with the window's end, not with its last answer");
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!((p.reap(), p.loaded().len()), (1, 0));
        p.shutdown();
    }

    /// The model of a connected app is started for an agent too, a replica of it as well, and is let go of like any other: the app may never ask.
    #[test]
    fn a_connected_apps_model_is_loaded_for_an_agent_and_not_held() {
        let (p, _, agent) = pool(Duration::from_millis(60));
        p.agents.apps_are(HashSet::from(["a/x".to_string()]));
        assert!(p.agents.want("a/x") && p.agents.want(&format!("a/x{REPLICA_MARK}2")) && !p.agents.hold("a/x"));
        used(&p, "a/x");
        assert!(agent.log.lock().unwrap().contains(&"start a/x".to_string()) && !p.loaded_plain("a/x"));
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(p.reap(), 1);
        p.agents.apps_are(HashSet::new());
        used(&p, "a/x");
        assert!(p.loaded_plain("a/x"));
        p.shutdown();
    }
}
