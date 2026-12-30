//! Local CLI configuration and authenticated administrative commands.
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use starlings_protocol::{ClusterId, NodeId, Version};
use starlings_security::{
    Authority, Identity, Invitation, OwnNode, PrivateDir, Role, StateLock, admin_call,
};
use std::{
    ffi::OsString,
    io::{Read, Write},
    net::{IpAddr, SocketAddr},
    path::{Component, Path, PathBuf},
    time::Instant,
};

pub type Result<T> = std::result::Result<T, String>;
pub fn security(error: starlings_security::Error) -> String {
    match error {
        starlings_security::Error::ProfileInUse => {
            "PROFILE_IN_USE: another process owns this profile".into()
        }
        starlings_security::Error::AddressInUse => {
            "PORT_IN_USE: selected endpoint is already occupied".into()
        }
        starlings_security::Error::ProcMissing => "PROC_NOT_MOUNTED: this Linux kernel saves \
            private files through /proc for all but a privileged process, and /proc is not mounted \
            here; nothing was saved. Mount it (mount -t proc proc /proc) and try again"
            .into(),
        _ => format!("SECURITY_{error:?}: operation refused"),
    }
}
fn storage<T>(_: T) -> String {
    "STATE_UNAVAILABLE: check the private state directory".into()
}
pub fn lock_existing(path: &Path) -> Result<StateLock> {
    if !path.is_dir() {
        return Err("STATE_DIR_NOT_FOUND: initialize or select an existing profile".into());
    }
    StateLock::acquire(path).map_err(security)
}
pub const USAGE: &str = "INVALID_ARGUMENTS: use --help";

fn acknowledgement(mut output: impl Write, message: std::fmt::Arguments<'_>) -> Result<()> {
    writeln!(output, "{message}")
        .and_then(|()| output.flush())
        .map_err(|_| {
            "OUTPUT_UNAVAILABLE: command completed but output failed; inspect state before retrying"
                .into()
        })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub version: Version,
    pub role: Role,
    pub cluster: ClusterId,
    pub node: NodeId,
    pub listen: Option<SocketAddr>,
    pub cache_dir: PathBuf,
    #[serde(default)]
    pub additional_listen: Vec<SocketAddr>,
    #[serde(default)]
    pub routes: Vec<SocketAddr>,
    #[serde(default)]
    pub source: Option<SocketAddr>,
    /// A worker's: where its machine is for the others, told with each heartbeat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<IpAddr>,
}
impl Config {
    pub fn load(directory: &PrivateDir) -> Result<Self> {
        let config: Self = read(directory, "config.json")?;
        absolute(&config.cache_dir)?;
        let listeners: Vec<_> = config
            .listen
            .into_iter()
            .chain(config.additional_listen.iter().copied())
            .collect();
        if listeners.len() > starlings_security::network::MAX_ROUTES
            || listeners.iter().enumerate().any(|(i, a)| {
                !starlings_security::network::local_address(*a, true)
                    || (a.port() != 0 && listeners[..i].contains(a))
            })
            || (config.role != Role::Coordinator && !listeners.is_empty())
            || (config.role == Role::Coordinator
                && (!config.routes.is_empty() || config.source.is_some() || config.at.is_some()))
            || config
                .at
                .is_some_and(|at| !starlings_security::network::local_address((at, 0).into(), true))
        {
            return Err("INVALID_CONFIG: network policy refused".into());
        }
        if !config.routes.is_empty() {
            starlings_security::network::validate_routes(&config.routes, config.source)
                .map_err(security)?;
        } else if config.source.is_some() {
            return Err("INVALID_CONFIG: source requires explicit routes".into());
        }
        match (config.role, config.listen) {
            (Role::Coordinator, Some(addr))
                if !addr.ip().is_unspecified() && !addr.ip().is_multicast() => {}
            (Role::Worker | Role::Controller, None) => (),
            _ => return Err("INVALID_CONFIG: role or enrollment address is invalid".into()),
        }
        Ok(config)
    }
    pub(crate) fn save(&self, directory: &PrivateDir) -> Result<()> {
        directory
            .write_atomic_durable("config.json", &serde_json::to_vec(self).map_err(storage)?)
            .map_err(security_fs)
    }
}
pub(crate) fn security_fs(_: impl std::fmt::Display) -> String {
    "PRIVATE_STATE_REQUIRED: unsafe or existing state refused".into()
}
pub fn read<T: DeserializeOwned>(directory: &PrivateDir, name: &str) -> Result<T> {
    let file = directory.open_file(name).map_err(security_fs)?;
    let mut bytes = Vec::new();
    file.take(16 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(storage)?;
    if bytes.len() > 16 * 1024 {
        return Err("INVALID_CONFIG: record too large".into());
    }
    serde_json::from_value(starlings_protocol::parse_json(&bytes).map_err(storage)?)
        .map_err(storage)
}
pub fn absolute(path: &Path) -> Result<()> {
    if !path.is_absolute()
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err("INVALID_PATH: use an absolute path without dot segments".into());
    }
    Ok(())
}
pub fn private_parent(path: &Path) -> Result<(PrivateDir, String)> {
    absolute(path)?;
    let parent = path.parent().ok_or(USAGE)?;
    let name = path
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or(USAGE)?
        .to_owned();
    Ok((PrivateDir::open(parent).map_err(security_fs)?, name))
}
pub struct Paths {
    pub state: PathBuf,
    pub cache: PathBuf,
}
/// The state directory where the command names none.
pub(crate) fn usual_state() -> Result<PathBuf> {
    Ok(dirs::state_dir()
        .or_else(dirs::data_local_dir)
        .ok_or("HOME_UNAVAILABLE: use --state-dir")?
        .join("starlings"))
}
impl Paths {
    pub fn parse(args: &[OsString]) -> Result<(Self, &[OsString])> {
        let (state, rest) = if args.first().is_some_and(|a| a == "--state-dir") {
            let path = PathBuf::from(args.get(1).ok_or(USAGE)?);
            (path, &args[2..])
        } else {
            (usual_state()?, args)
        };
        absolute(&state)?;
        let cache = if args.first().is_some_and(|a| a == "--state-dir") {
            state.join("cache")
        } else {
            dirs::cache_dir()
                .ok_or("HOME_UNAVAILABLE: use --state-dir")?
                .join("starlings")
        };
        // Windows local data and cache resolve to the same OS directory.
        let cache = if cache == state {
            cache.join("cache")
        } else {
            cache
        };
        absolute(&cache)?;
        Ok((Self { state, cache }, rest))
    }
    fn lock_new(&self) -> Result<StateLock> {
        create_parents(self.state.parent().ok_or(USAGE)?).map_err(storage)?;
        StateLock::acquire(&self.state).map_err(security)
    }
    pub fn cache(&self) -> Result<()> {
        create_parents(self.cache.parent().ok_or(USAGE)?).map_err(storage)?;
        PrivateDir::ensure(&self.cache).map_err(security_fs)?;
        Ok(())
    }
}

/// The folders of `path` that are not there yet, made owner-only whatever the umask (those that are there are left as they are): a private
/// directory refuses a group-writable parent, which an umask of 002 (a desktop Linux user's default) gives a folder made with the default mode,
/// as `~/.local/state` is on a first run.
pub fn create_parents(path: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Status,
    Service,
    RecoverService {
        lease: starlings_protocol::LeaseId,
        configuration: starlings_protocol::Digest,
    },
    Nodes,
    Resources {
        node: NodeId,
    },
    Topology,
    ProbeListen {
        config: Box<crate::links::ServerConfig>,
        approved: starlings_protocol::Digest,
    },
    Probe {
        config: Box<starlings_security::probes::ProbeRoute>,
        approved: starlings_protocol::Digest,
    },
    Links {
        node: NodeId,
    },
    /// #582: the cluster's plan for every worker, given with its heartbeats' answers.
    PublishPlan {
        notice: Box<starlings_security::Notice>,
    },
    /// #582: the machines of the workers `nodes` hold a copy of this coordinator from now on, one
    /// to go on in its place, with `text` for the program that runs there; `here` is this
    /// machine's worker.
    Standby {
        here: NodeId,
        nodes: Vec<NodeId>,
        text: String,
    },
    Standing,
    /// A record of the cluster (`api::record`), left in the directory of this coordinator.
    View {
        path: String,
    },
    Drain,
    Stop,
    /// `Stop`, for a daemon that is started again at once.
    Restart,
    Leave,
    Invite {
        role: Role,
        output: PathBuf,
        via: Option<SocketAddr>,
    },
    InviteStatus {
        file: PathBuf,
    },
    Approve {
        node: NodeId,
        fingerprint: String,
    },
    Revoke {
        node: NodeId,
    },
    PermissionsStatus {
        node: NodeId,
    },
    Permissions {
        node: NodeId,
        scopes: Vec<starlings_security::Scope>,
    },
    Token {
        node: NodeId,
        scopes: Vec<starlings_security::Scope>,
        lifetime: u32,
        output: PathBuf,
    },
    RevokeToken {
        input: PathBuf,
    },
    /// #200: this key is for every model of the cluster from now on.
    WidenToken {
        input: PathBuf,
    },
    TokenStatus {
        input: PathBuf,
    },
    RenewToken {
        input: PathBuf,
        lifetime: u32,
    },
    Route {
        config: Box<crate::routes::CoordinatorRoute>,
        approved: starlings_protocol::Digest,
    },
    /// #200: another plan for the pipeline this coordinator serves, from the next request on.
    Pipeline {
        config: Box<crate::routes::PipelineRoute>,
        approved: starlings_protocol::Digest,
        /// Of another model, beside those it serves.
        #[serde(default)]
        beside: bool,
    },
    /// The pipeline of this model ends, by its files' digest: no request is taken for it.
    PipelineEnd {
        model: starlings_protocol::Digest,
    },
    /// Every pipeline of this coordinator, and what it has to do.
    Pipelines,
    /// #200: what an operator asks the cluster to run or to end, or what `up` made of it.
    Model {
        word: Box<crate::asks::Word>,
    },
    /// The models asked for, from the `from`th on (`asks::Page`).
    Models {
        from: usize,
    },
    /// What is to be downloaded or deleted, the `from`th of it (`brings::Page`).
    Brings {
        from: usize,
    },
    /// #200: what each worker runs beside the cluster's plan from now on, in a private file: all
    /// of it is more than one word to a daemon holds.
    Orders {
        input: PathBuf,
    },
    /// What the workers said of themselves last, from the `from`th on (`Reports`).
    Reports {
        from: usize,
    },
    /// #200: one stage more on this machine, of another model, beside those it serves.
    Stage {
        config: Box<crate::routes::StageRoute>,
        approved: starlings_protocol::Digest,
    },
    /// The stage of this model, by its files' digest, ends.
    StageEnd {
        model: starlings_protocol::Digest,
    },
    /// Every stage of this machine and how it stands.
    Stages,
}
pub use crate::AdminReply as Reply;
fn node(arg: &OsString) -> Result<NodeId> {
    arg.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE.into())
}
fn fingerprint(arg: &OsString) -> Result<String> {
    let value = arg.to_str().ok_or(USAGE)?;
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(USAGE.into());
    }
    Ok(value.into())
}
pub fn role_label(role: Role) -> &'static str {
    match role {
        Role::Coordinator => "coordinator",
        Role::Worker => "worker",
        Role::Controller => "client",
    }
}
pub fn run(args: &[OsString]) -> Result<()> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        crate::app::help();
        return Ok(());
    }
    let mut normalized = Vec::new();
    let mut state = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let value = if arg == "--state-dir" {
            Some(iter.next().ok_or(USAGE)?.clone())
        } else {
            arg.to_str()
                .and_then(|s| s.strip_prefix("--state-dir="))
                .map(OsString::from)
        };
        if let Some(value) = value {
            if state.replace(value).is_some() {
                return Err(USAGE.into());
            }
        } else {
            normalized.push(arg.clone());
        }
    }
    if let Some(state) = state {
        normalized.splice(0..0, [OsString::from("--state-dir"), state]);
    }
    let (paths, args) = Paths::parse(&normalized)?;
    if let [cmd, action, output] = args
        && cmd == "service"
        && action == "template"
    {
        return crate::service_template::run(&paths, Path::new(output));
    }
    if let Some((cmd, rest)) = args.split_first()
        && cmd == "model"
    {
        return crate::models::run(paths, rest);
    }
    // GLY-364: `daemon ... --ui 127.0.0.1:PORT [--ui-client NODE]`, after any other daemon form.
    let (args, ui) = match args.iter().position(|a| a == "--ui") {
        Some(i) if args.first().is_some_and(|a| a == "daemon") => {
            let client = match &args[i + 1..] {
                [_] => None,
                [_, flag, node] if flag == "--ui-client" => {
                    Some(node.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?)
                }
                _ => return Err(USAGE.into()),
            };
            let listen = args[i + 1].to_str().ok_or(USAGE)?;
            let listen = listen.parse().map_err(|_| USAGE)?;
            (&args[..i], Some(crate::ui::Config { listen, client }))
        }
        _ => (args, None),
    };
    if args == [OsString::from("daemon")] {
        return crate::daemon::run(paths, None, None, ui);
    }
    if let [cmd, flag, file, approve, digest] = args
        && cmd == "daemon"
        && flag == "--service"
        && approve == "--approve"
    {
        let (directory, name) = private_parent(Path::new(file))?;
        let config = read::<starlings_adapters::service::ServiceConfig>(&directory, &name)?;
        let digest = digest
            .to_str()
            .ok_or(USAGE)?
            .to_owned()
            .try_into()
            .map_err(|_| USAGE)?;
        return crate::daemon::run(
            paths,
            None,
            Some(crate::daemon::Launch::Warmup(Box::new(config), digest)),
            ui,
        );
    }
    if let [cmd, flag, file, approve, digest] = args
        && cmd == "daemon"
        && (flag == "--stage" || flag == "--pipeline")
        && approve == "--approve"
    {
        let (directory, name) = private_parent(Path::new(file))?;
        let approved: starlings_protocol::Digest = digest
            .to_str()
            .ok_or(USAGE)?
            .to_owned()
            .try_into()
            .map_err(|_| USAGE)?;
        let launch = if flag == "--stage" {
            let route: crate::routes::StageRoute = read(&directory, &name)?;
            route.validate(&approved).map_err(security)?;
            crate::daemon::Launch::Stage(Box::new(route))
        } else {
            let route: crate::routes::PipelineRoute = read(&directory, &name)?;
            route.validate(&approved).map_err(security)?;
            crate::daemon::Launch::Pipeline(Box::new(route))
        };
        return crate::daemon::run(paths, None, Some(launch), ui);
    }
    if let [cmd, flag, file, approve, digest] = args
        && cmd == "daemon"
        && (flag == "--execute" || flag == "--route")
        && approve == "--approve"
    {
        let (directory, name) = private_parent(Path::new(file))?;
        let approved: starlings_protocol::Digest = digest
            .to_str()
            .ok_or(USAGE)?
            .to_owned()
            .try_into()
            .map_err(|_| USAGE)?;
        let launch = if flag == "--execute" {
            let route: crate::routes::WorkerRoute = read(&directory, &name)?;
            route.validate(&approved).map_err(security)?;
            crate::daemon::Launch::Worker(Box::new(route))
        } else {
            let route: crate::routes::CoordinatorRoute = read(&directory, &name)?;
            route.validate(&approved).map_err(security)?;
            crate::daemon::Launch::Coordinator(Box::new(route))
        };
        return crate::daemon::run(paths, None, Some(launch), ui);
    }
    // #582: the coordinator of a standby: it waits with the copy in FILE, which the worker of this
    // machine keeps up to date, and goes on in the coordinator's place once most machines have
    // lost it.
    if let [cmd, flag, file] = args
        && cmd == "daemon"
        && flag == "--standby"
    {
        absolute(Path::new(file))?;
        return crate::daemon::run(
            paths,
            None,
            Some(crate::daemon::Launch::Standby(PathBuf::from(file))),
            ui,
        );
    }
    // #450: the coordinator of a cluster that forms, which gives the model's files listed in FILE
    // to the machines that have none.
    if let [cmd, flag, file] = args
        && cmd == "daemon"
        && flag == "--files"
    {
        let (directory, name) = private_parent(Path::new(file))?;
        let gives = read::<crate::model_take::Gives>(&directory, &name)?;
        let launch = crate::daemon::Launch::Files(Box::new(gives));
        return crate::daemon::run(paths, None, Some(launch), ui);
    }
    if let [cmd, flag, ip] = args
        && cmd == "daemon"
        && flag == "--mdns"
    {
        return crate::daemon::run(
            paths,
            Some(ip.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?),
            None,
            ui,
        );
    }
    if let [cmd, rest @ ..] = args
        && cmd == "up"
    {
        return crate::up::run(&paths.state, rest);
    }
    if let [cmd, rest @ ..] = args
        && cmd == "join"
    {
        return crate::up::join(&paths.state, rest);
    }
    if let [cmd, rest @ ..] = args
        && cmd == "status"
    {
        let json = match rest {
            [] => false,
            [flag] if flag == "--json" => true,
            _ => return Err("status takes --json, and --state-dir".into()),
        };
        // (a daemon's own directory: what it says of itself, as before)
        if json || crate::api::status::is_ours(&paths.state) || !paths.state.exists() {
            return crate::api::status::run(&paths.state, json);
        }
    }
    if let [cmd, rest @ ..] = args
        && cmd == "trace"
    {
        return crate::trace::run(&paths.state, rest);
    }
    if let [cmd, rest @ ..] = args
        && cmd == "bench"
    {
        return crate::bench::run(&paths.state, rest);
    }
    let own = [OsString::from("cluster"), "status".into()];
    let args = match args {
        [cmd] if cmd == "status" => &own,
        args => args,
    };
    let [prefix, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    if prefix != "cluster" {
        return Err(USAGE.into());
    }
    let here = answers(&paths.state);
    let asked = crate::asks::command(&here, rest)
        .or_else(|| crate::brings::command(&here, rest))
        .or_else(|| crate::up::key_command(&here, rest));
    if let Some(said) = asked {
        return said;
    }
    let command = match rest {
        // (a daemon's own directory, or one that a daemon answers in, is marked below)
        [cmd]
            if cmd == "leave"
                && !["config.json", "admin.cap"]
                    .iter()
                    .any(|own| paths.state.join(own).exists()) =>
        {
            return crate::up::leave::run(&paths.state);
        }
        [cmd] if cmd == "diagnostics" => {
            let bundle = crate::diagnostics::collect(&paths.state);
            return crate::diagnostics::write(&bundle, std::io::stdout().lock())
                .map_err(str::to_owned);
        }
        [cmd, flags @ ..] if cmd == "init" => {
            let mut addresses = Vec::new();
            for pair in flags.chunks(2) {
                let [flag, addr] = pair else {
                    return Err(USAGE.into());
                };
                if flag != "--listen" {
                    return Err(USAGE.into());
                }
                addresses.push(addr.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?);
            }
            if addresses.is_empty() {
                addresses.push("127.0.0.1:9741".parse().map_err(storage)?);
            }
            return init(paths, addresses);
        }
        [cmd, flag, ip] if cmd == "discover" && flag == "--interface" => {
            return crate::discovery::browse(ip.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?);
        }
        [cmd, args @ ..] if cmd == "routes" => return routes(paths, args),
        [cmd, at] if cmd == "listen" => return listen(paths, at),
        [cmd, file] if cmd == "probe-digest" => {
            let (files, name) = private_parent(Path::new(file))?;
            let value: serde_json::Value = read(&files, &name)?;
            if let Ok(config) = serde_json::from_value::<crate::links::ServerConfig>(value.clone())
            {
                config.limits.validate().map_err(security)?;
                if !starlings_security::network::local_address(config.listen, true) {
                    return Err("PROBE_ADDRESS_REFUSED".into());
                }
                println!(
                    "{}",
                    starlings_protocol::content_hash(&config).map_err(|_| "PROBE_INVALID")?
                );
            } else {
                let route: starlings_security::probes::ProbeRoute =
                    serde_json::from_value(value).map_err(|_| "PROBE_INVALID")?;
                route.validate().map_err(security)?;
                println!(
                    "{}",
                    starlings_protocol::content_hash(&route).map_err(|_| "PROBE_INVALID")?
                );
            }
            return Ok(());
        }
        [cmd, invite, flag, addr] if cmd == "join" && flag == "--via" => {
            return join(
                paths,
                Path::new(invite),
                Some(addr.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?),
            );
        }
        [cmd, invite] if cmd == "prepare" => return prepare(paths, Path::new(invite)),
        [cmd, invite] if cmd == "join" => return join(paths, Path::new(invite), None),
        [cmd] if cmd == "status" => Command::Status,
        [cmd] if cmd == "service" => Command::Service,
        [cmd] if cmd == "nodes" => Command::Nodes,
        [cmd, id] if cmd == "resources" => Command::Resources { node: node(id)? },
        [cmd] if cmd == "topology" => Command::Topology,
        [cmd, id] if cmd == "links" => Command::Links { node: node(id)? },
        [cmd, id, output] if cmd == "links-record" => {
            return crate::links::record(&paths, node(id)?, Path::new(output));
        }
        [cmd, file, flag, digest]
            if (cmd == "probe-listen" || cmd == "probe") && flag == "--approve" =>
        {
            let (directory, name) = private_parent(Path::new(file))?;
            let approved: starlings_protocol::Digest = digest
                .to_str()
                .ok_or(USAGE)?
                .to_owned()
                .try_into()
                .map_err(|_| USAGE)?;
            if cmd == "probe-listen" {
                Command::ProbeListen {
                    config: Box::new(read(&directory, &name)?),
                    approved,
                }
            } else {
                Command::Probe {
                    config: Box::new(read(&directory, &name)?),
                    approved,
                }
            }
        }
        [cmd, file] if cmd == "publish-plan" => {
            let (files, name) = private_parent(Path::new(file))?;
            Command::PublishPlan {
                notice: Box::new(read(&files, &name)?),
            }
        }
        [cmd, here, file, standbys @ ..] if cmd == "standby" && !standbys.is_empty() => {
            let (files, name) = private_parent(Path::new(file))?;
            Command::Standby {
                here: node(here)?,
                nodes: standbys.iter().map(node).collect::<Result<_>>()?,
                text: read(&files, &name)?,
            }
        }
        [cmd] if cmd == "standing" => Command::Standing,
        [cmd] if cmd == "stages" => Command::Stages,
        [cmd, input] if cmd == "orders" => Command::Orders {
            input: PathBuf::from(input),
        },
        [cmd] if cmd == "reports" => Command::Reports { from: 0 },
        [cmd] if cmd == "pipelines" => Command::Pipelines,
        [cmd, file, listen] if cmd == "stand-by" => {
            return stand_by(
                paths,
                Path::new(file),
                listen.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?,
            );
        }
        [cmd, held] if cmd == "await-plan" => {
            return await_plan(
                paths,
                held.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?,
            );
        }
        [cmd] if cmd == "drain" => Command::Drain,
        [cmd] if cmd == "stop" => Command::Stop,
        [cmd, again] if cmd == "stop" && again == "--again" => Command::Restart,
        [cmd] if cmd == "leave" => Command::Leave,
        [cmd, file] if cmd == "invite-status" => Command::InviteStatus {
            file: PathBuf::from(file),
        },
        [cmd, role, output, rest @ ..] if cmd == "invite" => Command::Invite {
            role: match role.to_str() {
                Some("worker") => Role::Worker,
                Some("client") => Role::Controller,
                _ => return Err(USAGE.into()),
            },
            output: PathBuf::from(output),
            via: match rest {
                [] => None,
                [flag, addr] if flag == "--via" => {
                    Some(addr.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?)
                }
                _ => return Err(USAGE.into()),
            },
        },
        [cmd, id, fp] if cmd == "approve" => Command::Approve {
            node: node(id)?,
            fingerprint: fingerprint(fp)?,
        },
        [cmd, id] if cmd == "revoke" => Command::Revoke { node: node(id)? },
        [cmd, id] if cmd == "permissions-status" => Command::PermissionsStatus { node: node(id)? },
        [cmd, id, file] if cmd == "permissions" => {
            let (files, name) = private_parent(Path::new(file))?;
            Command::Permissions {
                node: node(id)?,
                scopes: read(&files, &name)?,
            }
        }
        [cmd, id, file, lifetime, output] if cmd == "token" => {
            let (files, name) = private_parent(Path::new(file))?;
            Command::Token {
                node: node(id)?,
                scopes: read(&files, &name)?,
                lifetime: lifetime.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?,
                output: PathBuf::from(output),
            }
        }
        [cmd, lease, configuration] if cmd == "recover-service" => Command::RecoverService {
            lease: lease.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?,
            configuration: configuration
                .to_str()
                .ok_or(USAGE)?
                .to_owned()
                .try_into()
                .map_err(|_| USAGE)?,
        },
        [cmd, model] if cmd == "stage-end" => Command::StageEnd {
            model: (model.to_str().ok_or(USAGE)?.to_owned())
                .try_into()
                .map_err(|_| USAGE)?,
        },
        [cmd, model] if cmd == "pipeline-end" => Command::PipelineEnd {
            model: (model.to_str().ok_or(USAGE)?.to_owned())
                .try_into()
                .map_err(|_| USAGE)?,
        },
        [cmd, input] if cmd == "revoke-token" => Command::RevokeToken {
            input: PathBuf::from(input),
        },
        [cmd, input] if cmd == "widen-token" => Command::WidenToken {
            input: PathBuf::from(input),
        },
        [cmd, input] if cmd == "token-status" => Command::TokenStatus {
            input: PathBuf::from(input),
        },
        [cmd, input, lifetime] if cmd == "renew-token" => Command::RenewToken {
            input: PathBuf::from(input),
            lifetime: lifetime.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?,
        },
        [cmd, file, flag, digest, beside @ ..]
            if (cmd == "route" || cmd == "pipeline" || cmd == "stage")
                && flag == "--approve"
                && (beside.is_empty() || (cmd == "pipeline" && beside == ["--beside"])) =>
        {
            let (files, name) = private_parent(Path::new(file))?;
            let approved = digest
                .to_str()
                .ok_or(USAGE)?
                .to_owned()
                .try_into()
                .map_err(|_| USAGE)?;
            if cmd == "route" {
                Command::Route {
                    config: Box::new(read(&files, &name)?),
                    approved,
                }
            } else if cmd == "stage" {
                Command::Stage {
                    config: Box::new(read(&files, &name)?),
                    approved,
                }
            } else {
                Command::Pipeline {
                    config: Box::new(read(&files, &name)?),
                    approved,
                    beside: !beside.is_empty(),
                }
            }
        }
        _ => return Err(USAGE.into()),
    };
    let asked = match command {
        Command::Status | Command::Nodes | Command::Revoke { .. } => answers(&paths.state),
        _ => paths.state.clone(),
    };
    let reply = match admin_call::<_, Reply>(&asked, &command) {
        Ok(reply) => Reply {
            message: printed(&reply.message),
            ..reply
        },
        Err(starlings_security::Error::AdminOutcomeUnknown) => {
            return Err("REFUSED: CONTROL_UNAVAILABLE: outcome unknown; check status".into());
        }
        Err(error) if matches!(command, Command::Leave) => {
            let lock = lock_existing(&paths.state).map_err(|lock_error| {
                format!("OFFLINE_LEAVE_REFUSED: {lock_error}; admin request failed ({error})")
            })?;
            let config = Config::load(lock.directory())?;
            mark_left(lock.directory(), &config)?;
            Reply::ok("LEFT_LOCAL", "Local membership disabled; identity and cache retained. Revoke this node on the coordinator.".into())
        }
        Err(error) => {
            return Err(format!(
                "DAEMON_UNAVAILABLE: start the daemon or check private endpoint permissions ({error})"
            ));
        }
    };
    if !reply.ok {
        return Err(format!("{}: {}", reply.code, reply.message));
    }
    let joining = crate::up::joining(&asked);
    let message = match (&command, &joining) {
        (Command::Nodes, Some(joining)) => listed(reply.message, joining.open),
        _ => reply.message,
    };
    acknowledgement(
        std::io::stdout().lock(),
        format_args!("{}: {message}", reply.code),
    )?;
    match (command, joining) {
        (Command::Status, Some(joining)) => {
            acknowledgement(std::io::stdout().lock(), format_args!("{}", joining.words))
        }
        _ => Ok(()),
    }
}
/// A daemon's answer as it goes on the screen: a character that a terminal obeys is written as
/// JSON writes it, so that a list in the answer stays the same list.
fn printed(message: &str) -> String {
    let mut out = String::new();
    for c in message.chars() {
        match crate::cluster_plan::is_obeyed(c) {
            true => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            false => out.push(c),
        }
    }
    out
}
/// `cluster nodes`' list with whether machines may ask to join now (`joining`), the same in every
/// entry. Programs read this list, `up` among them: what is new in it is a field, never a line
/// beside it nor another shape.
fn listed(nodes: String, open: bool) -> String {
    #[derive(Serialize)]
    struct Listed {
        #[serde(flatten)]
        node: starlings_security::NodeSummary,
        joining: &'static str,
    }
    let joining = if open { "open" } else { "closed" };
    serde_json::from_str::<Vec<_>>(&nodes)
        .ok()
        .map(|nodes| nodes.into_iter().map(|node| Listed { node, joining }))
        .and_then(|listed| serde_json::to_string(&listed.collect::<Vec<_>>()).ok())
        .unwrap_or(nodes)
}
/// A key's file (`name`) that is there and empty was never written: an earlier try took the name and
/// could not save. It is not used again (nothing of a half-made setup is), and said in words. Called
/// under the state's lock, so no other process is about to write it.
fn finished(state: &Path, name: &str) -> Result<()> {
    match std::fs::symlink_metadata(state.join(name)) {
        Ok(there) if there.is_file() && there.len() == 0 => Err(format!(
            "UNFINISHED_SETUP: {} holds an earlier try that could not save its keys: remove it to \
             start over, or use a new --state-dir",
            state.display()
        )),
        _ => Ok(()),
    }
}
fn init(paths: Paths, addresses: Vec<SocketAddr>) -> Result<()> {
    if addresses.is_empty()
        || addresses.len() > starlings_security::network::MAX_ROUTES
        || addresses.iter().enumerate().any(|(i, a)| {
            !starlings_security::network::local_address(*a, true)
                || (a.port() != 0 && addresses[..i].contains(a))
        })
    {
        return Err("INVALID_CONFIG: choose the machine's concrete LAN or loopback IP".into());
    }
    let listen = addresses[0];
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    let trace_exit = std::env::var_os("STARLINGS_TEST_INIT_EXIT_PHASE").is_some();
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if trace_exit {
        eprintln!("INIT_START_PHASE=state_lock");
    }
    let lock = paths.lock_new()?;
    if paths.state.join("config.json").exists() || paths.state.join("pending.json").exists() {
        return Err("ALREADY_INITIALIZED: use a separate state directory".into());
    }
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if trace_exit {
        eprintln!("INIT_START_PHASE=cache");
    }
    finished(&paths.state, "authority.json")?;
    paths.cache()?;
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if trace_exit {
        eprintln!("INIT_START_PHASE=authority_create");
    }
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    let authority = Authority::create_observed(&paths.state, |phase| {
        if trace_exit {
            eprintln!("INIT_AUTHORITY_PHASE={phase}");
        }
    })
    .map_err(security)?;
    #[cfg(not(any(debug_assertions, feature = "test-backend")))]
    let authority = Authority::create(&paths.state).map_err(security)?;
    let identity = authority.identity();
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if trace_exit {
        eprintln!("INIT_START_PHASE=config_publish");
    }
    Config {
        version: Version,
        role: Role::Coordinator,
        cluster: identity.cluster(),
        node: identity.node(),
        listen: Some(listen),
        additional_listen: addresses[1..].to_vec(),
        routes: Vec::new(),
        source: None,
        at: None,
        cache_dir: paths.cache,
    }
    .save(lock.directory())?;
    let output = acknowledgement(
        std::io::stdout().lock(),
        format_args!(
            "INITIALIZED: role=coordinator node={} cluster={} configured_listener={listen}; run daemon to bind and report enrollment address",
            identity.node(),
            identity.cluster()
        ),
    );
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if trace_exit {
        eprintln!("INIT_EXIT_PHASE=authority_drop");
    }
    drop(authority);
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if trace_exit {
        eprintln!("INIT_EXIT_PHASE=state_lock_drop");
    }
    drop(lock);
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if trace_exit {
        eprintln!("INIT_EXIT_PHASE=resources_closed");
    }
    output
}
/// A cluster that `state` coordinates at `listen`, made with the nodes `own` of this machine as its
/// members, each with its state directory: all that `init`, and `invite`, `prepare`, `approve`,
/// `join` and `permissions` for each of them, would leave, before a daemon runs. `config.json` of
/// the coordinator is written last: without it this was cut short, and nothing was started from
/// any of the directories. The nodes, in the order of `own`.
pub(crate) fn found(
    state: &Path,
    listen: SocketAddr,
    own: Vec<(PathBuf, OwnNode)>,
) -> Result<Vec<String>> {
    let paths = |state: &Path| Paths {
        state: state.into(),
        cache: state.join("cache"),
    };
    let unused = |paths: &Paths| -> Result<StateLock> {
        let lock = paths.lock_new()?;
        match ["config.json", "pending.json", "left.json"]
            .iter()
            .any(|name| paths.state.join(name).exists())
        {
            true => Err("ALREADY_INITIALIZED: use a separate state directory".into()),
            false => Ok(lock),
        }
    };
    let coordinator = paths(state);
    let lock = unused(&coordinator)?;
    finished(state, "authority.json")?;
    coordinator.cache()?;
    let (dirs, own): (Vec<_>, Vec<_>) = own.into_iter().unzip();
    let began = Instant::now();
    let (authority, identities) = Authority::create_with(state, &own, |_| ()).map_err(security)?;
    crate::disk::took(6, began.elapsed());
    let config = |identity: &Identity, cache_dir| Config {
        version: Version,
        role: identity.role(),
        cluster: identity.cluster(),
        node: identity.node(),
        listen: None,
        additional_listen: Vec::new(),
        routes: Vec::new(),
        source: None,
        at: None,
        cache_dir,
    };
    for (dir, identity) in dirs.iter().zip(&identities) {
        let node = paths(dir);
        let lock = unused(&node)?;
        node.cache()?;
        authority
            .save_own(lock.directory(), identity, listen, crate::app::release())
            .map_err(security)?;
        config(identity, node.cache).save(lock.directory())?;
    }
    Config {
        listen: Some(listen),
        ..config(authority.identity(), coordinator.cache)
    }
    .save(lock.directory())?;
    Ok(identities.iter().map(|i| i.node().to_string()).collect())
}
/// Takes away what `found` left in `state` and the directories `own` where it was cut short: only
/// what it writes, and only where the coordinator has no `config.json`, before which nothing is
/// started from them. Whether there was such a setup; an error where one is being made now, or
/// where anything else is in one of them, and then nothing is taken away.
pub(crate) fn clear_unfinished(state: &Path, own: &[PathBuf]) -> Result<bool> {
    const WRITES: [&str; 11] = [
        "authority.json",
        "bootstrap.json",
        "cache",
        "config.json",
        "coordinator.json",
        "daemon.lock",
        "enrollment.sqlite",
        "enrollment.sqlite-journal",
        "identity.json",
        "ready.json",
        "runtime.lock",
    ];
    if !state.exists() || state.join("config.json").exists() {
        return Ok(false);
    }
    // (the coordinator's last: a removal cut short is done again)
    let parts: Vec<&Path> = (own.iter().map(PathBuf::as_path))
        .filter(|part| part.exists())
        .chain([state])
        .collect();
    let mut locks = Vec::new();
    for part in &parts {
        locks.push(StateLock::acquire(part).map_err(security)?);
    }
    if state.join("config.json").exists() {
        return Ok(false);
    }
    let mut files = Vec::new();
    for part in &parts {
        for entry in std::fs::read_dir(part).map_err(storage)? {
            let entry = entry.map_err(storage)?;
            let name = entry.file_name();
            let name = name.to_str().unwrap_or_default();
            let ours = WRITES.contains(&name)
                || (name.starts_with(".private-fs-") && name.ends_with(".tmp"));
            let empty = || std::fs::read_dir(entry.path()).is_ok_and(|mut d| d.next().is_none());
            let folder = entry.file_type().map_err(storage)?.is_dir();
            if !ours || folder != (name == "cache") || (folder && !empty()) {
                return Err(format!("{} is not of a setup", entry.path().display()));
            }
            files.push((entry.path(), folder));
        }
    }
    drop(locks);
    for (path, folder) in files {
        match folder {
            true => std::fs::remove_dir(path),
            false => std::fs::remove_file(path),
        }
        .map_err(storage)?;
    }
    for part in parts {
        std::fs::remove_dir(part).map_err(storage)?;
    }
    Ok(true)
}
/// The key this machine asks to join `cluster` with, made where it has none yet.
fn pending(paths: &Paths, cluster: starlings_protocol::ClusterId) -> Result<Identity> {
    let lock = paths.lock_new()?;
    if paths.state.join("config.json").exists() || paths.state.join("left.json").exists() {
        return Err("ALREADY_INITIALIZED: use a separate state directory".into());
    }
    finished(&paths.state, "pending.json")?;
    let identity = if paths.state.join("pending.json").exists() {
        Identity::load(lock.directory(), "pending.json").map_err(security)?
    } else {
        let id = Identity::generate(cluster).map_err(security)?;
        id.save(lock.directory(), "pending.json")
            .map_err(security)?;
        id
    };
    if identity.cluster() != cluster {
        return Err("CLUSTER_MISMATCH: pending identity belongs to another cluster".into());
    }
    Ok(identity)
}
/// The node and the fingerprint of the key that the state directory `worker` asks to join
/// `cluster` with.
pub(crate) fn asks_as(
    worker: &Path,
    cluster: starlings_protocol::ClusterId,
) -> Result<(NodeId, String)> {
    let paths = Paths {
        state: worker.into(),
        cache: worker.join("cache"),
    };
    let identity = pending(&paths, cluster)?;
    Ok((identity.node(), identity.request_fingerprint().to_string()))
}
/// The state directory whose daemon answers what is asked of `state`: its own, or, where `up` or
/// `join` made it, that of this machine's part in the cluster.
fn answers(state: &Path) -> PathBuf {
    let parts = ["coordinator", "stage", "stage0"].map(|part| state.join(part));
    match state.join("config.json").exists() {
        true => state.into(),
        false => parts
            .into_iter()
            .find(|part| part.join("config.json").exists())
            .unwrap_or_else(|| state.into()),
    }
}
fn prepare(paths: Paths, invite: &Path) -> Result<()> {
    let (input, name) = private_parent(invite)?;
    let invitation = Invitation::load(&input, &name).map_err(security)?;
    let identity = pending(&paths, invitation.cluster())?;
    acknowledgement(
        std::io::stdout().lock(),
        format_args!(
            "APPROVAL_REQUIRED: node={} fingerprint={}; compare on the coordinator, run cluster approve NODE FINGERPRINT, then cluster join INVITATION",
            identity.node(),
            identity.request_fingerprint()
        ),
    )
}
/// #591 (RELEASING.md, Two releases side by side): this program's release `here` and the one a
/// record names (`there`; none from a program before records named theirs), both named where they
/// differ. The record's words are a release's name (the record refuses anything else when read).
pub(crate) fn same_release(
    here: &str,
    there: Option<&str>,
    whose: &str,
) -> std::result::Result<(), String> {
    match there {
        Some(there) if there == here => Ok(()),
        Some(there) => Err(format!(
            "this machine runs Glyd {here} and {whose} Glyd {there}: a cluster runs one release. \
             Install the same release on both and make the invitation again"
        )),
        None => Err(format!(
            "this machine runs Glyd {here} and {whose} was made by an older glyd, which names no \
             release: install the same release on both and make it again"
        )),
    }
}
fn join(paths: Paths, invite: &Path, via: Option<SocketAddr>) -> Result<()> {
    let (input, name) = private_parent(invite)?;
    let mut invitation = Invitation::load(&input, &name).map_err(security)?;
    // #591: the invitation's program and this one are one release, both named where not
    same_release(
        crate::app::release(),
        invitation.release(),
        "the invitation's coordinator",
    )
    .map_err(|words| format!("RELEASE_MISMATCH: {words}"))?;
    if let Some(via) = via {
        invitation.set_endpoint(via).map_err(security)?;
    }
    let lock = paths.lock_new()?;
    if paths.state.join("config.json").exists() || paths.state.join("left.json").exists() {
        return Err("ALREADY_INITIALIZED: use a separate state directory".into());
    }
    let pending = Identity::load(lock.directory(), "pending.json")
        .map_err(|_| "APPROVAL_REQUIRED: run cluster prepare INVITATION first".to_string())?;
    let identity = if paths.state.join("identity.json").exists() {
        let id = Identity::load(lock.directory(), "identity.json").map_err(security)?;
        if id.node() != pending.node() || id.request_fingerprint() != pending.request_fingerprint()
        {
            return Err("IDENTITY_MISMATCH: recovery refused".into());
        }
        id
    } else {
        let mut id = pending;
        invitation
            .enroll_with(&mut id, Some(crate::app::release()))
            .map_err(security)?;
        id.save(lock.directory(), "identity.json")
            .map_err(security)?;
        id
    };
    invitation.verify_identity(&identity).map_err(security)?;
    paths.cache()?;
    lock.directory()
        .write_atomic_durable(
            "bootstrap.json",
            &serde_json::to_vec(&invitation).map_err(storage)?,
        )
        .map_err(security_fs)?;
    Config {
        version: Version,
        role: identity.role(),
        cluster: identity.cluster(),
        node: identity.node(),
        listen: None,
        additional_listen: Vec::new(),
        routes: Vec::new(),
        source: None,
        at: None,
        cache_dir: paths.cache,
    }
    .save(lock.directory())?;
    acknowledgement(
        std::io::stdout().lock(),
        format_args!(
            "JOINED: role={} node={} cluster={}; run daemon",
            role_label(identity.role()),
            identity.node(),
            identity.cluster()
        ),
    )
}
/// How long a worker whose daemon does not run yet waits for its cluster's plan: the other
/// machines are approved by hand meanwhile.
const PLAN_WAIT: std::time::Duration = std::time::Duration::from_secs(3600);
/// A joined worker's wait for the cluster's plan, a later revision than `held` (0: none held):
/// heartbeats without a sample (nothing is served meanwhile) until one brings it, saved in the
/// state directory. A first machine that does not answer (it restarts once all have joined) is
/// asked again.
fn await_plan(paths: Paths, held: u64) -> Result<()> {
    let lock = lock_existing(&paths.state)?;
    let config = Config::load(lock.directory())?;
    if config.role != Role::Worker || paths.state.join("left.json").exists() {
        return Err("WORKER_REQUIRED".into());
    }
    let identity = Identity::load(lock.directory(), "identity.json").map_err(security)?;
    let bootstrap = Invitation::load(lock.directory(), "bootstrap.json").map_err(security)?;
    let mut client = starlings_security::RegistryClient::open(&paths.state, identity, bootstrap)
        .map_err(security)?;
    client.runs(crate::app::release());
    if !config.routes.is_empty() {
        client
            .configure_routes(config.routes, config.source)
            .map_err(security)?;
    }
    client.ask_notice(held);
    let deadline = std::time::Instant::now() + PLAN_WAIT;
    while std::time::Instant::now() < deadline {
        // (any other failure is asked again below)
        if let Err(
            error @ (starlings_security::Error::Storage
            | starlings_security::Error::ReenrollmentRequired),
        ) = client.heartbeat(None)
        {
            return Err(security(error));
        }
        if client
            .fence()
            .status()
            .is_ok_and(|(_, status)| status == starlings_security::NodeStatus::Revoked)
        {
            return Err("REVOKED: the first machine revoked this one".into());
        }
        if let Some(notice) = client.take_notice() {
            notice.save(lock.directory()).map_err(security)?;
            return acknowledgement(
                std::io::stdout().lock(),
                format_args!("PLAN: revision={}", notice.revision.0),
            );
        }
        std::thread::sleep(starlings_security::heartbeat_delay());
    }
    Err("PLAN_TIMEOUT: the first machine sent no plan".into())
}
/// The coordinator of a standby (#582), as `init` makes one, of the copy in `file`; the daemon
/// waits with it (`daemon --standby FILE`).
fn stand_by(paths: Paths, file: &Path, listen: SocketAddr) -> Result<()> {
    if !starlings_security::network::local_address(listen, true) {
        return Err("INVALID_CONFIG: choose the machine's concrete LAN or loopback IP".into());
    }
    let copy = coordinator_copy(file)?;
    let lock = paths.lock_new()?;
    if paths.state.join("config.json").exists() {
        return Err("ALREADY_INITIALIZED: use a separate state directory".into());
    }
    paths.cache()?;
    let authority = Authority::create_from(&paths.state, &copy).map_err(security)?;
    let identity = authority.identity();
    Config {
        version: Version,
        role: Role::Coordinator,
        cluster: identity.cluster(),
        node: identity.node(),
        listen: Some(listen),
        additional_listen: Vec::new(),
        routes: Vec::new(),
        source: None,
        at: None,
        cache_dir: paths.cache,
    }
    .save(lock.directory())?;
    acknowledgement(
        std::io::stdout().lock(),
        format_args!("STANDBY_READY: node={}", identity.node()),
    )
}
/// The coordinator's copy a standby's worker keeps in its state directory (#582): larger than one
/// record, and bounded where it is read.
pub const COPY_FILE: &str = "coordinator-copy.json";
/// Written by the coordinator of a standby once it goes on (its new epoch).
pub const TAKEN_FILE: &str = "took-over.json";
pub fn coordinator_copy(file: &Path) -> Result<starlings_security::CoordinatorCopy> {
    starlings_security::CoordinatorCopy::read(&copy_bytes(file)?).map_err(security)
}
pub fn copy_bytes(file: &Path) -> Result<Vec<u8>> {
    let (directory, name) = private_parent(file)?;
    bytes_of(&directory, &name, 2 << 20)
}
/// The first `most` bytes of a private file.
pub fn bytes_of(directory: &PrivateDir, name: &str, most: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    directory
        .open_file(name)
        .map_err(security_fs)?
        .take(most)
        .read_to_end(&mut bytes)
        .map_err(storage)?;
    Ok(bytes)
}
/// #200: what a worker's machine is asked to run beside the cluster's plan, as its daemon heard it
/// last, and what the program that acts on it says of the machine: both in the worker's directory,
/// and neither is there before this daemon has heard it, or that program has said it.
pub const ORDERS_FILE: &str = "orders.json";
pub const SAID_FILE: &str = "said.txt";
/// The bytes of all workers' orders in one file: 63 of them could have more, a cluster's eight
/// machines have a tenth of it.
pub const MOST_ORDERS_FILE: u64 = 4 << 20;
/// One answer to `Command::Reports`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reports {
    pub said: Vec<starlings_security::Said>,
    /// How many there are in all.
    pub all: usize,
}
fn routes(paths: Paths, args: &[OsString]) -> Result<()> {
    let mut routes = Vec::new();
    let (mut source, mut at) = (None, None);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--at" && at.is_none() {
            let ip = args.next().and_then(|a| a.to_str()).ok_or(USAGE)?;
            at = Some(ip.parse::<IpAddr>().map_err(|_| USAGE)?);
        } else if arg == "--source" {
            if source.is_some() {
                return Err(USAGE.into());
            }
            source = Some(
                args.next()
                    .ok_or(USAGE)?
                    .to_str()
                    .ok_or(USAGE)?
                    .parse()
                    .map_err(|_| USAGE)?,
            );
        } else {
            routes.push(arg.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?);
        }
    }
    starlings_security::network::validate_routes(&routes, source).map_err(security)?;
    let lock = lock_existing(&paths.state)?;
    let mut config = Config::load(lock.directory())?;
    if config.role == Role::Coordinator {
        return Err("REMOTE_PROFILE_REQUIRED".into());
    }
    config.routes = routes;
    config.source = source;
    config.at = at;
    config.save(lock.directory())?;
    acknowledgement(
        std::io::stdout().lock(),
        format_args!(
            "ROUTES_SAVED: explicit addresses retain the enrolled certificate pin; start daemon"
        ),
    )
}
/// Another address for a coordinator to listen at, while its daemon does not run: its machine has
/// that one now. Those that enrolled hold it to its key, whatever its address.
fn listen(paths: Paths, at: &OsString) -> Result<()> {
    let at: SocketAddr = at.to_str().and_then(|a| a.parse().ok()).ok_or(USAGE)?;
    if at.port() == 0 || !starlings_security::network::local_address(at, false) {
        return Err("INVALID_CONFIG: choose the machine's concrete LAN or loopback IP".into());
    }
    let lock = lock_existing(&paths.state)?;
    let mut config = Config::load(lock.directory())?;
    if config.role != Role::Coordinator {
        return Err("COORDINATOR_REQUIRED".into());
    }
    config.listen = Some(at);
    config.save(lock.directory())?;
    acknowledgement(
        std::io::stdout().lock(),
        format_args!("LISTEN_SAVED: {at}; start daemon"),
    )
}
pub fn mark_left(directory: &PrivateDir, config: &Config) -> Result<()> {
    if config.role == Role::Coordinator {
        return Err("COORDINATOR_LEAVE_REFUSED: stop the coordinator instead".into());
    }
    directory
        .write_atomic_durable("left.json", b"{\"version\":1}")
        .map_err(security_fs)
}

#[cfg(test)]
mod tests {
    /// What a cut-short `found` left is taken away and made again; a coordinator that was made, and
    /// a directory with anything else in it, stay as they are.
    #[test]
    fn an_unfinished_cluster_is_cleared_and_nothing_else_is() {
        let temp = crate::private_tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let (state, node) = (root.join("coordinator"), root.join("stage0"));
        let own = [node.clone()];
        let clear = || super::clear_unfinished(&state, &own);
        let found = || {
            let role = super::Role::Worker;
            let scopes = vec![starlings_security::every_model()];
            let one = super::OwnNode { role, scopes };
            let at = "127.0.0.1:9741".parse().unwrap();
            super::found(&state, at, vec![(node.clone(), one)])
        };
        assert_eq!(clear(), Ok(false));
        assert_eq!(found().unwrap().len(), 1);
        assert_eq!(clear(), Ok(false));
        assert!(found().unwrap_err().contains("ALREADY_INITIALIZED"));
        assert!(node.join("identity.json").exists());
        std::fs::remove_file(state.join("config.json")).unwrap();
        for other in [node.join("notes.txt"), state.join("cache/model")] {
            std::fs::write(&other, b"mine").unwrap();
            assert!(clear().unwrap_err().contains("is not of a setup"));
            assert!(state.join("authority.json").exists() && node.join("identity.json").exists());
            std::fs::remove_file(other).unwrap();
        }
        let held = super::StateLock::acquire(&state).unwrap();
        assert!(clear().unwrap_err().contains("PROFILE_IN_USE"));
        drop(held);
        assert_eq!(clear(), Ok(true));
        assert!(!state.exists() && !node.exists());
        found().unwrap();
    }

    /// A machine's own words in a list are printed as a list, and write nothing to the terminal.
    #[test]
    fn an_answer_writes_nothing_to_the_terminal() {
        let said = serde_json::json!([{"device": "a\u{1b}[2J\u{9b}2J\u{7f}é\u{202e}\n"}]);
        let answer = super::printed(&said.to_string());
        assert!(
            !answer.contains(crate::cluster_plan::is_obeyed),
            "{answer:?}"
        );
        let read: serde_json::Value = serde_json::from_str(&answer).unwrap();
        assert_eq!(read, said);
    }

    /// Scripts read `cluster nodes` as v0.43.0 printed it: the answer of today still reads so,
    /// one JSON list on one line, and what is new is a field of its entries.
    #[test]
    fn a_reader_of_the_older_list_of_nodes_reads_todays() {
        #[derive(serde::Deserialize, PartialEq, Debug)]
        struct Older {
            node: String,
            role: String,
            status: String,
            schedulable: bool,
            fresh_links: usize,
        }
        let older = r#"[{"node":"00000000-0000-4000-8000-000000000001","role":"worker","status":"online","schedulable":true,"fresh_links":1},{"node":"00000000-0000-4000-8000-000000000002","role":"controller","status":"offline","schedulable":false,"fresh_links":0}]"#;
        let read = |text: &str| serde_json::from_str::<Vec<Older>>(text).unwrap();
        for (open, word) in [(true, "open"), (false, "closed")] {
            let newer = super::listed(older.into(), open);
            assert_eq!(read(&newer), read(older));
            assert_eq!(newer.lines().count(), 1);
            // (nothing else is new, nor in another order)
            assert_eq!(newer.replace(&format!(r#","joining":"{word}""#), ""), older);
            assert_eq!(newer.matches(word).count(), 2);
        }
        assert_eq!(super::listed("[]".into(), true), "[]");
        assert_eq!(super::listed("not a list".into(), true), "not a list");
    }
    #[test]
    fn completed_acknowledgement_preserves_text_and_reports_write_or_flush_failure() {
        use std::io::{self, Write};

        struct FailedOutput {
            fail_flush: bool,
        }
        impl Write for FailedOutput {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.fail_flush {
                    Ok(bytes.len())
                } else {
                    Err(io::ErrorKind::BrokenPipe.into())
                }
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }

        let mut output = Vec::new();
        super::acknowledgement(&mut output, format_args!("{}: {}", "DONE", "state saved")).unwrap();
        assert_eq!(output, b"DONE: state saved\n");
        for fail_flush in [false, true] {
            assert_eq!(
                super::acknowledgement(FailedOutput { fail_flush }, format_args!("DONE: state saved")),
                Err("OUTPUT_UNAVAILABLE: command completed but output failed; inspect state before retrying".into())
            );
        }
    }

    /// What a try that could not save leaves is named, and neither used nor touched; a key that was
    /// written is no unfinished setup.
    #[test]
    fn an_unfinished_setup_is_said_in_words_and_left_as_it_is() {
        let temp = crate::private_tempdir().unwrap();
        let state = temp.path().canonicalize().unwrap().join("state");
        let directory = starlings_security::PrivateDir::ensure(&state).unwrap();
        super::finished(&state, "authority.json").unwrap();
        for name in ["authority.json", "enrollment.sqlite"] {
            directory.create(name).unwrap();
        }
        // (the earlier try has ended: Windows lets nobody lock a folder whose creator still has it open)
        drop(directory);
        let paths = super::Paths {
            state: state.clone(),
            cache: state.join("cache"),
        };
        let refused = super::init(paths, vec!["127.0.0.1:0".parse().unwrap()]).unwrap_err();
        assert!(refused.starts_with("UNFINISHED_SETUP: "), "{refused}");
        assert!(refused.contains(&state.display().to_string()), "{refused}");
        for name in ["authority.json", "enrollment.sqlite"] {
            assert_eq!(std::fs::metadata(state.join(name)).unwrap().len(), 0);
        }
        assert!(!state.join("cache").exists());
        starlings_security::PrivateDir::open(&state)
            .unwrap()
            .write_atomic_durable("authority.json", b"{}")
            .unwrap();
        super::finished(&state, "authority.json").unwrap();
    }

    #[test]
    fn native_default_paths_keep_disposable_cache_separate_from_identity() {
        let (paths, _) = super::Paths::parse(&[]).unwrap();
        assert_ne!(paths.state, paths.cache);
        assert!(paths.state.is_absolute() && paths.cache.is_absolute());
    }
}

#[cfg(all(test, unix))]
mod parent_tests {
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn missing_parents_are_made_owner_only_and_present_ones_are_left() {
        let temp = crate::private_tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let open = root.join("open");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o775)).unwrap();
        super::create_parents(&open.join("a/b")).unwrap();
        // whatever the umask, nothing made here is writable by the group or others (an umask only takes bits away from 0700)
        for made in [open.join("a"), open.join("a/b")] {
            let mode = std::fs::metadata(&made).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode & 0o077, 0, "{} is {mode:o}", made.display());
        }
        assert_eq!(
            std::fs::metadata(&open).unwrap().permissions().mode() & 0o777,
            0o775
        );
        // a state directory under the made parents is accepted as private
        starlings_security::PrivateDir::ensure(open.join("a/b/state")).unwrap();
    }
}
