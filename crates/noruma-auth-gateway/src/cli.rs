//! Command-line interface for `noruma-auth-gateway`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use noruma_auth::store::now_ms;
use noruma_auth::usage::LimitUnit;
use noruma_auth::{AuthProvider, DatabaseConfig, DbBackend, LoginMode, Pool, PoolOptions};
use noruma_llm::noruma_home;
use serde_json::json;

use crate::clients::ClientTable;
use crate::config::GatewayConfig;
use crate::error::{GatewayError, Result};
use crate::models::ModelCatalog;
use crate::server::{GatewayState, build_router};
use crate::token;

/// Multi-account OAuth HTTP gateway for Claude Code Max and OpenAI Codex.
#[derive(Debug, Parser)]
#[command(name = "noruma-auth-gateway", version, about)]
pub struct Cli {
    #[command(flatten)]
    pub db: DbArgs,
    #[command(subcommand)]
    pub command: Command,
}

/// Global database backend overrides (take precedence over env and `$NORUMA_HOME/gateway.toml`).
#[derive(Clone, Debug, Default, Args)]
pub struct DbArgs {
    /// Database backend (`sqlite` or `postgres`).
    #[arg(long, global = true, value_enum)]
    pub db_backend: Option<DbBackendArg>,
    /// Database connection URL or libpq DSN.
    #[arg(long, global = true)]
    pub db_url: Option<String>,
    /// SQLite database file path (relative paths resolve against `$NORUMA_HOME`).
    #[arg(long, global = true)]
    pub db_path: Option<PathBuf>,
    /// PostgreSQL schema name (default: `public`).
    #[arg(long, global = true)]
    pub db_schema: Option<String>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum DbBackendArg {
    Sqlite,
    Postgres,
}

impl From<DbBackendArg> for DbBackend {
    fn from(arg: DbBackendArg) -> Self {
        match arg {
            DbBackendArg::Sqlite => DbBackend::Sqlite,
            DbBackendArg::Postgres => DbBackend::Postgres,
        }
    }
}

impl DbArgs {
    fn to_overlay(&self) -> DatabaseConfig {
        DatabaseConfig {
            backend: self.db_backend.map(DbBackend::from),
            url: self.db_url.clone(),
            path: self.db_path.clone(),
            schema: self.db_schema.clone(),
            ..DatabaseConfig::default()
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Start the HTTP auth gateway server.
    Serve(ServeArgs),
    /// Interactive OAuth login for a provider.
    Login(LoginArgs),
    /// Remove a stored account by identity key or numeric id.
    Logout(LogoutArgs),
    /// List stored accounts (tokens redacted).
    Accounts(AccountsArgs),
    /// Show usage quotas across stored accounts.
    Usage(UsageArgs),
    /// Probe credential health (and optional 16-token ping with --strict).
    Check(CheckArgs),
    /// Print or regenerate the unscoped gateway bearer token.
    Token(TokenArgs),
    /// Show gateway home, token state, and account summary.
    Status(StatusArgs),
    /// Manage scoped client tokens.
    Clients(ClientsArgs),
    /// Import OAuth credentials from an omp SQLite database.
    ImportOmp(ImportOmpArgs),
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Address and port to bind.
    #[arg(long, default_value = "127.0.0.1:4000")]
    pub bind: String,
    /// Disable bearer authentication (cannot be combined with --clients).
    #[arg(long, conflicts_with = "clients")]
    pub no_auth: bool,
    /// Path to a scoped clients JSON file (reloaded every 10s).
    #[arg(long)]
    pub clients: Option<PathBuf>,
    /// Trust X-Forwarded-For / X-Real-IP headers for peer logging.
    #[arg(long)]
    pub trust_proxy_headers: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ProviderArg {
    Anthropic,
    #[value(name = "openai-codex")]
    OpenaiCodex,
}

impl ProviderArg {
    const fn to_provider(self) -> AuthProvider {
        match self {
            ProviderArg::Anthropic => AuthProvider::Anthropic,
            ProviderArg::OpenaiCodex => AuthProvider::OpenAiCodex,
        }
    }
}

impl From<ProviderArg> for AuthProvider {
    fn from(arg: ProviderArg) -> Self {
        arg.to_provider()
    }
}

#[derive(Debug, Args)]
pub struct LoginArgs {
    /// Provider to log into.
    pub provider: ProviderArg,
    /// Use headless device-code login (OpenAI Codex only).
    #[arg(long)]
    pub device: bool,
}

#[derive(Debug, Args)]
pub struct LogoutArgs {
    /// Provider name (`anthropic` or `openai-codex`).
    pub provider: ProviderArg,
    /// Identity key (e.g. `email:you@example.com|org:...`), email, or numeric row id.
    pub target: String,
}

#[derive(Debug, Args)]
pub struct AccountsArgs {
    /// Filter by provider.
    #[arg(long)]
    pub provider: Option<ProviderArg>,
    /// Output JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct UsageArgs {
    /// Filter by provider.
    #[arg(long)]
    pub provider: Option<ProviderArg>,
    /// Output JSON instead of a table.
    #[arg(long)]
    pub json: bool,
    /// Force live usage refresh instead of honoring the 5-minute cache.
    #[arg(long)]
    pub refresh: bool,
}

#[derive(Debug, Args)]
pub struct CheckArgs {
    /// Also send a 16-token completion ping per credential.
    #[arg(long)]
    pub strict: bool,
    /// Output JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct TokenArgs {
    /// Atomically generate and replace the gateway bearer token.
    #[arg(long)]
    pub regenerate: bool,
    /// Output JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Output JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ClientsArgs {
    #[command(subcommand)]
    pub command: ClientsCommand,
}

#[derive(Debug, Subcommand)]
pub enum ClientsCommand {
    /// Print the lowercase SHA-256 hex digest of a client bearer token.
    Hash { token: String },
}

#[derive(Debug, Args)]
pub struct ImportOmpArgs {
    /// Explicit path to omp's SQLite database (defaults to ~/.omp/agent/agent.db or models.db).
    #[arg(long)]
    pub db: Option<PathBuf>,
}

/// Executes a parsed [`Cli`] command.
pub async fn run(cli: Cli) -> ExitCode {
    match run_inner(cli).await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

async fn open_context(db_args: &DbArgs) -> Result<(PathBuf, GatewayConfig, Pool)> {
    let home = noruma_home();
    let cfg = GatewayConfig::load(&home)?;
    let db_cfg = cfg.resolve_database(&db_args.to_overlay())?;
    let pool = Pool::open_with_config(&home, &db_cfg, PoolOptions::default()).await?;
    Ok((home, cfg, pool))
}

async fn run_inner(cli: Cli) -> Result<ExitCode> {
    let db_args = cli.db;
    match cli.command {
        Command::Clients(args) => {
            match args.command {
                ClientsCommand::Hash { token } => {
                    println!("{}", token::sha256_hex(&token));
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Token(args) => {
            let home = noruma_home();
            let tok = token::load_or_create(&home, args.regenerate)?;
            if args.json {
                let out = json!({
                    "token": tok,
                    "path": token::token_path(&home),
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            } else {
                println!("{tok}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Login(args) => {
            let provider = args.provider.to_provider();
            if args.device && provider == AuthProvider::Anthropic {
                return Err(GatewayError::cli(
                    "--device is only supported for openai-codex",
                ));
            }
            let (_, _, pool) = open_context(&db_args).await?;
            let mode = if args.device {
                LoginMode::Device
            } else {
                LoginMode::Browser
            };
            let account = pool.login(provider, mode).await?;
            println!(
                "Logged in: provider={} id={} identity={}",
                account.provider, account.id, account.identity_key
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::Logout(args) => {
            let provider = args.provider.to_provider();
            let (_, _, pool) = open_context(&db_args).await?;
            let removed = pool.remove(Some(provider), &args.target).await?;
            if removed {
                println!("Removed {provider} credential {}", args.target);
                Ok(ExitCode::SUCCESS)
            } else {
                Err(GatewayError::cli(format!(
                    "no {provider} credential matching {:?}",
                    args.target
                )))
            }
        }
        Command::Accounts(args) => {
            let (_, _, pool) = open_context(&db_args).await?;
            let accounts = pool
                .accounts(args.provider.map(ProviderArg::to_provider))
                .await?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&accounts).unwrap_or_default()
                );
            } else if accounts.is_empty() {
                println!("No accounts stored.");
            } else {
                println!(
                    "{:<4} {:<14} {:<38} {:<12} STATUS",
                    "ID", "PROVIDER", "IDENTITY", "ORG/PLAN"
                );
                for a in accounts {
                    let status = match a.disabled_cause {
                        Some(ref cause) => format!("disabled ({cause})"),
                        None => "active".to_owned(),
                    };
                    println!(
                        "{:<4} {:<14} {:<38} {:<12} {}",
                        a.id,
                        a.provider,
                        a.identity_key,
                        a.org_name.as_deref().unwrap_or("-"),
                        status
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Usage(args) => {
            let (_, _, pool) = open_context(&db_args).await?;
            let rows = pool
                .usage(args.provider.map(ProviderArg::to_provider), args.refresh)
                .await?;
            if args.json {
                let payload: Vec<_> = rows
                    .into_iter()
                    .map(|(account, report)| {
                        json!({
                            "account": account,
                            "report": report,
                        })
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).unwrap_or_default()
                );
            } else if rows.is_empty() {
                println!("No active accounts.");
            } else {
                let now = now_ms();
                println!(
                    "{:<34} {:<24} {:>11}  RESETS IN",
                    "ACCOUNT", "LIMIT", "USED"
                );
                for (account, report) in rows {
                    let acct_label = account.email.as_deref().unwrap_or(&account.identity_key);
                    let Some(rep) = report else {
                        println!("{acct_label:<34} {:<24} {:>11}  -", "(unavailable)", "-");
                        continue;
                    };
                    if rep.limits.is_empty() {
                        println!("{acct_label:<34} {:<24} {:>11}  -", "(no limits)", "-");
                        continue;
                    }
                    for limit in rep.limits {
                        let used = match (limit.unit, limit.used_fraction) {
                            (LimitUnit::Percent, Some(f)) => format!("{:.0}%", f * 100.0),
                            (LimitUnit::Usd, Some(f)) => format!("{:.0}% (usd)", f * 100.0),
                            (LimitUnit::Credits, Some(f)) => format!("{:.0}% (cr)", f * 100.0),
                            (_, None) => "-".to_owned(),
                        };
                        let resets = format_resets_in(limit.resets_at_ms, now);
                        println!("{acct_label:<34} {:<24} {used:>11}  {resets}", limit.id);
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Check(args) => {
            let (_, _, pool) = open_context(&db_args).await?;
            let rows = pool.check(args.strict).await?;
            let any_failed = rows.iter().any(|r| !r.ok);
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rows).unwrap_or_default()
                );
            } else if rows.is_empty() {
                println!("No accounts stored.");
            } else {
                println!(
                    "{:<4} {:<14} {:<36} {:<6} DETAIL",
                    "ID", "PROVIDER", "IDENTITY", "OK"
                );
                for r in &rows {
                    println!(
                        "{:<4} {:<14} {:<36} {:<6} {}",
                        r.id,
                        r.provider,
                        r.identity_key,
                        if r.ok { "ok" } else { "FAIL" },
                        r.detail
                    );
                }
            }
            if any_failed {
                Ok(ExitCode::FAILURE)
            } else {
                Ok(ExitCode::SUCCESS)
            }
        }
        Command::Status(args) => {
            let (home, cfg, pool) = open_context(&db_args).await?;
            let catalog = ModelCatalog::from_config(&cfg);
            let accounts = pool.accounts(None).await?;
            let active = accounts
                .iter()
                .filter(|a| a.disabled_cause.is_none())
                .count();
            let disabled = accounts.len() - active;
            let token_exists = token::token_path(&home).exists();
            if args.json {
                let mut out = json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "home": home,
                    "dbBackend": pool.backend().as_str(),
                    "dbTarget": pool.db_display(),
                    "tokenPresent": token_exists,
                    "accounts": {
                        "total": accounts.len(),
                        "active": active,
                        "disabled": disabled,
                    },
                    "configuredModels": catalog.all().len(),
                });
                if let Some(path) = pool.db_path() {
                    out["dbPath"] = json!(path);
                }
                println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            } else {
                println!("noruma-auth-gateway {}", env!("CARGO_PKG_VERSION"));
                println!("  home:      {}", home.display());
                println!("  backend:   {}", pool.backend());
                println!("  db:        {}", pool.db_display());
                println!(
                    "  token:     {}",
                    if token_exists {
                        "present"
                    } else {
                        "not generated yet"
                    }
                );
                println!("  accounts:  {} active, {} disabled", active, disabled);
                println!("  models:    {} configured", catalog.all().len());
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::ImportOmp(args) => {
            let (_, _, pool) = open_context(&db_args).await?;
            let (path, count) = import_omp_with_fallback(&pool, args.db.as_deref()).await?;
            println!("Imported {count} credential(s) from {}", path.display());
            Ok(ExitCode::SUCCESS)
        }
        Command::Serve(args) => serve(args, &db_args).await,
    }
}

async fn import_omp_with_fallback(
    pool: &Pool,
    explicit: Option<&Path>,
) -> Result<(PathBuf, usize)> {
    if let Some(p) = explicit {
        let count = pool.import_omp(p).await?;
        return Ok((p.to_path_buf(), count));
    }
    let home = dirs::home_dir()
        .ok_or_else(|| GatewayError::cli("cannot locate home directory; pass --db <PATH>"))?;
    let candidates = [
        home.join(".omp").join("agent").join("agent.db"),
        home.join(".omp").join("agent").join("models.db"),
    ];
    let mut last_err = String::new();
    for path in candidates {
        if !path.exists() {
            continue;
        }
        match pool.import_omp(&path).await {
            Ok(count) => return Ok((path, count)),
            Err(err) => last_err = err.to_string(),
        }
    }
    if last_err.is_empty() {
        Err(GatewayError::cli(
            "could not find ~/.omp/agent/agent.db or ~/.omp/agent/models.db; pass --db <PATH>",
        ))
    } else {
        Err(GatewayError::cli(format!(
            "{last_err} (pass --db <PATH> to specify another database)"
        )))
    }
}

async fn serve(args: ServeArgs, db_args: &DbArgs) -> Result<ExitCode> {
    let (home, cfg, pool) = open_context(db_args).await?;
    let catalog = ModelCatalog::from_config(&cfg);

    let gateway_token = if args.no_auth {
        None
    } else {
        Some(token::load_or_create(&home, false)?)
    };

    let (clients, _reloader) = if let Some(ref clients_path) = args.clients {
        let master_slice: Vec<String> = gateway_token.iter().cloned().collect();
        let table = Arc::new(ClientTable::new(pool.clone(), &master_slice));
        let initial_text = match fs::read_to_string(clients_path) {
            Ok(text) => {
                match table.reload_text(&text) {
                    Ok(n) => {
                        tracing::info!(path = %clients_path.display(), clients = n, "loaded clients.json")
                    }
                    Err(err) => {
                        tracing::warn!(path = %clients_path.display(), %err, "initial clients.json invalid; refusing all client tokens until fixed")
                    }
                }
                Some(text)
            }
            Err(err) => {
                tracing::warn!(path = %clients_path.display(), %err, "could not read clients.json; refusing all client tokens until available");
                None
            }
        };
        let handle = table.spawn_reloader(clients_path.clone(), initial_text);
        (Some(table), Some(handle))
    } else {
        (None, None)
    };

    let state = Arc::new(GatewayState {
        pool,
        catalog,
        gateway_token,
        clients,
        no_auth: args.no_auth,
        trust_proxy_headers: args.trust_proxy_headers,
        version: env!("CARGO_PKG_VERSION"),
    });

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(&args.bind)
        .await
        .map_err(|e| GatewayError::io(format!("bind {}", args.bind), e))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| GatewayError::io("local_addr", e))?;

    tracing::info!(addr = %local_addr, no_auth = args.no_auth, "noruma-auth-gateway listening");
    eprintln!("noruma-auth-gateway listening on http://{local_addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| GatewayError::io("server error", e))?;

    Ok(ExitCode::SUCCESS)
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("received Ctrl-C; shutting down");
}

fn format_resets_in(resets_at_ms: Option<i64>, now_ms: i64) -> String {
    let Some(at) = resets_at_ms else {
        return "-".to_owned();
    };
    let rem_secs = (at - now_ms) / 1000;
    if rem_secs <= 0 {
        return "now".to_owned();
    }
    let days = rem_secs / 86_400;
    let hours = (rem_secs % 86_400) / 3600;
    let mins = (rem_secs % 3600) / 60;
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {mins}m")
    } else if mins > 0 {
        format!("{mins}m")
    } else {
        format!("{rem_secs}s")
    }
}

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;

    use super::*;

    fn parse(args: &[&str]) -> std::result::Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("noruma-auth-gateway").chain(args.iter().copied()))
    }

    fn err_kind(args: &[&str]) -> ErrorKind {
        parse(args).unwrap_err().kind()
    }

    #[test]
    fn format_resets_in_buckets() {
        let f = |at: Option<i64>| format_resets_in(at, 0);
        assert_eq!(f(None), "-");
        assert_eq!(f(Some(0)), "now");
        assert_eq!(f(Some(-5_000)), "now");
        assert_eq!(f(Some(999)), "now");
        assert_eq!(f(Some(45_000)), "45s");
        assert_eq!(f(Some(59_999)), "59s");
        assert_eq!(f(Some(90_000)), "1m");
        assert_eq!(f(Some(3_600_000)), "1h 0m");
        assert_eq!(f(Some(3_660_000)), "1h 1m");
        assert_eq!(f(Some(86_400_000)), "1d 0h");
        assert_eq!(f(Some(86_400_000 + 7_200_000)), "1d 2h");
        assert_eq!(format_resets_in(Some(1_045_000), 1_000_000), "45s");
    }

    #[test]
    fn serve_defaults_and_conflicts() {
        let Command::Serve(s) = parse(&["serve"]).unwrap().command else {
            panic!("expected serve");
        };
        assert_eq!(s.bind, "127.0.0.1:4000");
        assert!(!s.no_auth);
        assert!(s.clients.is_none());
        assert!(!s.trust_proxy_headers);

        assert_eq!(
            err_kind(&["serve", "--no-auth", "--clients", "c.json"]),
            ErrorKind::ArgumentConflict
        );

        let Command::Serve(s) = parse(&["serve", "--bind", "0.0.0.0:1", "--trust-proxy-headers"])
            .unwrap()
            .command
        else {
            panic!("expected serve");
        };
        assert_eq!(s.bind, "0.0.0.0:1");
        assert!(s.trust_proxy_headers);
    }

    #[test]
    fn provider_arg_value_names() {
        let Command::Login(l) = parse(&["login", "openai-codex", "--device"])
            .unwrap()
            .command
        else {
            panic!("expected login");
        };
        assert!(matches!(l.provider, ProviderArg::OpenaiCodex));
        assert!(l.device);

        let Command::Login(l) = parse(&["login", "anthropic"]).unwrap().command else {
            panic!("expected login");
        };
        assert!(matches!(l.provider, ProviderArg::Anthropic));
        assert!(!l.device);

        assert_eq!(
            err_kind(&["login", "openai_codex"]),
            ErrorKind::InvalidValue
        );
        assert_eq!(err_kind(&["login", "foo"]), ErrorKind::InvalidValue);
        assert_eq!(err_kind(&["login"]), ErrorKind::MissingRequiredArgument);

        assert_eq!(
            ProviderArg::Anthropic.to_provider(),
            AuthProvider::Anthropic
        );
        assert_eq!(
            ProviderArg::OpenaiCodex.to_provider(),
            AuthProvider::OpenAiCodex
        );
        assert_eq!(ProviderArg::Anthropic.to_provider().as_str(), "anthropic");
        assert_eq!(
            ProviderArg::OpenaiCodex.to_provider().as_str(),
            "openai-codex"
        );
    }

    #[test]
    fn global_db_args_parse_before_and_after_subcommand() {
        let cli = parse(&["--db-backend", "postgres", "--db-url", "u", "accounts"]).unwrap();
        assert!(matches!(cli.command, Command::Accounts(_)));
        let o = cli.db.to_overlay();
        assert_eq!(o.backend, Some(DbBackend::Postgres));
        assert_eq!(o.url.as_deref(), Some("u"));
        assert!(o.path.is_none());
        assert!(o.schema.is_none());
        assert!(o.host.is_none());
        assert!(o.password.is_none());
        assert!(o.max_connections.is_none());

        let cli = parse(&[
            "accounts",
            "--db-backend",
            "sqlite",
            "--db-schema",
            "s",
            "--db-path",
            "p",
        ])
        .unwrap();
        let o = cli.db.to_overlay();
        assert_eq!(o.backend, Some(DbBackend::Sqlite));
        assert_eq!(o.schema.as_deref(), Some("s"));
        assert_eq!(o.path.as_deref(), Some(Path::new("p")));
        assert!(o.url.is_none());

        assert!(parse(&["--db-backend", "mysql", "accounts"]).is_err());
    }

    #[test]
    fn subcommand_flags() {
        let Command::Usage(u) = parse(&["usage", "--refresh", "--json", "--provider", "anthropic"])
            .unwrap()
            .command
        else {
            panic!("expected usage");
        };
        assert!(u.refresh && u.json);
        assert!(matches!(u.provider, Some(ProviderArg::Anthropic)));

        let Command::Check(c) = parse(&["check", "--strict"]).unwrap().command else {
            panic!("expected check");
        };
        assert!(c.strict && !c.json);

        let Command::Token(t) = parse(&["token", "--regenerate", "--json"]).unwrap().command else {
            panic!("expected token");
        };
        assert!(t.regenerate && t.json);

        let Command::Clients(c) = parse(&["clients", "hash", "tok"]).unwrap().command else {
            panic!("expected clients");
        };
        let ClientsCommand::Hash { token } = c.command;
        assert_eq!(token, "tok");

        let Command::Logout(l) = parse(&["logout", "anthropic", "a@b.c"]).unwrap().command else {
            panic!("expected logout");
        };
        assert!(matches!(l.provider, ProviderArg::Anthropic));
        assert_eq!(l.target, "a@b.c");

        let Command::ImportOmp(i) = parse(&["import-omp", "--db", "/x"]).unwrap().command else {
            panic!("expected import-omp");
        };
        assert_eq!(i.db.as_deref(), Some(Path::new("/x")));

        assert!(matches!(
            parse(&["status", "--json"]).unwrap().command,
            Command::Status(StatusArgs { json: true })
        ));
        assert_eq!(err_kind(&["bogus"]), ErrorKind::InvalidSubcommand);
    }
}
