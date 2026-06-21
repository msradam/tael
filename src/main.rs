mod engine;
mod exec;
mod prompt;

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Parser;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;

use engine::{Engine, EngineConfig};

/// Natural language to a CLI command, powered by a local Granite 350M model.
#[derive(Parser, Debug)]
#[command(name = "tael", version, about)]
struct Cli {
    /// The request in plain language. With no request, tael starts a REPL.
    #[arg(trailing_var_arg = true)]
    request: Vec<String>,

    /// Path to the GGUF model (overrides TAEL_MODEL and the cache location).
    #[arg(short, long)]
    model: Option<PathBuf>,

    /// Run the generated command without asking for confirmation.
    #[arg(short = 'y', long)]
    yes: bool,

    /// Print the generated command but never run it.
    #[arg(short = 'n', long = "dry-run")]
    dry_run: bool,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 160)]
    max_tokens: i32,

    /// Sampling temperature (0 keeps generation deterministic).
    #[arg(long, default_value_t = 0.0)]
    temp: f32,

    /// Context window size in tokens.
    #[arg(long, default_value_t = 2048)]
    ctx: u32,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let model_path = resolve_model(cli.model.clone())?;
    eprintln!("loading {} ...", model_path.display());
    let engine = Engine::load(&EngineConfig {
        model_path,
        n_ctx: cli.ctx,
        max_tokens: cli.max_tokens,
        temperature: cli.temp,
    })?;

    if cli.request.is_empty() {
        repl(&engine, &cli)
    } else {
        let request = cli.request.join(" ");
        run_once(&engine, &request, cli.yes, cli.dry_run)
    }
}

fn run_once(engine: &Engine, request: &str, yes: bool, dry_run: bool) -> Result<()> {
    let raw = engine.generate(request)?;
    let cmd = prompt::extract_command(&raw);
    if cmd.is_empty() {
        bail!("the model did not produce a command");
    }
    exec::handle(&cmd, yes, dry_run)
}

fn repl(engine: &Engine, cli: &Cli) -> Result<()> {
    println!("tael — describe what you want. :help for commands, :quit to exit.");
    let mut rl = DefaultEditor::new()?;
    let mut dry_run = cli.dry_run;

    loop {
        match rl.readline("tael> ") {
            Ok(line) => {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let _ = rl.add_history_entry(line);

                match line {
                    ":quit" | ":q" | ":exit" => break,
                    ":help" | ":h" => {
                        print_help();
                        continue;
                    }
                    ":dry" => {
                        dry_run = !dry_run;
                        println!("dry-run {}", if dry_run { "on" } else { "off" });
                        continue;
                    }
                    _ => {}
                }

                match engine.generate(line) {
                    Ok(raw) => {
                        let cmd = prompt::extract_command(&raw);
                        if cmd.is_empty() {
                            eprintln!("(no command produced)");
                        } else if let Err(e) = exec::handle(&cmd, cli.yes, dry_run) {
                            eprintln!("error: {e:#}");
                        }
                    }
                    Err(e) => eprintln!("error: {e:#}"),
                }
            }
            Err(ReadlineError::Interrupted | ReadlineError::Eof) => break,
            Err(e) => {
                eprintln!("error: {e:#}");
                break;
            }
        }
    }
    Ok(())
}

fn print_help() {
    println!(
        "  describe a task to get a shell command, e.g. \"convert clip.gif to mp4\"\n  \
         :dry    toggle dry-run (print command without running)\n  \
         :help   show this help\n  \
         :quit   exit"
    );
}

fn resolve_model(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if path.exists() {
            return Ok(path);
        }
        bail!("model file not found: {}", path.display());
    }

    if let Ok(env) = std::env::var("TAEL_MODEL") {
        let path = PathBuf::from(&env);
        if path.exists() {
            return Ok(path);
        }
        bail!("TAEL_MODEL points to a missing file: {env}");
    }

    let dir = model_dir()?;
    let default = dir.join("granite-4.0-350m-Q4_K_M.gguf");
    if default.exists() {
        return Ok(default);
    }

    if let Ok(entries) = std::fs::read_dir(&dir) {
        let mut ggufs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
            .collect();
        ggufs.sort();
        if let Some(path) = ggufs.into_iter().next() {
            return Ok(path);
        }
    }

    bail!(
        "no model found in {}.\n\
         Run scripts/fetch-model.sh to download one, set TAEL_MODEL=/path/to/model.gguf, or pass --model.",
        dir.display()
    )
}

fn model_dir() -> Result<PathBuf> {
    let base = dirs::cache_dir().context("could not determine the cache directory")?;
    Ok(base.join("tael"))
}
