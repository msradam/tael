use std::io::{self, Write};
use std::process::Command;

use anyhow::{Context, Result};

const DANGER: &[&str] = &[
    "rm -rf /",
    "rm -rf ~",
    "rm -rf .*",
    "mkfs",
    "dd if=",
    ":(){",
    "> /dev/sd",
    "> /dev/disk",
    "chmod -r 000",
    "shutdown",
    "reboot",
    "halt",
    "> /dev/null 2>&1 &",
];

/// Print the command, then run it according to the confirmation policy.
/// Dangerous-looking commands always require an explicit `y`, even with `auto_yes`.
pub fn handle(cmd: &str, auto_yes: bool, dry_run: bool) -> Result<()> {
    println!("\x1b[1m$ {cmd}\x1b[0m");

    if dry_run {
        return Ok(());
    }

    let dangerous = is_dangerous(cmd);
    if dangerous {
        eprintln!("\x1b[31m!\x1b[0m this command looks destructive");
    }

    if (!auto_yes || dangerous) && !confirm(dangerous)? {
        eprintln!("skipped");
        return Ok(());
    }

    run(cmd)
}

pub fn is_dangerous(cmd: &str) -> bool {
    let lower = cmd.to_lowercase();
    DANGER.iter().any(|p| lower.contains(p))
}

fn confirm(dangerous: bool) -> Result<bool> {
    let prompt = if dangerous {
        "run anyway? [y/N] "
    } else {
        "run? [Y/n] "
    };
    eprint!("{prompt}");
    io::stderr().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let input = input.trim().to_lowercase();

    if dangerous {
        Ok(matches!(input.as_str(), "y" | "yes"))
    } else {
        Ok(matches!(input.as_str(), "" | "y" | "yes"))
    }
}

fn run(cmd: &str) -> Result<()> {
    let status = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .status()
        .with_context(|| format!("failed to run: {cmd}"))?;
    if !status.success() {
        if let Some(code) = status.code() {
            eprintln!("(exited with status {code})");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_destructive_commands() {
        assert!(is_dangerous("rm -rf / "));
        assert!(is_dangerous("sudo rm -rf ~"));
        assert!(is_dangerous("dd if=/dev/zero of=/dev/sda"));
    }

    #[test]
    fn allows_ordinary_commands() {
        assert!(!is_dangerous("ffmpeg -i a.gif a.mp4"));
        assert!(!is_dangerous("tar -czf src.tar.gz src"));
        assert!(!is_dangerous("yt-dlp -x --audio-format mp3 https://youtu.be/abc"));
    }
}
