pub const SYSTEM_PROMPT: &str = "You translate a user request into one shell command that uses common command-line tools \
(ffmpeg, yt-dlp, ImageMagick's convert, curl, wget, tar, zip, unzip, rsync, sox, pandoc, git, and standard Unix utilities). \
Rules: output ONLY the command on a single line; no explanation, no comments, no markdown, no backticks; \
derive file names from the request; prefer widely available tools and safe flags. \
If the request cannot be expressed as a shell command, output: echo \"cannot do that\".";

const EXAMPLES: &[(&str, &str)] = &[
    (
        "convert clip.gif to mp4",
        "ffmpeg -i clip.gif -movflags faststart -pix_fmt yuv420p -vf \"scale=trunc(iw/2)*2:trunc(ih/2)*2\" clip.mp4",
    ),
    (
        "download the audio from https://youtu.be/abc as mp3",
        "yt-dlp -x --audio-format mp3 https://youtu.be/abc",
    ),
    ("resize photo.png to 800px wide", "convert photo.png -resize 800x photo_800.png"),
    ("extract one frame per second from video.mp4", "ffmpeg -i video.mp4 -vf fps=1 frame_%04d.png"),
    ("make a gzip tarball of the src folder", "tar -czf src.tar.gz src"),
];

/// Build the Granite chat-formatted prompt for a request, including the system
/// message and few-shot examples. The format and special tokens match
/// ibm-granite/granite-4.0-350m (add_bos is false; roles are wrapped in
/// `<|start_of_role|>...<|end_of_role|>` and turns end with `<|end_of_text|>`).
pub fn build_prompt(request: &str) -> String {
    let mut s = String::new();
    push_turn(&mut s, "system", SYSTEM_PROMPT);
    for (user, cmd) in EXAMPLES {
        push_turn(&mut s, "user", user);
        push_turn(&mut s, "assistant", cmd);
    }
    push_turn(&mut s, "user", request);
    s.push_str("<|start_of_role|>assistant<|end_of_role|>");
    s
}

fn push_turn(s: &mut String, role: &str, content: &str) {
    s.push_str("<|start_of_role|>");
    s.push_str(role);
    s.push_str("<|end_of_role|>");
    s.push_str(content);
    s.push_str("<|end_of_text|>\n");
}

/// Reduce raw model output to a single runnable command line: strip markdown
/// fences and shell prompt markers, then take the first non-empty line.
pub fn extract_command(raw: &str) -> String {
    let mut text = raw.trim();

    if let Some(after) = text.strip_prefix("```") {
        text = after.split_once('\n').map_or("", |(_, rest)| rest);
    }
    if let Some((before, _)) = text.split_once("```") {
        text = before;
    }

    for line in text.lines() {
        let line = line.trim();
        let line = line
            .strip_prefix("$ ")
            .or_else(|| line.strip_prefix("# "))
            .unwrap_or(line);
        if !line.is_empty() {
            return line.to_string();
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_has_granite_markers_and_request() {
        let p = build_prompt("zip the logs folder");
        assert!(p.contains("<|start_of_role|>system<|end_of_role|>"));
        assert!(p.contains("zip the logs folder"));
        assert!(p.trim_end().ends_with("<|start_of_role|>assistant<|end_of_role|>"));
    }

    #[test]
    fn prompt_includes_few_shot_examples() {
        let p = build_prompt("anything");
        assert!(p.contains("ffmpeg -i clip.gif"));
    }

    #[test]
    fn extract_plain_command() {
        assert_eq!(extract_command("ffmpeg -i a.gif a.mp4"), "ffmpeg -i a.gif a.mp4");
    }

    #[test]
    fn extract_trims_whitespace_and_blank_lines() {
        assert_eq!(extract_command("\n\n  tar -czf x.tgz x  \n"), "tar -czf x.tgz x");
    }

    #[test]
    fn extract_strips_code_fence() {
        let raw = "```sh\nconvert a.png -resize 50% b.png\n```";
        assert_eq!(extract_command(raw), "convert a.png -resize 50% b.png");
    }

    #[test]
    fn extract_strips_shell_prompt_marker() {
        assert_eq!(extract_command("$ ls -la"), "ls -la");
    }

    #[test]
    fn extract_takes_first_line_only() {
        assert_eq!(extract_command("ls -la\nrm -rf /"), "ls -la");
    }

    #[test]
    fn extract_empty_on_blank() {
        assert_eq!(extract_command("   \n  "), "");
    }
}
