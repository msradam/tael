# tael

Turn a plain-language request into a shell command, using a local Granite 350M
model. No cloud, no server, no daemon: the model is loaded into memory for the
length of the process and inference runs on CPU through llama.cpp. It is meant
for driving everyday command-line tools (ffmpeg, yt-dlp, ImageMagick, tar, and
friends) on modest hardware.

The generated command is always shown before it runs, and anything that looks
destructive requires an explicit confirmation.

## Install

Requires a Rust toolchain, a C/C++ compiler, and CMake (to build the bundled
llama.cpp).

```sh
git clone https://github.com/msradam/tael
cd tael
cargo build --release
```

The binary is at `target/release/tael`.

To build with GPU offload, enable a backend feature: `--features metal`,
`--features cuda`, or `--features vulkan`.

## Model

Download a quantized Granite 350M GGUF into the cache directory tael reads from:

```sh
./scripts/fetch-model.sh
```

This fetches `granite-4.0-350m-Q4_K_M.gguf` (about 240 MB) from
[ibm-granite/granite-4.0-350m-GGUF](https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF).
Set `TAEL_QUANT` to pick another quant (`Q5_K_M`, `Q6_K`, `Q8_0`, ...).

## Usage

One-shot:

```sh
tael "convert clip.gif to mp4"
```

```
$ ffmpeg -i clip.gif -movflags faststart -pix_fmt yuv420p -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" clip.mp4
run? [Y/n]
```

REPL (no arguments):

```sh
tael
```

```
tael> download the audio from https://youtu.be/abc as mp3
tael> :quit
```

Flags:

- `-y, --yes` run without confirmation (destructive commands still prompt)
- `-n, --dry-run` print the command, never run it
- `-m, --model <path>` use a specific GGUF file
- `--temp <f>` sampling temperature (`0` is deterministic)
- `--max-tokens <n>`, `--ctx <n>` generation and context limits

## Configuration

Model resolution order:

1. `--model <path>`
2. `TAEL_MODEL` environment variable
3. `granite-4.0-350m-Q4_K_M.gguf` in the cache directory
4. the first `*.gguf` found in the cache directory

The cache directory is `~/Library/Caches/tael` on macOS and
`${XDG_CACHE_HOME:-~/.cache}/tael` on Linux.

## License

MIT
