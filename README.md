# robo_mold_engine

Engine of **robo mold** (SketchUp plugin by Robo Tools), written in Rust with no external crates. SketchUp starts it from the `bin` folder inside the plugin's `.rbz` and talks to it on a loopback socket (protocol in the header of `src/main.rs`). Open source, Apache License 2.0. Build: `cargo build --release`. Plugin and downloads: https://roboorto2018.github.io/robo3d/
