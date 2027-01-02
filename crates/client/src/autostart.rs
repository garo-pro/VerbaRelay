//! Starting the client with the user session.
//!
//! * Windows: `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`
//! * macOS: `~/Library/LaunchAgents/com.verbarelay.client.plist`
//! * Linux desktops: `~/.config/autostart/verbarelay-client.desktop`
//! * Headless Linux: use the systemd user unit from `packaging/systemd/` instead.

use anyhow::Context;

#[cfg(not(target_os = "macos"))]
const NAME: &str = "verbarelay-client";

/// Registers the current executable for autostart (idempotent).
pub fn enable() -> anyhow::Result<()> {
    let exe = std::env::current_exe().context("locating the executable")?;
    platform::enable(&exe)
}

/// Removes the autostart entry.
pub fn disable() -> anyhow::Result<()> {
    platform::disable()
}

#[cfg(windows)]
mod platform {
    use super::NAME;
    use std::path::Path;
    use winreg::RegKey;
    use winreg::enums::{HKEY_CURRENT_USER, KEY_SET_VALUE};

    const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";

    pub fn enable(exe: &Path) -> anyhow::Result<()> {
        let key = RegKey::predef(HKEY_CURRENT_USER).open_subkey_with_flags(RUN_KEY, KEY_SET_VALUE)?;
        key.set_value(NAME, &format!("\"{}\"", exe.display()))?;
        Ok(())
    }

    pub fn disable() -> anyhow::Result<()> {
        let key = RegKey::predef(HKEY_CURRENT_USER).open_subkey_with_flags(RUN_KEY, KEY_SET_VALUE)?;
        let _ = key.delete_value(NAME);
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::path::{Path, PathBuf};

    const LABEL: &str = "com.verbarelay.client";

    fn agent_file() -> Option<PathBuf> {
        directories::BaseDirs::new().map(|d| {
            d.home_dir()
                .join("Library")
                .join("LaunchAgents")
                .join(format!("{LABEL}.plist"))
        })
    }

    fn xml_escape(text: &str) -> String {
        text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
    }

    /// A launch agent that starts the client once when the user logs in. launchd
    /// does not restart it: quitting from the menu bar icon stays quit.
    pub fn plist(exe: &Path) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <false/>
    <key>LimitLoadToSessionType</key>
    <string>Aqua</string>
    <key>ProcessType</key>
    <string>Interactive</string>
</dict>
</plist>
"#,
            xml_escape(&exe.to_string_lossy())
        )
    }

    pub fn enable(exe: &Path) -> anyhow::Result<()> {
        // An app started from a quarantined download runs from a random, temporary
        // copy (App Translocation); an agent pointing there would break.
        if exe.to_string_lossy().contains("/AppTranslocation/") {
            tracing::warn!("not registering autostart: move VerbaRelay to the Applications folder first");
            return Ok(());
        }
        let Some(file) = agent_file() else { return Ok(()) };
        let contents = plist(exe);
        // Written only when it changes, e.g. after the app was moved. launchd reads
        // it at the next login, so nothing is started twice now.
        if std::fs::read_to_string(&file).ok().as_deref() != Some(contents.as_str()) {
            if let Some(parent) = file.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&file, contents)?;
        }
        Ok(())
    }

    pub fn disable() -> anyhow::Result<()> {
        if let Some(file) = agent_file() {
            let _ = std::fs::remove_file(file);
        }
        Ok(())
    }
}

#[cfg(all(not(windows), not(target_os = "macos")))]
mod platform {
    use super::NAME;
    use std::path::{Path, PathBuf};

    fn desktop_file() -> Option<PathBuf> {
        directories::BaseDirs::new().map(|d| d.config_dir().join("autostart").join(format!("{NAME}.desktop")))
    }

    pub fn enable(exe: &Path) -> anyhow::Result<()> {
        // Only desktop sessions read autostart entries; headless machines use systemd.
        if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
            return Ok(());
        }
        let Some(file) = desktop_file() else { return Ok(()) };
        let contents = format!(
            "[Desktop Entry]\nType=Application\nName=VerbaRelay client\nComment=Transcribes audio for a VerbaRelay server\nExec=\"{}\"\nTerminal=false\nNoDisplay=true\nX-GNOME-Autostart-enabled=true\n",
            exe.display()
        );
        if std::fs::read_to_string(&file).ok().as_deref() != Some(contents.as_str()) {
            if let Some(parent) = file.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&file, contents)?;
        }
        Ok(())
    }

    pub fn disable() -> anyhow::Result<()> {
        if let Some(file) = desktop_file() {
            let _ = std::fs::remove_file(file);
        }
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    #[test]
    fn launch_agent_names_the_executable() {
        let plist = super::platform::plist(std::path::Path::new(
            "/Applications/VerbaRelay.app/Contents/MacOS/verbarelay-client",
        ));
        assert!(plist.contains("<string>/Applications/VerbaRelay.app/Contents/MacOS/verbarelay-client</string>"));
        assert!(plist.contains("<key>RunAtLoad</key>"));
    }
}
