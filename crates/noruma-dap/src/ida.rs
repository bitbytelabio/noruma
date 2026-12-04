//! The IDAPython export script that writes symbol maps for `load_symbols`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{DapError, Result};

/// `noruma_export_symbols(path)`: writes a `noruma-symbols/1` map of the open IDB.
pub const EXPORT_SYMBOLS_PY: &str = include_str!("../ida/export_symbols.py");

/// Directory under `home` holding the script and exported maps.
pub fn dap_dir(home: &Path) -> PathBuf {
    home.join("dap")
}

/// Writes the script to `$NORUMA_HOME/dap/export_symbols.py`.
pub fn install() -> Result<PathBuf> {
    install_in(&noruma_llm::credentials::noruma_home())
}

/// Writes the script under `home`, rewriting it only when its content differs.
pub fn install_in(home: &Path) -> Result<PathBuf> {
    let path = dap_dir(home).join("export_symbols.py");
    if fs::read_to_string(&path).is_ok_and(|c| c == EXPORT_SYMBOLS_PY) {
        return Ok(path);
    }
    let write = || -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(&path, EXPORT_SYMBOLS_PY)
    };
    write().map_err(|source| DapError::WriteFile {
        path: path.clone(),
        source,
    })?;
    Ok(path)
}

/// The `ida_setup` instructions for a script installed at `script` with maps under `dir`.
pub fn setup_text(script: &Path, dir: &Path) -> String {
    let (script, dir) = (script.display(), dir.display());
    format!(
        "IDA symbol export script: {script}\nIn IDA (mcp__ida__execute_python):\n  exec(open(\"{script}\").read()); noruma_export_symbols(\"{dir}/<module>.symbols.json\")\nThen: Debug load_symbols {{path:\"{dir}/<module>.symbols.json\"}} after launch/attach."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installs_script_and_describes_it() {
        let home = std::env::temp_dir().join(format!("noruma-dap-ida-{}", std::process::id()));
        let path = install_in(&home).expect("install");
        assert_eq!(path, home.join("dap/export_symbols.py"));
        assert_eq!(fs::read_to_string(&path).expect("read"), EXPORT_SYMBOLS_PY);
        assert_eq!(install_in(&home).expect("reinstall"), path);
        let text = setup_text(&path, &dap_dir(&home));
        let _ = fs::remove_dir_all(&home);
        assert!(text.starts_with(&format!("IDA symbol export script: {}\n", path.display())));
        assert!(text.ends_with("<module>.symbols.json\"} after launch/attach."));
    }
}
