//! Read support for documents and containers: PDF and DOCX text, zip/tar archives, SQLite.

use std::io::Read as _;
use std::path::Path;

#[cfg(feature = "doc-readers")]
use crate::error::{Result, ToolError};

/// Container formats Read can look inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Container {
    Zip,
    Tar,
    TarGz,
    Sqlite,
}

/// Identifies a container by magic bytes (and extension for plain tar).
pub(crate) fn container_kind(path: &Path, head: &[u8]) -> Option<Container> {
    if head.starts_with(b"PK\x03\x04") || head.starts_with(b"PK\x05\x06") {
        return Some(Container::Zip);
    }
    if head.starts_with(b"SQLite format 3\0") {
        return Some(Container::Sqlite);
    }
    let name = path.to_string_lossy().to_ascii_lowercase();
    if head.starts_with(&[0x1f, 0x8b]) && (name.ends_with(".tar.gz") || name.ends_with(".tgz")) {
        return Some(Container::TarGz);
    }
    if head.len() > 262 && &head[257..262] == b"ustar" {
        return Some(Container::Tar);
    }
    None
}

/// Largest decompressed archive member or DOCX body Read will inflate.
#[cfg(feature = "doc-readers")]
pub(crate) const MAX_EXPANDED_BYTES: u64 = 32 * 1024 * 1024;
/// Largest decompressed gzip stream Read will scan when inspecting a `.tar.gz`/`.tgz`.
#[cfg(feature = "doc-readers")]
const MAX_GZIP_STREAM_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of archive entries listed by `list`.
#[cfg(feature = "doc-readers")]
const MAX_ARCHIVE_ENTRIES: usize = 10_000;
/// Budget for PDF extraction and SQLite queries.
#[cfg(feature = "doc-readers")]
pub(crate) const DOC_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Reads at most [`MAX_EXPANDED_BYTES`]; larger content is an error, not an allocation.
#[cfg(feature = "doc-readers")]
fn read_capped(r: &mut dyn std::io::Read, what: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    r.take(MAX_EXPANDED_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| ToolError::Document(e.to_string()))?;
    if buf.len() as u64 > MAX_EXPANDED_BYTES {
        return Err(ToolError::Document(format!(
            "{what} expands beyond {} MiB; not read",
            MAX_EXPANDED_BYTES / (1024 * 1024)
        )));
    }
    Ok(buf)
}

#[cfg(feature = "doc-readers")]
mod imp {
    use std::fmt::Write as _;
    use std::io::Cursor;

    use crate::error::{Result, ToolError};

    use super::{
        Container, DOC_TIMEOUT, MAX_ARCHIVE_ENTRIES, MAX_GZIP_STREAM_BYTES, Path, read_capped,
    };

    fn zip_archive(data: &[u8]) -> Result<zip::ZipArchive<Cursor<&[u8]>>> {
        zip::ZipArchive::new(Cursor::new(data))
            .map_err(|e| ToolError::Document(format!("invalid zip: {e}")))
    }

    /// `{size}\t{member}` per archive entry.
    pub(crate) fn list(kind: Container, data: &[u8]) -> Result<String> {
        let mut out = String::new();
        match kind {
            Container::Zip => {
                let mut z = zip_archive(data)?;
                let total = z.len();
                let limit = total.min(MAX_ARCHIVE_ENTRIES);
                for i in 0..limit {
                    let f = z
                        .by_index(i)
                        .map_err(|e| ToolError::Document(e.to_string()))?;
                    let name = f
                        .name()
                        .map(std::borrow::Cow::into_owned)
                        .unwrap_or_else(|_| "?".into());
                    let _ = writeln!(out, "{}\t{name}", f.size());
                }
                if total > limit {
                    let _ = writeln!(out, "… ({} more entries)", total - limit);
                }
            }
            Container::Tar | Container::TarGz => {
                let mut count = 0usize;
                let mut truncated = false;
                for_each_tar(kind, data, |name, size, _| {
                    if count >= MAX_ARCHIVE_ENTRIES {
                        truncated = true;
                        return Ok(true);
                    }
                    let _ = writeln!(out, "{size}\t{name}");
                    count += 1;
                    Ok(false)
                })?;
                if truncated {
                    let _ = writeln!(out, "… (truncated after {MAX_ARCHIVE_ENTRIES} entries)");
                }
            }
            Container::Sqlite => return Err(ToolError::Document("not an archive".into())),
        }
        Ok(out)
    }

    fn for_each_tar(
        kind: Container,
        data: &[u8],
        mut f: impl FnMut(&str, u64, &mut dyn std::io::Read) -> Result<bool>,
    ) -> Result<()> {
        use std::io::Read as _;
        let reader: Box<dyn std::io::Read + '_> = match kind {
            Container::TarGz => {
                Box::new(flate2::read::GzDecoder::new(data).take(MAX_GZIP_STREAM_BYTES))
            }
            _ => Box::new(data),
        };
        let mut ar = tar::Archive::new(reader);
        for entry in ar
            .entries()
            .map_err(|e| ToolError::Document(format!("invalid tar: {e}")))?
        {
            let mut e = entry.map_err(|e| ToolError::Document(format!("invalid tar: {e}")))?;
            let name = e
                .path()
                .map_err(|e| ToolError::Document(e.to_string()))?
                .to_string_lossy()
                .into_owned();
            let size = e.size();
            if f(&name, size, &mut e)? {
                break;
            }
        }
        Ok(())
    }

    /// Bytes of `member` inside the archive.
    pub(crate) fn member(kind: Container, data: &[u8], member: &str) -> Result<Vec<u8>> {
        let member = member.trim_start_matches('/');
        match kind {
            Container::Zip => {
                let mut z = zip_archive(data)?;
                let mut f = z
                    .by_name(member)
                    .map_err(|_| ToolError::Document(format!("no member {member:?} in archive")))?;
                read_capped(&mut f, member)
            }
            Container::Tar | Container::TarGz => {
                let mut found = None;
                for_each_tar(kind, data, |name, _, r| {
                    if name.trim_start_matches("./") == member {
                        found = Some(read_capped(r, member)?);
                        return Ok(true);
                    }
                    Ok(false)
                })?;
                found.ok_or_else(|| ToolError::Document(format!("no member {member:?} in archive")))
            }
            Container::Sqlite => Err(ToolError::Document("not an archive".into())),
        }
    }

    /// Paragraph text of a DOCX, or `None` when the zip is not a Word document.
    pub(crate) fn docx_text(data: &[u8]) -> Option<Result<String>> {
        let mut z = zip_archive(data).ok()?;
        let mut f = z.by_name("word/document.xml").ok()?;
        let xml = match read_capped(&mut f, "word/document.xml") {
            Ok(b) => String::from_utf8_lossy(&b).into_owned(),
            Err(e) => return Some(Err(e)),
        };
        Some(docx_xml_text(&xml))
    }

    fn docx_xml_text(xml: &str) -> Result<String> {
        use quick_xml::Reader;
        use quick_xml::events::Event;
        let mut r = Reader::from_str(xml);
        let mut out = String::new();
        let mut in_text = false;
        loop {
            match r
                .read_event()
                .map_err(|e| ToolError::Document(format!("invalid DOCX XML: {e}")))?
            {
                Event::Start(e) if e.name().as_ref() == "w:t" => in_text = true,
                Event::End(e) if e.name().as_ref() == "w:t" => in_text = false,
                Event::End(e) if e.name().as_ref() == "w:p" => out.push('\n'),
                Event::Empty(e) => match e.name().as_ref() {
                    "w:tab" => out.push('\t'),
                    "w:br" | "w:p" => out.push('\n'),
                    _ => {}
                },
                Event::Text(t) if in_text => out.push_str(&t),
                Event::GeneralRef(g) if in_text => {
                    if let Ok(Some(c)) = g.resolve_char_ref() {
                        out.push(c);
                    } else {
                        out.push_str(match &*g.into_inner() {
                            "lt" => "<",
                            "gt" => ">",
                            "amp" => "&",
                            "apos" => "'",
                            "quot" => "\"",
                            _ => "",
                        });
                    }
                }
                Event::Eof => break,
                _ => {}
            }
        }
        Ok(out.trim_end_matches('\n').to_owned())
    }

    /// Text of a PDF. Extraction runs on a blocking thread with a hard timeout, which also
    /// contains a panic from malformed input to that thread.
    pub(crate) async fn pdf_text(data: Vec<u8>) -> Result<String> {
        match tokio::time::timeout(
            DOC_TIMEOUT,
            tokio::task::spawn_blocking(move || pdf_extract::extract_text_from_mem(&data)),
        )
        .await
        {
            Ok(Ok(Ok(t))) => Ok(t),
            Ok(Ok(Err(e))) => Err(ToolError::Document(format!(
                "PDF text extraction failed: {e}"
            ))),
            Ok(Err(_)) => Err(ToolError::Document(
                "PDF text extraction failed: malformed PDF".into(),
            )),
            Err(_) => Err(ToolError::Document(format!(
                "PDF text extraction timed out after {}s",
                DOC_TIMEOUT.as_secs()
            ))),
        }
    }

    async fn connect(path: &Path) -> Result<sqlx::SqliteConnection> {
        use sqlx::Connection as _;
        let opts = sqlx::sqlite::SqliteConnectOptions::new()
            .filename(path)
            .read_only(true);
        sqlx::SqliteConnection::connect_with(&opts)
            .await
            .map_err(|e| ToolError::Document(format!("cannot open SQLite database: {e}")))
    }

    fn quote_ident(name: &str) -> String {
        format!("\"{}\"", name.replace('"', "\"\""))
    }

    async fn timed<T>(fut: impl std::future::Future<Output = Result<T>>) -> Result<T> {
        tokio::time::timeout(DOC_TIMEOUT, fut)
            .await
            .unwrap_or_else(|_| {
                Err(ToolError::Document(format!(
                    "SQLite query timed out after {}s",
                    DOC_TIMEOUT.as_secs()
                )))
            })
    }

    /// `table {name} ({rows} rows)\n  {create sql}` per table.
    pub(crate) async fn sqlite_tables(path: &Path) -> Result<String> {
        timed(sqlite_tables_inner(path)).await
    }

    async fn sqlite_tables_inner(path: &Path) -> Result<String> {
        use sqlx::Row as _;
        let mut conn = connect(path).await?;
        let tables = sqlx::query(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
        )
        .fetch_all(&mut conn)
        .await
        .map_err(|e| ToolError::Document(e.to_string()))?;
        let mut out = String::new();
        for t in tables {
            let name: String = t
                .try_get(0)
                .map_err(|e| ToolError::Document(e.to_string()))?;
            let sql: Option<String> = t
                .try_get(1)
                .map_err(|e| ToolError::Document(e.to_string()))?;
            let rows: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT COUNT(*) FROM {}",
                quote_ident(&name)
            )))
            .fetch_one(&mut conn)
            .await
            .map_err(|e| ToolError::Document(e.to_string()))?;
            let _ = writeln!(
                out,
                "table {name} ({rows} rows)\n  {}",
                sql.unwrap_or_default()
            );
        }
        if out.is_empty() {
            out.push_str("(no tables)\n");
        }
        Ok(out)
    }

    fn cell(row: &sqlx::sqlite::SqliteRow, i: usize) -> String {
        use sqlx::Row as _;
        let v = if let Ok(v) = row.try_get::<Option<i64>, _>(i) {
            v.map(|n| n.to_string())
        } else if let Ok(v) = row.try_get::<Option<f64>, _>(i) {
            v.map(|n| n.to_string())
        } else if let Ok(v) = row.try_get::<Option<String>, _>(i) {
            v
        } else if let Ok(v) = row.try_get::<Option<Vec<u8>>, _>(i) {
            v.map(|b| format!("<blob {} bytes>", b.len()))
        } else {
            Some("?".into())
        };
        let v = v.unwrap_or_else(|| "NULL".into());
        let v = v.replace(['\t', '\n'], " ");
        if v.chars().count() > 200 {
            let cut: String = v.chars().take(200).collect();
            format!("{cut}…")
        } else {
            v
        }
    }

    /// TSV of `limit` rows of `table` starting at `offset`, with a header.
    pub(crate) async fn sqlite_rows(
        path: &Path,
        table: &str,
        offset: i64,
        limit: i64,
    ) -> Result<String> {
        timed(sqlite_rows_inner(path, table, offset, limit)).await
    }

    async fn sqlite_rows_inner(
        path: &Path,
        table: &str,
        offset: i64,
        limit: i64,
    ) -> Result<String> {
        use sqlx::{Column as _, Row as _};
        let mut conn = connect(path).await?;
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} LIMIT ? OFFSET ?",
            quote_ident(table)
        )))
        .bind(limit)
        .bind(offset)
        .fetch_all(&mut conn)
        .await
        .map_err(|e| ToolError::Document(format!("cannot read table {table:?}: {e}")))?;
        let Some(first) = rows.first() else {
            return Ok(format!("(no rows in {table} at offset {offset})"));
        };
        let mut out: String = first
            .columns()
            .iter()
            .map(|c| c.name().to_owned())
            .collect::<Vec<_>>()
            .join("\t");
        out.push('\n');
        for r in &rows {
            let cells: Vec<String> = (0..r.len()).map(|i| cell(r, i)).collect();
            out.push_str(&cells.join("\t"));
            out.push('\n');
        }
        Ok(out)
    }
}

#[cfg(feature = "doc-readers")]
pub(crate) use imp::{docx_text, list, member, pdf_text, sqlite_rows, sqlite_tables};

#[cfg(not(feature = "doc-readers"))]
mod disabled {
    use crate::error::{Result, ToolError};

    use super::{Container, Path};

    const OFF: &str =
        "document readers are disabled (build noruma-tool with the doc-readers feature)";

    pub(crate) fn list(_: Container, _: &[u8]) -> Result<String> {
        Err(ToolError::Document(OFF.into()))
    }
    pub(crate) fn member(_: Container, _: &[u8], _: &str) -> Result<Vec<u8>> {
        Err(ToolError::Document(OFF.into()))
    }
    pub(crate) fn docx_text(_: &[u8]) -> Option<Result<String>> {
        None
    }
    pub(crate) async fn pdf_text(_: Vec<u8>) -> Result<String> {
        Err(ToolError::Document(OFF.into()))
    }
    pub(crate) async fn sqlite_tables(_: &Path) -> Result<String> {
        Err(ToolError::Document(OFF.into()))
    }
    pub(crate) async fn sqlite_rows(_: &Path, _: &str, _: i64, _: i64) -> Result<String> {
        Err(ToolError::Document(OFF.into()))
    }
}

#[cfg(not(feature = "doc-readers"))]
pub(crate) use disabled::{docx_text, list, member, pdf_text, sqlite_rows, sqlite_tables};

/// Reads up to `n` leading bytes of a file.
pub(crate) fn head_bytes(path: &Path, n: usize) -> std::io::Result<Vec<u8>> {
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0; n];
    let mut got = 0;
    while got < n {
        let k = f.read(&mut buf[got..])?;
        if k == 0 {
            break;
        }
        got += k;
    }
    buf.truncate(got);
    Ok(buf)
}

#[cfg(all(test, feature = "doc-readers"))]
mod tests {
    use std::io::Write as _;

    use super::*;

    #[test]
    fn oversized_archive_member_is_refused() {
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            z.start_file("big.bin", zip::write::SimpleFileOptions::default())
                .expect("zip entry");
            let chunk = vec![0u8; 1024 * 1024];
            for _ in 0..=MAX_EXPANDED_BYTES / (1024 * 1024) {
                z.write_all(&chunk).expect("zip write");
            }
            z.finish().expect("zip finish");
        }
        let data = buf.into_inner();
        assert!(data.len() < 1024 * 1024, "zeros compress well");
        let err = member(Container::Zip, &data, "big.bin").expect_err("over the cap");
        assert!(err.to_string().contains("expands beyond 32 MiB"), "{err}");
    }
}
