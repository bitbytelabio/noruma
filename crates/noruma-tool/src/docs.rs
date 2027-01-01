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
    use std::collections::HashMap;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::LazyLock;
    use std::time::{Duration, Instant};

    use regex::bytes::Regex;

    use crate::big_stack;
    use crate::error::{Result, ToolError};

    use super::{
        Container, DOC_TIMEOUT, MAX_ARCHIVE_ENTRIES, MAX_EXPANDED_BYTES, MAX_GZIP_STREAM_BYTES,
        Path, read_capped,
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

    /// Text of a PDF. Extraction runs on its own thread with a hard timeout, which also contains
    /// a panic from malformed input to that thread.
    pub(crate) async fn pdf_text(data: Vec<u8>) -> Result<String> {
        pdf_text_with_object_limit(data, MAX_PDF_CONTENT_BYTES).await
    }

    pub(super) async fn pdf_text_with_object_limit(data: Vec<u8>, limit: u64) -> Result<String> {
        match tokio::time::timeout(
            DOC_TIMEOUT,
            big_stack::run(PDF_STACK_BYTES, move || extract_pdf(&data, limit)),
        )
        .await
        {
            Ok(Some(res)) => res,
            Ok(None) => Err(pdf_error(&"malformed PDF")),
            Err(_) => Err(ToolError::Document(format!(
                "PDF text extraction timed out after {}s",
                DOC_TIMEOUT.as_secs()
            ))),
        }
    }

    fn pdf_error(e: &dyn std::fmt::Display) -> ToolError {
        ToolError::Document(format!(
            "PDF text extraction failed: {e}. Another program (pdftotext, mutool) may still read it."
        ))
    }

    /// Longest chain of page-tree parents, and of form XObjects drawing one another.
    const MAX_PDF_DEPTH: usize = 32;
    /// Enough for [`MAX_PDF_DEPTH`] nested forms in an unoptimized build.
    const PDF_STACK_BYTES: usize = 64 * 1024 * 1024;
    /// Largest amount of page content interpreted, each drawing of a form counted.
    const MAX_PDF_CONTENT_BYTES: u64 = 256 * 1024 * 1024;

    /// Sink refusing more than [`MAX_EXPANDED_BYTES`].
    #[derive(Default)]
    struct BoundedText(Vec<u8>);

    impl std::io::Write for BoundedText {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if (self.0.len() + buf.len()) as u64 > MAX_EXPANDED_BYTES {
                return Err(std::io::ErrorKind::FileTooLarge.into());
            }
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn extract_pdf(data: &[u8], object_limit: u64) -> Result<String> {
        check_pdf_object_streams(data, object_limit)?;
        let mut doc = pdf_extract::Document::load_mem(data).map_err(|e| pdf_error(&e))?;
        if doc.is_encrypted() {
            doc.decrypt("").map_err(|e| pdf_error(&e))?;
        }
        check_pdf_pages(&doc)?;
        let mut text = BoundedText::default();
        let sink: &mut dyn std::io::Write = &mut text;
        pdf_extract::output_doc(&doc, &mut pdf_extract::PlainTextOutput::new(sink))
            .map_err(|e| pdf_error(&e))?;
        Ok(String::from_utf8_lossy(&text.0).into_owned())
    }

    /// Bytes `r` yields before its end or an error, counted up to one more than `limit`.
    fn inflated_len(r: &mut dyn std::io::Read, limit: u64) -> u64 {
        let mut buf = vec![0u8; 64 * 1024];
        let mut len = 0;
        while len <= limit
            && let Ok(n @ 1..) = r.read(&mut buf)
        {
            len += n as u64;
        }
        len.min(limit + 1)
    }

    /// Whether `b`, the text between an entry of a dictionary and a `stream` keyword, ends that
    /// dictionary and holds nothing else: the entry is then one of the stream's own.
    fn is_dictionary_end(b: &[u8]) -> bool {
        let (mut i, mut open) = (0, 1);
        while let Some(&c) = b.get(i) {
            let is_pair = b.get(i + 1) == Some(&c);
            i += 1;
            match c {
                b'%' => {
                    while b.get(i).is_some_and(|c| !matches!(c, b'\n' | b'\r')) {
                        i += 1;
                    }
                }
                _ if open == 0 => {
                    if !matches!(c, 0 | b'\t' | b'\n' | 0x0c | b'\r' | b' ') {
                        return false;
                    }
                }
                b'<' if is_pair => {
                    open += 1;
                    i += 1;
                }
                b'<' => {
                    while b.get(i).is_some_and(|&c| c != b'>') {
                        i += 1;
                    }
                    i += 1;
                }
                b'>' if is_pair => {
                    open -= 1;
                    i += 1;
                }
                b'(' => {
                    let mut parens = 1;
                    while parens > 0
                        && let Some(&c) = b.get(i)
                    {
                        match c {
                            b'\\' => i += 1,
                            b'(' => parens += 1,
                            b')' => parens -= 1,
                            _ => {}
                        }
                        i += 1;
                    }
                }
                _ => {}
            }
        }
        open == 0
    }

    /// Refuses object streams that inflate beyond the limit together: loading the
    /// document inflates all of them.
    fn check_pdf_object_streams(data: &[u8], mut left: u64) -> Result<()> {
        static STREAM: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"stream\r?\n").expect("fixed pattern compiles"));
        // Any letter of the name may be written as a hex escape.
        static OBJECT_STREAM: LazyLock<Regex> = LazyLock::new(|| {
            let letters = "ObjStm"
                .bytes()
                .map(|b| format!("(?:{}|#(?i:{b:02x}))", char::from(b)));
            Regex::new(&format!("/{}", letters.collect::<String>()))
                .expect("fixed pattern compiles")
        });

        for keyword in STREAM.find_iter(data) {
            let at = keyword.start();
            let before = &data[at.saturating_sub(1024)..at];
            if !OBJECT_STREAM
                .find_iter(before)
                .any(|name| is_dictionary_end(&before[name.end()..]))
            {
                continue;
            }
            let mut inflate = flate2::read::ZlibDecoder::new(&data[keyword.end()..]);
            // A stream that does not inflate is the parser's to report.
            let inflated = inflated_len(&mut inflate, left);
            left = left
                .checked_sub(inflated)
                .ok_or_else(|| pdf_error(&"object streams inflate beyond 256 MiB"))?;
        }
        Ok(())
    }

    /// Refuses documents pdf-extract would not get through: it follows page-tree parents and
    /// drawn forms recursively, so a loop overflows the stack, which ends the process.
    fn check_pdf_pages(doc: &pdf_extract::Document) -> Result<()> {
        let mut forms = PdfForms {
            doc,
            cost: HashMap::new(),
            path: Vec::new(),
        };
        let mut total = 0u64;
        for id in doc.page_iter() {
            let Ok(page) = doc.get_dictionary(id) else {
                continue;
            };
            let mut resources = None;
            let mut node = Some(page);
            for _ in 0..MAX_PDF_DEPTH {
                let Some(n) = node else { break };
                resources = resources.or_else(|| forms.dict(n, b"Resources"));
                node = forms.parent(n);
            }
            if node.is_some() {
                return Err(pdf_error(&"the page tree loops or is too deep"));
            }
            for content in doc.get_page_contents(id) {
                if let Ok(stream) = doc.get_object(content).and_then(|o| o.as_stream()) {
                    total = total.saturating_add(forms.content_cost(stream, resources)?);
                }
            }
            if total > MAX_PDF_CONTENT_BYTES {
                return Err(pdf_error(&"page content expands beyond 256 MiB"));
            }
        }
        Ok(())
    }

    /// Walks the form XObjects a page draws.
    struct PdfForms<'doc> {
        doc: &'doc pdf_extract::Document,
        /// Content bytes interpreted when the form is drawn once.
        cost: HashMap<pdf_extract::ObjectId, u64>,
        path: Vec<pdf_extract::ObjectId>,
    }

    impl<'doc> PdfForms<'doc> {
        fn dict(
            &self,
            from: &'doc pdf_extract::Dictionary,
            key: &[u8],
        ) -> Option<&'doc pdf_extract::Dictionary> {
            let (_, o) = self.doc.dereference(from.get(key).ok()?).ok()?;
            o.as_dict().ok()
        }

        fn parent(
            &self,
            node: &'doc pdf_extract::Dictionary,
        ) -> Option<&'doc pdf_extract::Dictionary> {
            let id = node.get(b"Parent").ok()?.as_reference().ok()?;
            self.doc.get_dictionary(id).ok()
        }

        /// Bytes interpreted for `stream` and every form it draws.
        fn content_cost(
            &mut self,
            stream: &pdf_extract::Stream,
            resources: Option<&'doc pdf_extract::Dictionary>,
        ) -> Result<u64> {
            let data = pdf_stream_bytes(stream)?;
            let mut cost = data.len() as u64 + 1;
            // Undecodable content fails in the extraction itself.
            let Ok(content) = pdf_extract::content::Content::decode(&data) else {
                return Ok(cost);
            };
            drop(data);
            let xobjects = resources.and_then(|r| self.dict(r, b"XObject"));
            for op in content.operations.iter().filter(|op| op.operator == "Do") {
                let drawn = op.operands.first().and_then(|o| o.as_name().ok());
                let (Some(xobjects), Some(name)) = (xobjects, drawn) else {
                    continue;
                };
                let form = xobjects.get(name).and_then(|o| self.doc.dereference(o));
                if let Ok((Some(id), pdf_extract::Object::Stream(form))) = form {
                    cost = cost.saturating_add(self.form_cost(id, form, resources)?);
                }
            }
            Ok(cost)
        }

        fn form_cost(
            &mut self,
            id: pdf_extract::ObjectId,
            form: &'doc pdf_extract::Stream,
            outer: Option<&'doc pdf_extract::Dictionary>,
        ) -> Result<u64> {
            if let Some(&known) = self.cost.get(&id) {
                return Ok(known);
            }
            if self.path.contains(&id) || self.path.len() >= MAX_PDF_DEPTH {
                return Err(pdf_error(&"form XObjects draw themselves or nest too deep"));
            }
            self.path.push(id);
            let own = self.dict(&form.dict, b"Resources");
            let cost = self.content_cost(form, own.or(outer))?;
            self.path.pop();
            self.cost.insert(id, cost);
            Ok(cost)
        }
    }

    /// Decoded bytes of a content stream; refused beyond [`MAX_EXPANDED_BYTES`].
    fn pdf_stream_bytes(stream: &pdf_extract::Stream) -> Result<Vec<u8>> {
        if stream
            .filters()
            .is_ok_and(|f| f.first() == Some(&&b"FlateDecode"[..]))
        {
            let mut inflate = flate2::read::ZlibDecoder::new(stream.content.as_slice());
            if inflated_len(&mut inflate, MAX_EXPANDED_BYTES) > MAX_EXPANDED_BYTES {
                return Err(pdf_error(&"a content stream inflates beyond 32 MiB"));
            }
        }
        Ok(stream
            .decompressed_content()
            .unwrap_or_else(|_| stream.content.clone()))
    }

    /// Opens `path` for queries that end by `deadline`: they run on a thread of the connection,
    /// which a dropped future does not stop (a view of the database may never yield a row).
    async fn connect(path: &Path, deadline: Instant) -> Result<sqlx::SqliteConnection> {
        use sqlx::Connection as _;
        let failed = |e| ToolError::Document(format!("cannot open SQLite database: {e}"));
        let opts = sqlx::sqlite::SqliteConnectOptions::new()
            .filename(path)
            .read_only(true);
        let mut conn = sqlx::SqliteConnection::connect_with(&opts)
            .await
            .map_err(failed)?;
        conn.lock_handle()
            .await
            .map_err(failed)?
            .set_progress_handler(10_000, move || Instant::now() < deadline);
        Ok(conn)
    }

    fn quote_ident(name: &str) -> String {
        format!("\"{}\"", name.replace('"', "\"\""))
    }

    /// Awaits the query `run` starts, given the time by which it must end.
    async fn timed<T, F: Future<Output = Result<T>>>(
        limit: Duration,
        run: impl FnOnce(Instant) -> F,
    ) -> Result<T> {
        tokio::time::timeout(limit, run(Instant::now() + limit))
            .await
            .unwrap_or_else(|_| {
                Err(ToolError::Document(format!(
                    "SQLite query timed out after {}s",
                    limit.as_secs()
                )))
            })
    }

    /// `table {name} ({rows} rows)\n  {create sql}` per table.
    pub(crate) async fn sqlite_tables(path: &Path) -> Result<String> {
        timed(DOC_TIMEOUT, |deadline| sqlite_tables_inner(path, deadline)).await
    }

    async fn sqlite_tables_inner(path: &Path, deadline: Instant) -> Result<String> {
        use sqlx::Row as _;
        let mut conn = connect(path, deadline).await?;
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
        timed(DOC_TIMEOUT, |deadline| {
            sqlite_rows_inner(path, table, offset, limit, deadline)
        })
        .await
    }

    pub(super) async fn sqlite_rows_inner(
        path: &Path,
        table: &str,
        offset: i64,
        limit: i64,
        deadline: Instant,
    ) -> Result<String> {
        use sqlx::{Column as _, Row as _};
        let mut conn = connect(path, deadline).await?;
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

    /// A PDF file made of `objects`, numbered from 1 with the catalog first.
    fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"%PDF-1.5\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            writeln!(out, "{} 0 obj", i + 1).expect("write to a Vec");
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        let size = objects.len() + 1;
        writeln!(out, "xref\n0 {size}\n0000000000 65535 f ").expect("write to a Vec");
        for o in offsets {
            writeln!(out, "{o:010} 00000 n ").expect("write to a Vec");
        }
        writeln!(
            out,
            "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
        )
        .expect("write to a Vec");
        out
    }

    fn stream(dict: &str, body: &[u8]) -> Vec<u8> {
        let mut out = format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes();
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendstream");
        out
    }

    fn deflated_zeros(mib: usize) -> Vec<u8> {
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        for _ in 0..mib {
            z.write_all(&[0; 1 << 20]).expect("write to a Vec");
        }
        z.finish().expect("write to a Vec")
    }

    /// Page 3 with content 4, font 5 and the XObject resources `forms`.
    fn page_pdf(pages: &str, forms: &str, content: &[u8], more: Vec<Vec<u8>>) -> Vec<u8> {
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            format!("<< /Type /Pages /Kids [3 0 R] /Count 1 {pages} >>").into_bytes(),
            format!(
                "<< /Type /Page /Parent 2 0 R /Contents 4 0 R \
                 /Resources << /Font << /F 5 0 R >> /XObject << {forms} >> >> >>"
            )
            .into_bytes(),
            stream("", content),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        objects.extend(more);
        pdf(&objects)
    }

    const MEDIA_BOX: &str = "/MediaBox [0 0 200 200]";

    #[tokio::test]
    async fn pdf_text_follows_forms() {
        let show = |s: &str| format!("BT /F 12 Tf 10 100 Td ({s}) Tj ET").into_bytes();
        let file = page_pdf(
            MEDIA_BOX,
            "/A 6 0 R",
            b"/A Do",
            vec![stream("/Type /XObject /Subtype /Form", &show("inside"))],
        );
        let text = pdf_text(file).await.expect("a valid PDF");
        assert_eq!(text.trim(), "inside");
    }

    #[tokio::test]
    async fn only_an_object_streams_own_dictionary_counts() {
        let show = b"BT /F 12 Tf 10 100 Td (scan) Tj ET";
        let mut data = deflated_zeros(2);
        let compressed = data.len();
        data.extend_from_slice(&[b'#'; 200]);
        // The image alone would exceed the limit if it inherited the preceding /ObjStm.
        let images = vec![
            stream("/Type /ObjStm /N 0 /First 0", b""),
            stream(
                "/Type /XObject /Subtype /Image /Filter /FlateDecode",
                &data,
            ),
        ];
        let file = page_pdf(MEDIA_BOX, "", show, images);
        let text = imp::pdf_text_with_object_limit(file, 1 << 20).await;
        assert_eq!(text.expect("a scanned PDF").trim(), "scan");

        for dict in [
            "/Type /Obj#53tm /N 1 /First 4 /Filter /FlateDecode",
            "/Type /ObjStm /X (>> \\) stream\n) /Y << /Z <3e3e> >> /Filter /FlateDecode",
        ] {
            let file = page_pdf(MEDIA_BOX, "", show, vec![stream(dict, &data[..compressed])]);
            let err = imp::pdf_text_with_object_limit(file, 1 << 20).await;
            let err = err.expect_err(dict).to_string();
            assert!(err.contains("object streams inflate"), "{dict}: {err}");
        }
    }

    /// Each of these overflowed the stack (ending the process) or ran without a bound.
    #[tokio::test]
    async fn hostile_pdfs_are_refused() {
        let form = |body: &str| stream("/Type /XObject /Subtype /Form", body.as_bytes());
        let data = deflated_zeros(33);
        // Form k draws form k + 1 ten times: 10^20 drawings of the last one.
        let fan_out: String = (6..26).map(|n| format!("/X{n} {n} 0 R ")).collect();
        let fan = (7..27)
            .map(|n| form(&format!("/X{n} Do ").repeat(if n == 26 { 0 } else { 10 })))
            .collect();
        for (file, why) in [
            (
                page_pdf(MEDIA_BOX, "/A 6 0 R", b"/A Do", vec![form("/A Do")]),
                "draw themselves",
            ),
            (
                page_pdf("/Parent 2 0 R", "", b"BT ET", vec![]),
                "page tree loops",
            ),
            (
                page_pdf(MEDIA_BOX, &fan_out, b"/X6 Do", fan),
                "beyond 256 MiB",
            ),
            (
                page_pdf(
                    MEDIA_BOX,
                    "",
                    b"",
                    vec![stream(
                        "/Type /ObjStm /N 1 /First 4 /Filter /FlateDecode",
                        &data,
                    )],
                ),
                "object streams inflate",
            ),
            (
                page_pdf(
                    MEDIA_BOX,
                    "/A 6 0 R",
                    b"/A Do",
                    vec![stream(
                        "/Type /XObject /Subtype /Form /Filter /FlateDecode",
                        &data,
                    )],
                ),
                "inflates beyond 32 MiB",
            ),
        ] {
            let err = imp::pdf_text_with_object_limit(file, 1 << 20)
                .await
                .expect_err(why)
                .to_string();
            assert!(err.contains(why), "{why}: {err}");
        }
    }

    /// A view of a hostile database may compute forever.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sqlite_query_stops_at_its_deadline() {
        use sqlx::Connection as _;
        use std::time::{Duration, Instant};

        let dir = std::env::temp_dir().join(format!("noruma-sqlite-loop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("loop.db");
        let opts = sqlx::sqlite::SqliteConnectOptions::new()
            .filename(&path)
            .create_if_missing(true);
        let mut conn = sqlx::SqliteConnection::connect_with(&opts)
            .await
            .expect("create");
        sqlx::query(
            "CREATE VIEW v AS WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) \
             SELECT max(x) FROM c",
        )
        .execute(&mut conn)
        .await
        .expect("create view");
        conn.close().await.expect("close");

        let limit = Duration::from_millis(300);
        let started = Instant::now();
        // Not cut off by a dropped future: the query itself has to end.
        imp::sqlite_rows_inner(&path, "v", 0, 10, started + limit)
            .await
            .expect_err("the view never yields a row");
        assert!(started.elapsed() < Duration::from_secs(10));
        let _ = std::fs::remove_dir_all(&dir);
    }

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
