//! Port of `const.go`: the special elements of section 12.2.4.2.

use super::node::Node;

/// Go `isSpecialElementMap[name]`.
fn is_special_element_map(name: &[u8]) -> bool {
    matches!(
        name,
        b"address"
            | b"applet"
            | b"area"
            | b"article"
            | b"aside"
            | b"base"
            | b"basefont"
            | b"bgsound"
            | b"blockquote"
            | b"body"
            | b"br"
            | b"button"
            | b"caption"
            | b"center"
            | b"col"
            | b"colgroup"
            | b"dd"
            | b"details"
            | b"dir"
            | b"div"
            | b"dl"
            | b"dt"
            | b"embed"
            | b"fieldset"
            | b"figcaption"
            | b"figure"
            | b"footer"
            | b"form"
            | b"frame"
            | b"frameset"
            | b"h1"
            | b"h2"
            | b"h3"
            | b"h4"
            | b"h5"
            | b"h6"
            | b"head"
            | b"header"
            | b"hgroup"
            | b"hr"
            | b"html"
            | b"iframe"
            | b"img"
            | b"input"
            // "keygen" has been removed from the spec, but is kept for backwards compatibility.
            | b"keygen"
            | b"li"
            | b"link"
            | b"listing"
            | b"main"
            | b"marquee"
            | b"menu"
            | b"meta"
            | b"nav"
            | b"noembed"
            | b"noframes"
            | b"noscript"
            | b"object"
            | b"ol"
            | b"p"
            | b"param"
            | b"plaintext"
            | b"pre"
            | b"script"
            | b"section"
            | b"select"
            | b"source"
            | b"style"
            | b"summary"
            | b"table"
            | b"tbody"
            | b"td"
            | b"template"
            | b"textarea"
            | b"tfoot"
            | b"th"
            | b"thead"
            | b"title"
            | b"tr"
            | b"track"
            | b"ul"
            | b"wbr"
            | b"xmp"
    )
}

/// Go `isSpecialElement`.
pub(super) fn is_special_element(element: &Node) -> bool {
    match element.namespace.as_slice() {
        b"" | b"html" => is_special_element_map(&element.data),
        b"math" => matches!(
            element.data.as_slice(),
            b"mi" | b"mo" | b"mn" | b"ms" | b"mtext" | b"annotation-xml"
        ),
        b"svg" => matches!(
            element.data.as_slice(),
            b"foreignObject" | b"desc" | b"title"
        ),
        _ => false,
    }
}
