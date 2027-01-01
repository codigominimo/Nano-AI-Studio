//! Herramientas que salen a internet. El usuario aprueba cada una viendo la dirección o la
//! búsqueda completa, y por eso no se siguen redirecciones.

use std::{io::Read, sync::Arc, time::Duration};

/// Máximo que se descarga de una página.
const MAX_DOWNLOAD: u64 = 1_000_000;

fn get(url: &str, query: Option<&str>) -> Result<String, String> {
    let tls = native_tls::TlsConnector::new().map_err(|e| e.to_string())?;
    let mut request = ureq::AgentBuilder::new()
        .tls_connector(Arc::new(tls))
        .redirects(0)
        .timeout(Duration::from_secs(30))
        .user_agent("Mozilla/5.0 (compatible; nano-ai-studio)")
        .build()
        .get(url);
    if let Some(query) = query {
        request = request.query("q", query);
    }
    let response = request.call().map_err(|e| e.to_string())?;
    if (300..400).contains(&response.status()) {
        let to = response.header("Location").unwrap_or("?");
        return Err(format!("la página redirige a {to}; pide esa dirección"));
    }
    let mut bytes = Vec::new();
    response.into_reader().take(MAX_DOWNLOAD).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub fn fetch(url: &str) -> Result<String, String> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return Err("la dirección debe empezar por http:// o https://".into());
    }
    let body = get(url, None)?;
    Ok(if body.trim_start().starts_with('<') { text(&body) } else { body })
}

/// Primeros resultados de DuckDuckGo: título y dirección.
pub fn search(query: &str) -> Result<String, String> {
    let html = get("https://html.duckduckgo.com/html/", Some(query))?;
    let results = results(&html);
    if results.is_empty() {
        return Err("el buscador no ha devuelto resultados (puede estar limitando las peticiones)".into());
    }
    Ok(results.join("\n"))
}

fn results(html: &str) -> Vec<String> {
    html.split("class=\"result__a\"")
        .skip(1)
        .filter_map(|part| {
            let href = part.split_once("href=\"")?.1.split_once('"')?.0;
            let title = part.split_once('>')?.1.split_once("</a>")?.0;
            // Los enlaces pasan por el buscador: la dirección real va en `uddg`.
            let url = match href.split_once("uddg=") {
                Some((_, rest)) => decode(rest.split('&').next().unwrap_or(rest)),
                None => href.to_string(),
            };
            // Los anuncios no llevan a una página, sino de vuelta al buscador.
            (!url.contains("duckduckgo.com/y.js")).then(|| format!("{} — {url}", text(title)))
        })
        .take(6)
        .collect()
}

fn decode(url: &str) -> String {
    let mut out = Vec::new();
    let mut bytes = url.bytes();
    while let Some(b) = bytes.next() {
        if b != b'%' {
            out.push(b);
            continue;
        }
        let hex = [bytes.next().unwrap_or(b'0'), bytes.next().unwrap_or(b'0')];
        out.push(std::str::from_utf8(&hex).ok().and_then(|h| u8::from_str_radix(h, 16).ok()).unwrap_or(b'%'));
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Texto visible de un HTML, sin etiquetas, estilos ni scripts.
fn text(html: &str) -> String {
    let mut out = String::new();
    let mut rest = html;
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let lower: String = rest.chars().take(8).collect::<String>().to_ascii_lowercase();
        let close = if lower.starts_with("<script") {
            "</script>"
        } else if lower.starts_with("<style") {
            "</style>"
        } else {
            ">"
        };
        // `to_ascii_lowercase` no cambia las posiciones de los bytes.
        let Some(end) = rest.to_ascii_lowercase().find(close) else {
            rest = "";
            break;
        };
        rest = &rest[end + close.len()..];
        if ["<p", "<br", "<div", "<li", "<h", "<tr"].iter().any(|tag| lower.starts_with(tag)) {
            out.push('\n');
        }
    }
    out.push_str(rest);
    let out = out
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&amp;", "&");
    let lines: Vec<String> = out
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect();
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrae_el_texto_y_los_resultados() {
        let page = "<html><style>a{}</style><script>x<1</script><p>Hola &amp; adiós</p></html>";
        assert_eq!(text(page), "Hola & adiós");
        let html = r#"<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.es%2Fb&amp;rut=1">Un <b>título</b></a>"#;
        assert_eq!(results(html), ["Un título — https://a.es/b"]);
        assert!(fetch("file:///c:/x").is_err());
    }
}
