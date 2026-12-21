//! The language of the texts the engine writes for people: template titles
//! and descriptions, analysis errors and warnings.

/// English (default) or Spanish, chosen from the request's `Accept-Language`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Lang {
    #[default]
    En,
    Es,
}

impl Lang {
    /// The first supported language of an `Accept-Language` header, by its
    /// `q` weights (ties keep the header's order); English when none is.
    pub fn from_accept_language(header: &str) -> Lang {
        let mut best: Option<(f32, usize, Lang)> = None;
        for (i, part) in header.split(',').enumerate() {
            let mut fields = part.split(';');
            let tag = fields.next().unwrap_or("").trim().to_ascii_lowercase();
            let q = fields
                .find_map(|f| f.trim().strip_prefix("q=").map(str::to_string))
                .and_then(|q| q.trim().parse::<f32>().ok())
                .unwrap_or(1.0);
            let lang = match tag.split('-').next().unwrap_or("") {
                "es" => Lang::Es,
                "en" => Lang::En,
                _ => continue,
            };
            if q <= 0.0 {
                continue;
            }
            if best.is_none_or(|(bq, bi, _)| q > bq || (q == bq && i < bi)) {
                best = Some((q, i, lang));
            }
        }
        best.map_or(Lang::En, |(_, _, l)| l)
    }

    /// `en` or `es`.
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::Es => "es",
        }
    }

    /// The English or the Spanish text.
    pub(crate) fn t(self, en: impl Into<String>, es: impl Into<String>) -> String {
        match self {
            Lang::En => en.into(),
            Lang::Es => es.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_language_picks_the_best_supported_tag() {
        assert_eq!(Lang::from_accept_language(""), Lang::En);
        assert_eq!(Lang::from_accept_language("es"), Lang::Es);
        assert_eq!(
            Lang::from_accept_language("es-ES,es;q=0.9,en;q=0.8"),
            Lang::Es
        );
        assert_eq!(
            Lang::from_accept_language("fr, en;q=0.5, es;q=0.4"),
            Lang::En
        );
        assert_eq!(Lang::from_accept_language("de, es-MX;q=0.7"), Lang::Es);
        assert_eq!(Lang::from_accept_language("en;q=0.2, es;q=0.9"), Lang::Es);
        assert_eq!(Lang::from_accept_language("es;q=0"), Lang::En);
        assert_eq!(Lang::Es.code(), "es");
    }
}
