//! Small helpers: time, random identifiers, secrets and hashing.

use std::time::{SystemTime, UNIX_EPOCH};

/// Alphabet of enrollment codes (RFC 8628 §6.1 style: no vowels, no digits).
pub const CODE_ALPHABET: &[u8] = b"BCDFGHJKLMNPQRSTVWXZ";
/// Characters of an enrollment code, without the dash.
pub const CODE_LEN: usize = 8;

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn random_bytes<const N: usize>() -> [u8; N] {
    let mut buf = [0u8; N];
    getrandom::fill(&mut buf).expect("the OS random source failed");
    buf
}

/// A random identifier with a type prefix, e.g. `run_3f9a1c0d2b7e4a51`.
pub fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", hex::encode(random_bytes::<8>()))
}

/// A bearer token: 32 random bytes in hex.
pub fn new_token() -> String {
    hex::encode(random_bytes::<32>())
}

/// A new enrollment code, 8 characters from [`CODE_ALPHABET`] without the dash.
/// Rejection sampling keeps every character uniform.
pub fn new_code() -> String {
    let mut out = String::with_capacity(CODE_LEN);
    while out.len() < CODE_LEN {
        for b in random_bytes::<16>() {
            // 240 = 12 × 20: values above it would bias the first characters.
            if b < 240 && out.len() < CODE_LEN {
                out.push(CODE_ALPHABET[(b % 20) as usize] as char);
            }
        }
    }
    out
}

/// `BCDFGHJK` → `BCDF-GHJK`.
pub fn format_code(code: &str) -> String {
    if code.len() == CODE_LEN {
        format!("{}-{}", &code[..4], &code[4..])
    } else {
        code.to_string()
    }
}

/// What the user typed → the canonical 8 characters, or `None` when it cannot
/// be a code. Case, spaces and dashes are ignored.
pub fn normalize_code(input: &str) -> Option<String> {
    let code: String = input
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .map(|c| c.to_ascii_uppercase())
        .collect();
    (code.len() == CODE_LEN && code.bytes().all(|b| CODE_ALPHABET.contains(&b))).then_some(code)
}

/// Keyed BLAKE3 of a secret (token or code) with this control's key, in hex.
/// The key lives in the data dir, so a copy of the database alone does not
/// allow guessing short codes offline.
pub fn hash_secret(key: &[u8; 32], secret: &str) -> String {
    blake3::keyed_hash(key, secret.as_bytes())
        .to_hex()
        .to_string()
}

/// SplitMix64 finalizer: a good 64-bit mix for deriving seeds.
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed of shard `index` in `round` of a run seeded with `seed`.
pub fn unit_seed(seed: u64, round: u32, index: u32) -> u64 {
    mix64(mix64(seed ^ mix64(round as u64)) ^ (index as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
}

/// Writes `bytes` to `path` atomically (temp file + rename).
pub fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp{}", hex::encode(random_bytes::<4>())));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Writes a secret file readable only by its owner.
pub fn write_private(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_use_the_alphabet_and_format() {
        for _ in 0..200 {
            let c = new_code();
            assert_eq!(c.len(), CODE_LEN);
            assert!(c.bytes().all(|b| CODE_ALPHABET.contains(&b)), "{c}");
            let shown = format_code(&c);
            assert_eq!(shown.len(), 9);
            assert_eq!(&shown[4..5], "-");
            assert_eq!(normalize_code(&shown).as_deref(), Some(c.as_str()));
        }
    }

    #[test]
    fn codes_are_not_repeated() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            assert!(seen.insert(new_code()));
        }
    }

    #[test]
    fn normalize_accepts_what_people_type() {
        assert_eq!(normalize_code("bcdf-ghjk").as_deref(), Some("BCDFGHJK"));
        assert_eq!(normalize_code(" BCDF GHJK ").as_deref(), Some("BCDFGHJK"));
        assert_eq!(normalize_code("BCDFGHJ"), None);
        assert_eq!(
            normalize_code("BCDF-GHJA"),
            None,
            "vowels are not in the alphabet"
        );
        assert_eq!(normalize_code("BCDF-GHJ1"), None);
    }

    #[test]
    fn tokens_are_32_random_bytes() {
        let a = new_token();
        assert_eq!(a.len(), 64);
        assert_ne!(a, new_token());
    }

    #[test]
    fn hashes_depend_on_the_key() {
        let k1 = [1u8; 32];
        let k2 = [2u8; 32];
        assert_eq!(hash_secret(&k1, "abc"), hash_secret(&k1, "abc"));
        assert_ne!(hash_secret(&k1, "abc"), hash_secret(&k2, "abc"));
        assert_ne!(hash_secret(&k1, "abc"), hash_secret(&k1, "abd"));
    }

    #[test]
    fn unit_seeds_differ_by_round_and_shard() {
        let s = unit_seed(42, 1, 0);
        assert_eq!(s, unit_seed(42, 1, 0));
        assert_ne!(s, unit_seed(42, 2, 0));
        assert_ne!(s, unit_seed(42, 1, 1));
        assert_ne!(s, unit_seed(43, 1, 0));
    }
}
