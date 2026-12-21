//! Built-in dataset generators.
//!
//! `semantic_toy` writes short sentences about one topic each: the slots of a
//! fixed template are filled with words of one group (animals, fruits,
//! colors…), and a slot gets a word of another group 5 % of the time. Words
//! of a group therefore share contexts, which is what an embedding has to
//! discover; the word → group map is returned as the categories so the
//! result can be scored.

use std::collections::BTreeMap;

use cav_studio_proto::DatasetKind;

use super::{DatasetContent, Record, draw_holdout, record_value};
use crate::rnd;

/// The word groups: 10 groups of 12 words, no word in two groups.
pub const GROUPS: &[(&str, [&str; 12])] = &[
    (
        "animals",
        [
            "cat", "dog", "horse", "cow", "sheep", "goat", "lion", "tiger", "rabbit", "mouse",
            "wolf", "bear",
        ],
    ),
    (
        "fruits",
        [
            "apple", "banana", "cherry", "grape", "lemon", "mango", "peach", "pear", "plum",
            "melon", "kiwi", "papaya",
        ],
    ),
    (
        "colors",
        [
            "red", "blue", "green", "yellow", "purple", "pink", "brown", "black", "white", "gray",
            "violet", "crimson",
        ],
    ),
    (
        "countries",
        [
            "france", "spain", "italy", "germany", "japan", "china", "brazil", "mexico", "canada",
            "egypt", "india", "peru",
        ],
    ),
    (
        "vehicles",
        [
            "car",
            "bus",
            "truck",
            "train",
            "bicycle",
            "motorcycle",
            "tram",
            "van",
            "taxi",
            "tractor",
            "scooter",
            "ferry",
        ],
    ),
    (
        "tools",
        [
            "hammer",
            "wrench",
            "screwdriver",
            "sander",
            "drill",
            "pliers",
            "chisel",
            "shovel",
            "rake",
            "axe",
            "ladder",
            "clamp",
        ],
    ),
    (
        "emotions",
        [
            "happy", "sad", "angry", "calm", "afraid", "proud", "jealous", "excited", "bored",
            "lonely", "nervous", "joyful",
        ],
    ),
    (
        "numbers",
        [
            "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve",
        ],
    ),
    (
        "instruments",
        [
            "piano",
            "guitar",
            "violin",
            "drum",
            "flute",
            "trumpet",
            "cello",
            "harp",
            "banjo",
            "clarinet",
            "saxophone",
            "tuba",
        ],
    ),
    (
        "sports",
        [
            "soccer", "tennis", "golf", "hockey", "rugby", "boxing", "cycling", "rowing", "skiing",
            "surfing", "baseball", "cricket",
        ],
    ),
];

/// Sentence templates; `{}` is a slot for a topic word. No template word
/// belongs to a group.
pub const TEMPLATES: &[&str] = &[
    "the {} and the {} were next to the {}",
    "i saw a {} and a {} today",
    "my friend likes the {} more than the {}",
    "we talked about the {} the {} and the {} all day",
    "there is a {} near the {}",
    "she prefers the {} but he prefers the {}",
    "a {} a {} and a {} in a story",
    "everyone knows that the {} is like the {}",
    "they wrote a long list with {} {} {} and {}",
    "is the {} better than the {} or the {}",
    "you can find a {} close to a {}",
    "our teacher showed us the {} and then the {}",
];

/// Probability that a slot gets a word of another group.
const NOISE: f64 = 0.05;

/// `records` records of the given kind: text (one sentence), pairs (two
/// sentences of the same topic) or labeled (a sentence and its topic). 10 %
/// of them are held out. Deterministic in `seed`.
pub fn semantic_toy(kind: DatasetKind, records: u32, seed: u64) -> DatasetContent {
    let mut r = rnd::rng(seed, "semantic_toy");
    let mut out = Vec::with_capacity(records as usize);
    for _ in 0..records {
        let g = rnd::below(&mut r, GROUPS.len());
        let value = match kind {
            DatasetKind::Text => record_value(&[("text", &sentence(&mut r, g))]),
            DatasetKind::Pairs => {
                let a = sentence(&mut r, g);
                let b = sentence(&mut r, g);
                record_value(&[("a", &a), ("b", &b)])
            }
            DatasetKind::Labeled => {
                record_value(&[("text", &sentence(&mut r, g)), ("label", GROUPS[g].0)])
            }
        };
        out.push(Record {
            value,
            holdout: false,
        });
    }
    draw_holdout(&mut out, 0.1, seed);
    DatasetContent {
        kind,
        records: out,
        categories: categories(),
    }
}

/// word → group of every word of [`GROUPS`].
pub fn categories() -> BTreeMap<String, String> {
    GROUPS
        .iter()
        .flat_map(|(g, words)| words.iter().map(move |w| (w.to_string(), g.to_string())))
        .collect()
}

fn sentence(r: &mut rnd::Rng, group: usize) -> String {
    let template = TEMPLATES[rnd::below(r, TEMPLATES.len())];
    let mut words: Vec<&str> = GROUPS[group].1.to_vec();
    rnd::shuffle(r, &mut words);
    let mut slot = 0;
    let mut out = String::with_capacity(template.len() + 40);
    let mut parts = template.split("{}").peekable();
    while let Some(part) = parts.next() {
        out.push_str(part);
        if parts.peek().is_some() {
            let w = if rnd::unit(r) < NOISE {
                let other = (group + 1 + rnd::below(r, GROUPS.len() - 1)) % GROUPS.len();
                GROUPS[other].1[rnd::below(r, 12)]
            } else {
                words[slot % words.len()]
            };
            out.push_str(w);
            slot += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::tokenize;
    use std::collections::BTreeSet;

    #[test]
    fn groups_are_disjoint_and_templates_neutral() {
        let cats = categories();
        assert_eq!(cats.len(), GROUPS.len() * 12, "a word is in two groups");
        for t in TEMPLATES {
            for w in tokenize(t) {
                assert!(!cats.contains_key(&w), "template word {w} is a group word");
            }
        }
    }

    #[test]
    fn deterministic_and_shaped_by_kind() {
        let a = semantic_toy(DatasetKind::Labeled, 200, 5);
        assert_eq!(a, semantic_toy(DatasetKind::Labeled, 200, 5));
        assert_ne!(a, semantic_toy(DatasetKind::Labeled, 200, 6));
        assert_eq!(a.records.iter().filter(|r| r.holdout).count(), 20);
        let labels: BTreeSet<String> = a
            .records
            .iter()
            .map(|r| r.value["label"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(labels.len(), GROUPS.len());
        // Most topic words of a labeled sentence are of its group.
        let cats = categories();
        let (mut same, mut all) = (0, 0);
        for r in &a.records {
            for w in tokenize(r.value["text"].as_str().unwrap()) {
                if let Some(g) = cats.get(&w) {
                    all += 1;
                    same += usize::from(g == r.value["label"].as_str().unwrap());
                }
            }
        }
        assert!(same as f64 / all as f64 > 0.85);

        let p = semantic_toy(DatasetKind::Pairs, 10, 1);
        assert!(
            p.records
                .iter()
                .all(|r| r.value["a"].is_string() && r.value["b"].is_string())
        );
        let t = semantic_toy(DatasetKind::Text, 10, 1);
        assert!(t.records.iter().all(|r| r.value["text"].is_string()));
    }
}
