//! The built-in architectures the editor starts from.

use cav_studio_proto::{
    Activation, ArchitectureSpec, DatasetKind, Layer, Task, Template, defaults,
};

/// `word2vec`, `sentence-encoder` and `bow-classifier`, each with the
/// `quick` / `balanced` / `quality` presets of its task.
pub fn all() -> Vec<Template> {
    vec![
        template(
            "word2vec",
            "Word embeddings (word2vec)",
            "Skip-gram with negative sampling: words that appear in the same contexts end up close. Trains on plain text.",
            Task::EmbeddingSgns,
            DatasetKind::Text,
            vec![Layer::Embedding {
                dim: 64,
                scale_by_sqrt_dim: false,
            }],
        ),
        template(
            "sentence-encoder",
            "Sentence encoder",
            "Averages word vectors and refines them with two layers; trained so the two texts of a pair land close and the others far (in-batch InfoNCE). Trains on pairs.",
            Task::EmbeddingContrastive,
            DatasetKind::Pairs,
            vec![
                Layer::Embedding {
                    dim: 128,
                    scale_by_sqrt_dim: false,
                },
                Layer::MeanPool,
                Layer::Linear {
                    out: 128,
                    bias: true,
                },
                Layer::Activation {
                    function: Activation::Gelu,
                },
                Layer::Linear {
                    out: 128,
                    bias: true,
                },
                Layer::L2Normalize,
            ],
        ),
        template(
            "bow-classifier",
            "Text classifier (bag of words)",
            "Averages word vectors and classifies them with a small network; the last layer has one output per label. Trains on labeled texts.",
            Task::Classifier,
            DatasetKind::Labeled,
            vec![
                Layer::Embedding {
                    dim: 64,
                    scale_by_sqrt_dim: false,
                },
                Layer::MeanPool,
                Layer::Linear {
                    out: 64,
                    bias: true,
                },
                Layer::Activation {
                    function: Activation::Relu,
                },
                Layer::Linear { out: 0, bias: true },
            ],
        ),
    ]
}

fn template(
    id: &str,
    title: &str,
    description: &str,
    task: Task,
    dataset_kind: DatasetKind,
    layers: Vec<Layer>,
) -> Template {
    Template {
        id: id.to_string(),
        title: title.to_string(),
        description: description.to_string(),
        spec: ArchitectureSpec {
            schema: 1,
            name: title.to_string(),
            task,
            input: None,
            layers,
        },
        family: match task {
            Task::Classifier => cav_studio_proto::TemplateFamily::Classifier,
            _ => cav_studio_proto::TemplateFamily::Embedding,
        },
        tags: vec![],
        params: 0,
        reference_vocab: 5000,
        trainable_with: vec![cav_studio_proto::EngineKind::Native],
        dataset_kind: Some(dataset_kind),
        presets: defaults::presets(task),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::spec_errors;

    #[test]
    fn templates_are_valid_and_have_presets() {
        let t = all();
        assert_eq!(
            t.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(),
            ["word2vec", "sentence-encoder", "bow-classifier"]
        );
        for t in &t {
            assert!(
                spec_errors(&t.spec).is_empty(),
                "{}: {:?}",
                t.id,
                spec_errors(&t.spec)
            );
            assert_eq!(t.presets.len(), 3);
            assert!(t.presets.contains_key("balanced"));
        }
    }
}
