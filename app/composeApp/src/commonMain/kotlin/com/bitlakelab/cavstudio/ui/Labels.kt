package com.bitlakelab.cavstudio.ui

import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.BestBy
import com.bitlakelab.cavstudio.model.ActivationFunction
import com.bitlakelab.cavstudio.model.Aggregation
import com.bitlakelab.cavstudio.model.CombineRule
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.DeviceKind
import com.bitlakelab.cavstudio.model.EngineChoice
import com.bitlakelab.cavstudio.model.EngineKind
import com.bitlakelab.cavstudio.model.MlpActivation
import com.bitlakelab.cavstudio.model.Norm2dKind
import com.bitlakelab.cavstudio.model.NormKind
import com.bitlakelab.cavstudio.model.PoolKind
import com.bitlakelab.cavstudio.model.Precision
import com.bitlakelab.cavstudio.model.Rejection
import com.bitlakelab.cavstudio.model.RnnCell
import com.bitlakelab.cavstudio.model.TemplateFamily
import com.bitlakelab.cavstudio.model.TokenizerKind
import com.bitlakelab.cavstudio.model.Weighting
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.stringResource

@Composable
fun NodeState.label(): String = stringResource(
    when (this) {
        NodeState.Online -> Res.string.node_state_online
        NodeState.Busy -> Res.string.node_state_busy
        NodeState.Draining -> Res.string.node_state_draining
        NodeState.Offline -> Res.string.node_state_offline
        NodeState.Revoked -> Res.string.node_state_revoked
    },
)

val NodeState.color: Color
    get() = when (this) {
        NodeState.Online -> Brand.Good
        NodeState.Busy -> Brand.Info
        NodeState.Draining -> Brand.Warn
        NodeState.Offline -> Brand.Idle
        NodeState.Revoked -> Brand.Bad
    }

@Composable
fun RunState.label(): String = stringResource(
    when (this) {
        RunState.Queued -> Res.string.run_state_queued
        RunState.Running -> Res.string.run_state_running
        RunState.Paused -> Res.string.run_state_paused
        RunState.Completed -> Res.string.run_state_completed
        RunState.Failed -> Res.string.run_state_failed
        RunState.Stopped -> Res.string.run_state_stopped
    },
)

val RunState.color: Color
    get() = when (this) {
        RunState.Queued -> Brand.TextDim
        RunState.Running -> Brand.Info
        RunState.Paused -> Brand.Warn
        RunState.Completed -> Brand.Good
        RunState.Failed -> Brand.Bad
        RunState.Stopped -> Brand.Idle
    }

@Composable
fun Task.label(): String = stringResource(
    when (this) {
        Task.EmbeddingSgns -> Res.string.task_sgns
        Task.EmbeddingContrastive -> Res.string.task_contrastive
        Task.Classifier -> Res.string.task_classifier
        Task.CausalLm -> Res.string.task_causal_lm
        Task.ImageClassifier -> Res.string.task_image_classifier
        Task.ImageDiffusion -> Res.string.task_image_diffusion
        Task.SpeechToText -> Res.string.task_speech_to_text
    },
)

@Composable
fun DatasetKind.label(): String = stringResource(
    when (this) {
        DatasetKind.Text -> Res.string.kind_text
        DatasetKind.Pairs -> Res.string.kind_pairs
        DatasetKind.Labeled -> Res.string.kind_labeled
    },
)

@Composable
fun MemberOutcome.label(): String = stringResource(
    when (this) {
        MemberOutcome.Done -> Res.string.outcome_done
        MemberOutcome.Failed -> Res.string.outcome_failed
        MemberOutcome.Timeout -> Res.string.outcome_timeout
        MemberOutcome.Dropped -> Res.string.outcome_dropped
    },
)

val MemberOutcome.color: Color
    get() = when (this) {
        MemberOutcome.Done -> Brand.Good
        MemberOutcome.Failed -> Brand.Bad
        MemberOutcome.Timeout -> Brand.Bad
        MemberOutcome.Dropped -> Brand.Idle
    }

@Composable
fun ActivationFunction.label(): String = when (this) {
    ActivationFunction.Relu -> "ReLU"
    ActivationFunction.Gelu -> "GELU"
    ActivationFunction.Tanh -> "tanh"
    ActivationFunction.Silu -> "SiLU"
    ActivationFunction.Sigmoid -> "sigmoid"
}

fun MlpActivation.label(): String = when (this) {
    MlpActivation.Gelu -> "GELU"
    MlpActivation.Relu -> "ReLU"
    MlpActivation.Silu -> "SiLU"
    MlpActivation.Swiglu -> "SwiGLU"
    MlpActivation.Geglu -> "GeGLU"
    MlpActivation.GegluExact -> "GeGLU (erf)"
}

fun NormKind.label(): String = when (this) {
    NormKind.Layer -> "LayerNorm"
    NormKind.Rms -> "RMSNorm"
}

fun Norm2dKind.label(): String = when (this) {
    Norm2dKind.Batch -> "BatchNorm"
    Norm2dKind.Group -> "GroupNorm"
}

fun RnnCell.label(): String = when (this) {
    RnnCell.Lstm -> "LSTM"
    RnnCell.Gru -> "GRU"
}

@Composable
fun PoolKind.label(): String = stringResource(if (this == PoolKind.Max) Res.string.pool_max else Res.string.pool_avg)

@Composable
fun TemplateFamily.label(): String = stringResource(
    when (this) {
        TemplateFamily.Embedding -> Res.string.family_embedding
        TemplateFamily.Classifier -> Res.string.family_classifier
        TemplateFamily.Llm -> Res.string.family_llm
        TemplateFamily.Moe -> Res.string.family_moe
        TemplateFamily.Ssm -> Res.string.family_ssm
        TemplateFamily.Encoder -> Res.string.family_encoder
        TemplateFamily.Vision -> Res.string.family_vision
        TemplateFamily.Audio -> Res.string.family_audio
        TemplateFamily.Diffusion -> Res.string.family_diffusion
    },
)

val TemplateFamily.wire: String get() = when (this) {
    TemplateFamily.Embedding -> "embedding"
    TemplateFamily.Classifier -> "classifier"
    TemplateFamily.Llm -> "llm"
    TemplateFamily.Moe -> "moe"
    TemplateFamily.Ssm -> "ssm"
    TemplateFamily.Encoder -> "encoder"
    TemplateFamily.Vision -> "vision"
    TemplateFamily.Audio -> "audio"
    TemplateFamily.Diffusion -> "diffusion"
}

@Composable
fun EngineKind.label(): String = when (this) {
    EngineKind.Native -> stringResource(Res.string.engine_native)
    EngineKind.Pytorch -> "PyTorch"
}

val EngineKind.color: Color
    get() = when (this) {
        EngineKind.Native -> Brand.Cyan
        EngineKind.Pytorch -> Color(0xFFF2994A)
    }

/** `cpu`, `cuda`, `mps`… as shown on badges. */
fun DeviceKind.label(): String = when (this) {
    DeviceKind.Cpu -> "CPU"
    DeviceKind.Cuda -> "CUDA"
    DeviceKind.Rocm -> "ROCm"
    DeviceKind.Mps -> "MPS"
    DeviceKind.Xpu -> "XPU"
}

/** "PyTorch · mps", "Nativo · CPU": the engine and device a member or round ran on. */
@Composable
fun engineBadge(engine: EngineKind?, device: String?): String? {
    if (engine == null && device == null) return null
    val e = engine?.label()
    val d = device?.let { if (engine == EngineKind.Native && it == "cpu") "CPU" else it }
    return listOfNotNull(e, d).joinToString(" · ")
}

@Composable
fun BestBy.label(): String = stringResource(
    when (this) {
        BestBy.Auto -> Res.string.best_by_auto
        BestBy.Loss -> Res.string.metric_holdout_loss
        BestBy.Accuracy -> Res.string.metric_accuracy
        BestBy.F1 -> Res.string.metric_f1
        BestBy.TopK -> Res.string.best_by_top_k
    },
)

@Composable
fun EngineChoice.label(): String = when (this) {
    EngineChoice.Auto -> stringResource(Res.string.engine_auto)
    EngineChoice.Native -> stringResource(Res.string.engine_native)
    EngineChoice.Pytorch -> "PyTorch"
}

fun Precision.label(): String = when (this) {
    Precision.Fp32 -> "FP32"
    Precision.Bf16 -> "BF16"
    Precision.Fp16 -> "FP16"
}

@Composable
fun TokenizerKind.label(): String = stringResource(
    when (this) {
        TokenizerKind.Word -> Res.string.tokenizer_word
        TokenizerKind.Char -> Res.string.tokenizer_char
        TokenizerKind.ByteBpe -> Res.string.tokenizer_byte_bpe
        TokenizerKind.Pretrained -> Res.string.tokenizer_pretrained
    },
)

/** The block's name in the editor. */
@Composable
fun Layer.title(): String = when (this) {
    is Layer.Repeat -> stringResource(Res.string.layer_repeat_n, count.toString())
    else -> stringResource(
        when (this) {
            is Layer.Embedding -> Res.string.layer_embedding
            is Layer.PositionalEmbedding -> Res.string.layer_positional
            Layer.MeanPool -> Res.string.layer_mean_pool
            Layer.ClsPool -> Res.string.layer_cls_pool
            is Layer.Linear -> Res.string.layer_linear
            is Layer.Activation -> Res.string.layer_activation
            Layer.LayerNorm -> Res.string.layer_layer_norm
            is Layer.Norm -> Res.string.layer_norm
            is Layer.Dropout -> Res.string.layer_dropout
            Layer.L2Normalize -> Res.string.layer_l2
            is Layer.Attention -> Res.string.layer_attention
            is Layer.Mlp -> Res.string.layer_mlp
            is Layer.Moe -> Res.string.layer_moe
            is Layer.Recurrent -> Res.string.layer_recurrent
            is Layer.Ssm -> Res.string.layer_ssm
            is Layer.Residual -> Res.string.layer_residual
            is Layer.Repeat -> Res.string.layer_repeat
            is Layer.LmHead -> Res.string.layer_lm_head
            is Layer.PatchEmbed -> Res.string.layer_patch_embed
            is Layer.Conv2d -> Res.string.layer_conv2d
            is Layer.Conv1d -> Res.string.layer_conv1d
            is Layer.Norm2d -> Res.string.layer_norm2d
            is Layer.Pool2d -> Res.string.layer_pool2d
            Layer.GlobalPool -> Res.string.layer_global_pool
            Layer.Flatten -> Res.string.layer_flatten
            is Layer.Upsample -> Res.string.layer_upsample
            is Layer.UNet -> Res.string.layer_unet
        },
    )
}

@Composable
fun Layer.description(): String = stringResource(
    when (this) {
        is Layer.Embedding -> Res.string.layer_embedding_desc
        is Layer.PositionalEmbedding -> Res.string.layer_positional_desc
        Layer.MeanPool -> Res.string.layer_mean_pool_desc
        Layer.ClsPool -> Res.string.layer_cls_pool_desc
        is Layer.Linear -> Res.string.layer_linear_desc
        is Layer.Activation -> Res.string.layer_activation_desc
        Layer.LayerNorm -> Res.string.layer_layer_norm_desc
        is Layer.Norm -> Res.string.layer_norm_desc
        is Layer.Dropout -> Res.string.layer_dropout_desc
        Layer.L2Normalize -> Res.string.layer_l2_desc
        is Layer.Attention -> Res.string.layer_attention_desc
        is Layer.Mlp -> Res.string.layer_mlp_desc
        is Layer.Moe -> Res.string.layer_moe_desc
        is Layer.Recurrent -> Res.string.layer_recurrent_desc
        is Layer.Ssm -> Res.string.layer_ssm_desc
        is Layer.Residual -> Res.string.layer_residual_desc
        is Layer.Repeat -> Res.string.layer_repeat_desc
        is Layer.LmHead -> Res.string.layer_lm_head_desc
        is Layer.PatchEmbed -> Res.string.layer_patch_embed_desc
        is Layer.Conv2d -> Res.string.layer_conv2d_desc
        is Layer.Conv1d -> Res.string.layer_conv1d_desc
        is Layer.Norm2d -> Res.string.layer_norm2d_desc
        is Layer.Pool2d -> Res.string.layer_pool2d_desc
        Layer.GlobalPool -> Res.string.layer_global_pool_desc
        Layer.Flatten -> Res.string.layer_flatten_desc
        is Layer.Upsample -> Res.string.layer_upsample_desc
        is Layer.UNet -> Res.string.layer_unet_desc
    },
)

/** The operation's name in the variant builder. */
@Composable
fun DatasetOp.title(): String = stringResource(
    when (this) {
        is DatasetOp.Subsample -> Res.string.op_subsample
        is DatasetOp.Shuffle -> Res.string.op_shuffle
        is DatasetOp.Filter -> Res.string.op_filter
        DatasetOp.Dedup -> Res.string.op_dedup
        DatasetOp.Lowercase -> Res.string.op_lowercase
        is DatasetOp.Holdout -> Res.string.op_holdout
        is DatasetOp.WordDropout -> Res.string.op_word_dropout
    },
)

@Composable
fun DatasetOp.description(): String = stringResource(
    when (this) {
        is DatasetOp.Subsample -> Res.string.op_subsample_desc
        is DatasetOp.Shuffle -> Res.string.op_shuffle_desc
        is DatasetOp.Filter -> Res.string.op_filter_desc
        DatasetOp.Dedup -> Res.string.op_dedup_desc
        DatasetOp.Lowercase -> Res.string.op_lowercase_desc
        is DatasetOp.Holdout -> Res.string.op_holdout_desc
        is DatasetOp.WordDropout -> Res.string.op_word_dropout_desc
    },
)

/** A one-line summary of an operation with its values, for version rows. */
@Composable
fun DatasetOp.summary(): String = when (this) {
    is DatasetOp.Subsample -> "${title()} ${Fmt.pct(fraction)}"
    is DatasetOp.Shuffle -> title()
    is DatasetOp.Filter -> title() + " " + (if (exclude) "≠ " else "= ") + (contains?.let { "\"$it\"" } ?: regex?.let { "/$it/" } ?: "")
    DatasetOp.Dedup -> title()
    DatasetOp.Lowercase -> title()
    is DatasetOp.Holdout -> "${title()} ${Fmt.pct(fraction)}"
    is DatasetOp.WordDropout -> "${title()} p=${Fmt.num(p)} ×$copies"
}

val MemberOutcome.wire: String get() = name.lowercase()

@Composable
fun Rejection.label(): String = stringResource(
    when (this) {
        Rejection.Shape -> Res.string.rejection_shape
        Rejection.NotFinite -> Res.string.rejection_not_finite
        Rejection.TooFar -> Res.string.rejection_too_far
    },
)

/** What a recipe's [Aggregation] changes from the default, "mediana · quórum 2"; `null` for the default. */
@Composable
fun aggregationSummary(a: Aggregation): String? {
    if (a.isDefault) return null
    val parts = mutableListOf<String>()
    when (val rule = a.rule) {
        CombineRule.Mean -> {}
        CombineRule.Median -> parts += stringResource(Res.string.aggregation_median)
        is CombineRule.TrimmedMean -> parts += stringResource(Res.string.aggregation_trimmed, rule.trim.toString())
    }
    if (a.weighting == Weighting.Uniform) parts += stringResource(Res.string.aggregation_uniform)
    a.maxWeight?.let { parts += stringResource(Res.string.aggregation_max_weight, Fmt.pct(it)) }
    if (a.quorum != 1) parts += stringResource(Res.string.aggregation_quorum, a.quorum.toString())
    if (a.maxDistanceRatio > 0) parts += stringResource(Res.string.aggregation_distance, Fmt.num(a.maxDistanceRatio))
    return parts.joinToString(" · ")
}

/** "1 versión" or "N versiones". */
@Composable
fun versionCount(n: Int): String =
    if (n == 1) stringResource(Res.string.data_version_one) else stringResource(Res.string.data_versions_count, n.toString())

/** "1 instancia" / "N instancias". */
@Composable
fun memberCount(n: Int): String =
    if (n == 1) stringResource(Res.string.run_members_one) else stringResource(Res.string.run_members_count, n.toString())
