package com.bitlakelab.cavstudio.ui

import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.ActivationFunction
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Task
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
}

/** The block's name in the editor. */
@Composable
fun Layer.title(): String = stringResource(
    when (this) {
        is Layer.Embedding -> Res.string.layer_embedding
        Layer.MeanPool -> Res.string.layer_mean_pool
        is Layer.Linear -> Res.string.layer_linear
        is Layer.Activation -> Res.string.layer_activation
        Layer.LayerNorm -> Res.string.layer_layer_norm
        is Layer.Dropout -> Res.string.layer_dropout
        Layer.L2Normalize -> Res.string.layer_l2
    },
)

@Composable
fun Layer.description(): String = stringResource(
    when (this) {
        is Layer.Embedding -> Res.string.layer_embedding_desc
        Layer.MeanPool -> Res.string.layer_mean_pool_desc
        is Layer.Linear -> Res.string.layer_linear_desc
        is Layer.Activation -> Res.string.layer_activation_desc
        Layer.LayerNorm -> Res.string.layer_layer_norm_desc
        is Layer.Dropout -> Res.string.layer_dropout_desc
        Layer.L2Normalize -> Res.string.layer_l2_desc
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
