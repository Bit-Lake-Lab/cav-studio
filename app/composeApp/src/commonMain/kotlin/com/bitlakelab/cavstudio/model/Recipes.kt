package com.bitlakelab.cavstudio.model

/**
 * The default recipe and presets of `cav-studio-proto/src/defaults.rs`, for architectures that
 * carry no template presets (saved, imported or forked ones). A template's own presets win.
 */
object Recipes {
    const val QUICK = "quick"
    const val BALANCED = "balanced"
    const val QUALITY = "quality"
    val presetOrder = listOf(QUICK, BALANCED, QUALITY)

    /** `defaults::recipe`: the base every preset starts from. */
    fun base(task: Task): Recipe = Recipe(
        seed = 42,
        rounds = 20,
        innerSteps = 50,
        globalBatch = 256,
        innerLr = when (task) {
            Task.EmbeddingSgns -> 0.01
            Task.CausalLm -> 0.001
            else -> 0.003
        },
        weightDecay = 0.0,
        schedule = Schedule.Wsd(decayFraction = 0.2),
        warmupRounds = 1,
        outer = OuterOptimizer(lr = 0.7, momentum = 0.9, nesterov = true),
        sgns = if (task == Task.EmbeddingSgns) SgnsParams(window = 5, negatives = 5, subsampleT = 1e-4) else null,
        contrastive = if (task == Task.EmbeddingContrastive) ContrastiveParams(temperature = 0.05) else null,
        vocab = VocabParams(minCount = 2, maxSize = 20_000),
        evalEveryRounds = 1,
        roundTimeoutSecs = 120,
        minNodes = 1,
        balance = Balance.Equal,
        tokenizer = if (task == Task.CausalLm) TokenizerSpec(TokenizerKind.ByteBpe, 4096) else TokenizerSpec(),
        engine = EngineChoice.Auto,
        precision = Precision.Fp32,
        gradClip = 1.0,
        lm = if (task == Task.CausalLm) LmParams(seqLen = 256) else null,
    )

    /** `defaults::LM_OUTER`: the gentler outer step of language-model recipes. */
    val lmOuter = OuterOptimizer(lr = 1.0, momentum = 0.5, nesterov = true)

    /** `defaults::lm_recipe`: language models train on fewer, longer examples. */
    fun lm(): Recipe = base(Task.CausalLm).copy(rounds = 30, innerSteps = 100, globalBatch = 32, warmupRounds = 2, outer = lmOuter)

    /** The balanced preset. */
    fun default(task: Task): Recipe = if (task == Task.CausalLm) lm() else base(task)

    /**
     * Fine-tuning a pretrained model: a small learning rate, so that training refines what the
     * weights know instead of erasing it, smaller batches and time for a large model's rounds.
     */
    fun pretrained(task: Task, maxLen: Int): Recipe = default(task).let { r ->
        r.copy(
            rounds = 20, innerSteps = 50, globalBatch = 32, innerLr = 3e-5, weightDecay = 0.01, warmupRounds = 1,
            outer = OuterOptimizer(lr = 1.0, momentum = 0.0, nesterov = false), roundTimeoutSecs = 1800,
            tokenizer = TokenizerSpec(TokenizerKind.Pretrained), lm = r.lm?.let { LmParams(minOf(it.seqLen, maxLen)) },
        )
    }

    fun pretrainedPresets(task: Task, maxLen: Int): Map<String, Recipe> {
        val base = pretrained(task, maxLen)
        return mapOf(QUICK to base.copy(rounds = 5, innerSteps = 20), BALANCED to base, QUALITY to base.copy(rounds = 60, innerSteps = 100))
    }

    fun presets(task: Task): Map<String, Recipe> {
        val base = default(task)
        return mapOf(
            QUICK to base.copy(rounds = 8, innerSteps = 25),
            BALANCED to base,
            QUALITY to base.copy(rounds = 40, innerSteps = 100, globalBatch = 512),
        )
    }

    /** The dataset kind a task trains on; `null` for design-only tasks. */
    fun datasetKind(task: Task): DatasetKind? = when (task) {
        Task.EmbeddingSgns -> DatasetKind.Text
        Task.EmbeddingContrastive -> DatasetKind.Pairs
        Task.Classifier -> DatasetKind.Labeled
        Task.CausalLm -> DatasetKind.Text
        Task.ImageClassifier, Task.ImageDiffusion, Task.SpeechToText -> null
    }

    /** A recipe made to fit [task]: the loss parameters it needs, none it does not. */
    fun fitTask(recipe: Recipe, task: Task): Recipe {
        val d = default(task)
        val lm = task == Task.CausalLm
        return recipe.copy(
            sgns = if (task == Task.EmbeddingSgns) recipe.sgns ?: d.sgns else null,
            contrastive = if (task == Task.EmbeddingContrastive) recipe.contrastive ?: d.contrastive else null,
            lm = if (lm) recipe.lm ?: d.lm else null,
            tokenizer = when {
                lm && recipe.tokenizer.kind == TokenizerKind.Word -> d.tokenizer
                !lm && recipe.tokenizer.kind == TokenizerKind.ByteBpe -> d.tokenizer
                else -> recipe.tokenizer
            },
            // only classifiers have a label to look for, and its figures
            selection = if (task == Task.Classifier) recipe.selection else Selection(recipe.selection.bestBy.takeIf { it == BestBy.Loss } ?: BestBy.Auto),
        )
    }
}
