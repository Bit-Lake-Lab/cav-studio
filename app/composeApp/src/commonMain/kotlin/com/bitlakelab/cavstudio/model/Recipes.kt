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

    fun default(task: Task): Recipe = Recipe(
        seed = 42,
        rounds = 20,
        innerSteps = 50,
        globalBatch = 256,
        innerLr = when (task) {
            Task.EmbeddingSgns -> 0.01
            Task.EmbeddingContrastive -> 0.003
            Task.Classifier -> 0.003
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
    )

    fun presets(task: Task): Map<String, Recipe> {
        val base = default(task)
        return mapOf(
            QUICK to base.copy(rounds = 8, innerSteps = 25),
            BALANCED to base,
            QUALITY to base.copy(rounds = 40, innerSteps = 100, globalBatch = 512),
        )
    }

    /** The dataset kind a task trains on. */
    fun datasetKind(task: Task): DatasetKind = when (task) {
        Task.EmbeddingSgns -> DatasetKind.Text
        Task.EmbeddingContrastive -> DatasetKind.Pairs
        Task.Classifier -> DatasetKind.Labeled
    }

    /** A recipe made to fit [task]: the loss parameters it needs, none it does not. */
    fun fitTask(recipe: Recipe, task: Task): Recipe {
        val d = default(task)
        return recipe.copy(
            sgns = if (task == Task.EmbeddingSgns) recipe.sgns ?: d.sgns else null,
            contrastive = if (task == Task.EmbeddingContrastive) recipe.contrastive ?: d.contrastive else null,
        )
    }
}
