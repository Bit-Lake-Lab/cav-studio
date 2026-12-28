package com.bitlakelab.cavstudio.model

import com.bitlakelab.cavstudio.domain.Fmt
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlin.test.Test
import kotlin.test.assertEquals

/** The Kotlin port of `defaults.rs` must give what the Rust crate gives. */
class RecipesTest {
    private val rustPresets = StudioJson.decodeFromString(ListSerializer(MapSerializer(String.serializer(), Recipe.serializer())), fixture("Presets"))
    /** In the order of the Presets fixture. */
    private val tasks = listOf(Task.EmbeddingSgns, Task.EmbeddingContrastive, Task.Classifier, Task.CausalLm, Task.ImageClassifier, Task.ImageDiffusion, Task.SpeechToText)

    @Test
    fun presetsMatchRust() {
        tasks.forEachIndexed { i, task -> assertEquals(rustPresets[i], Recipes.presets(task), "presets of $task") }
    }

    @Test
    fun defaultIsTheBalancedPreset() {
        val rust = StudioJson.decodeFromString(ListSerializer(Recipe.serializer()), fixture("Recipe"))
        assertEquals(rust.first(), Recipes.default(Task.EmbeddingSgns))
        assertEquals(rust[3], Recipes.default(Task.CausalLm), "lm_recipe")
        tasks.forEach { assertEquals(Recipes.presets(it).getValue(Recipes.BALANCED), Recipes.default(it), "$it") }
    }

    @Test
    fun presetsComeInOrder() {
        assertEquals(Recipes.presetOrder.toSet(), Recipes.presets(Task.Classifier).keys)
    }

    @Test
    fun fitTaskSwapsTheTaskParams() {
        val sgns = Recipes.default(Task.EmbeddingSgns).copy(rounds = 33)
        val fitted = Recipes.fitTask(sgns, Task.EmbeddingContrastive)
        assertEquals(33, fitted.rounds)
        assertEquals(null, fitted.sgns)
        assertEquals(Recipes.default(Task.EmbeddingContrastive).contrastive, fitted.contrastive)
        val lm = Recipes.fitTask(sgns, Task.CausalLm)
        assertEquals(LmParams(256), lm.lm)
        assertEquals(TokenizerKind.ByteBpe, lm.tokenizer.kind)
        assertEquals(null, lm.sgns)
        val back = Recipes.fitTask(lm, Task.Classifier)
        assertEquals(null, back.lm)
        assertEquals(TokenizerKind.Word, back.tokenizer.kind)
    }

    @Test
    fun onlyAClassifierKeepsTheLabelItLooksFor() {
        val ranker = Recipes.default(Task.Classifier).copy(selection = Selection(BestBy.TopK, "yes", 8))
        assertEquals(ranker.selection, Recipes.fitTask(ranker, Task.Classifier).selection)
        assertEquals(Selection(), Recipes.fitTask(ranker, Task.EmbeddingContrastive).selection)
        val byLoss = ranker.copy(selection = Selection(BestBy.Loss, "yes"))
        assertEquals(Selection(BestBy.Loss), Recipes.fitTask(byLoss, Task.CausalLm).selection)
    }

    @Test
    fun theBestRoundShowsTheFigureItWasChosenBy() {
        val e = EvalReport(7, holdoutLoss = 0.25, accuracy = 0.9, f1 = 0.5, topK = 0.75)
        fun shown(by: BestBy) = Fmt.bestEval(e, Selection(by, "yes", 8))
        assertEquals("r7 · " + Fmt.pct(0.9, 1), shown(BestBy.Auto))
        assertEquals("r7 · " + Fmt.pct(0.9, 1), shown(BestBy.Accuracy))
        assertEquals("r7 · " + Fmt.fixed(0.25, 4), shown(BestBy.Loss))
        assertEquals("r7 · F1 " + Fmt.pct(0.5, 1), shown(BestBy.F1))
        assertEquals("r7 · top 8 " + Fmt.pct(0.75, 1), shown(BestBy.TopK))
    }

    @Test
    fun datasetKindPerTask() {
        assertEquals(DatasetKind.Text, Recipes.datasetKind(Task.EmbeddingSgns))
        assertEquals(DatasetKind.Pairs, Recipes.datasetKind(Task.EmbeddingContrastive))
        assertEquals(DatasetKind.Labeled, Recipes.datasetKind(Task.Classifier))
        assertEquals(DatasetKind.Text, Recipes.datasetKind(Task.CausalLm))
        assertEquals(null, Recipes.datasetKind(Task.ImageDiffusion))
    }
}
