package com.bitlakelab.cavstudio.model

import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlin.test.Test
import kotlin.test.assertEquals

/** The Kotlin port of `defaults.rs` must give what the Rust crate gives. */
class RecipesTest {
    private val rustPresets = StudioJson.decodeFromString(ListSerializer(MapSerializer(String.serializer(), Recipe.serializer())), fixture("Presets"))
    private val tasks = listOf(Task.EmbeddingSgns, Task.EmbeddingContrastive, Task.Classifier)

    @Test
    fun presetsMatchRust() {
        tasks.forEachIndexed { i, task -> assertEquals(rustPresets[i], Recipes.presets(task), "presets of $task") }
    }

    @Test
    fun defaultIsTheBalancedPreset() {
        val rustDefault = StudioJson.decodeFromString(ListSerializer(Recipe.serializer()), fixture("Recipe")).first()
        assertEquals(rustDefault, Recipes.default(Task.EmbeddingSgns))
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
    }

    @Test
    fun datasetKindPerTask() {
        assertEquals(DatasetKind.Text, Recipes.datasetKind(Task.EmbeddingSgns))
        assertEquals(DatasetKind.Pairs, Recipes.datasetKind(Task.EmbeddingContrastive))
        assertEquals(DatasetKind.Labeled, Recipes.datasetKind(Task.Classifier))
    }
}
