package com.bitlakelab.cavstudio.model

import kotlinx.serialization.KSerializer
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.elementNames
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.math.BigDecimal
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.fail

/** Fixture JSON written by the Rust proto crate (app/tools/proto-fixtures). */
fun fixture(name: String): String =
    ProtoRoundTripTest::class.java.getResource("/fixtures/$name.json")?.readText() ?: error("missing fixture $name")

class ProtoRoundTripTest {
    private val cases: Map<String, KSerializer<*>> = mapOf(
        "Status" to Status.serializer(),
        "ApiError" to ApiError.serializer(),
        "Node" to Node.serializer(),
        "NodeStates" to Node.serializer(),
        "UpdateNode" to UpdateNode.serializer(),
        "SystemSample" to SystemSample.serializer(),
        "CreateEnrollCode" to CreateEnrollCode.serializer(),
        "EnrollCode" to EnrollCode.serializer(),
        "EnrollCodeCreated" to EnrollCodeCreated.serializer(),
        "ArchitectureSpec" to ArchitectureSpec.serializer(),
        "Architecture" to Architecture.serializer(),
        "CreateArchitecture" to CreateArchitecture.serializer(),
        "Template" to Template.serializer(),
        "CreateBase" to CreateBase.serializer(),
        "PretrainedBase" to PretrainedBase.serializer(),
        "AnalyzeRequest" to AnalyzeRequest.serializer(),
        "Analysis" to Analysis.serializer(),
        "DatasetSource" to DatasetSource.serializer(),
        "DatasetOp" to DatasetOp.serializer(),
        "Dataset" to Dataset.serializer(),
        "CreateDataset" to CreateDataset.serializer(),
        "CreateVersion" to CreateVersion.serializer(),
        "DatasetPreview" to DatasetPreview.serializer(),
        "Recipe" to Recipe.serializer(),
        "Presets" to MapSerializer(String.serializer(), Recipe.serializer()),
        "CreateRun" to CreateRun.serializer(),
        "Run" to Run.serializer(),
        "MembershipChange" to MembershipChange.serializer(),
        "RoundRecord" to RoundRecord.serializer(),
        "MetricsPage" to MetricsPage.serializer(),
        "Checkpoint" to Checkpoint.serializer(),
        "Promote" to Promote.serializer(),
        "InferRequest" to InferRequest.serializer(),
        "InferResponse" to InferResponse.serializer(),
        "Event" to Event.serializer(),
        "EnrollRequest" to EnrollRequest.serializer(),
        "EnrollResponse" to EnrollResponse.serializer(),
        "Heartbeat" to Heartbeat.serializer(),
        "HeartbeatResponse" to HeartbeatResponse.serializer(),
        "WorkUnit" to WorkUnit.serializer(),
        "WorkMetrics" to WorkMetrics.serializer(),
        "WorkLeaseResponse" to WorkLeaseResponse.serializer(),
        "WorkResultMeta" to WorkResultMeta.serializer(),
        "WorkFailure" to WorkFailure.serializer(),
        "InputSpec" to InputSpec.serializer(),
        "DatasetVersion" to DatasetVersion.serializer(),
        "ActivityItem" to ActivityItem.serializer(),
        "SeriesSet" to SeriesSet.serializer(),
        "PageNode" to Page.serializer(Node.serializer()),
        "PageString" to Page.serializer(String.serializer()),
        "PageRun" to Page.serializer(Run.serializer()),
        "PageTemplate" to Page.serializer(Template.serializer()),
        "AgentEngines" to AgentEngines.serializer(),
    )

    @Test
    fun everyFixtureHasACase() {
        val dir = java.io.File(ProtoRoundTripTest::class.java.getResource("/fixtures")!!.toURI())
        val names = dir.listFiles()!!.map { it.nameWithoutExtension }.toSet()
        assertEquals(names, cases.keys, "fixtures without a case or cases without a fixture")
    }

    @Test
    fun everyFixtureRoundTrips() {
        for ((name, serializer) in cases) {
            @Suppress("UNCHECKED_CAST")
            val list = ListSerializer(serializer as KSerializer<Any?>)
            val original = StudioJson.parseToJsonElement(fixture(name))
            val decoded = try {
                StudioJson.decodeFromJsonElement(list, original)
            } catch (e: Exception) {
                fail("$name does not decode: ${e.message}")
            }
            val again = StudioJson.encodeToJsonElement(list, decoded)
            assertJsonEquals(original, again, name)
            // and what we write decodes to the same values
            assertEquals(decoded, StudioJson.decodeFromJsonElement(list, again), name)
        }
    }

    /** The tag values each sealed type writes, against every variant it declares. */
    @Test
    fun fixturesCoverEveryTaggedVariant() {
        fun tags(name: String, key: String, pick: (JsonElement) -> List<JsonElement>): Set<String> =
            StudioJson.parseToJsonElement(fixture(name)).let { it as JsonArray }.flatMap(pick)
                .map { it.jsonObject[key]!!.jsonPrimitive.content }.toSet()

        fun variants(descriptor: SerialDescriptor): Set<String> = descriptor.getElementDescriptor(1).elementNames.toSet()

        val self: (JsonElement) -> List<JsonElement> = { listOf(it) }
        assertEquals(variants(DatasetOp.serializer().descriptor), tags("DatasetOp", "op", self))
        assertEquals(variants(BaseSource.serializer().descriptor), tags("PretrainedBase", "type") { listOf(it.jsonObject["source"]!!) })
        assertEquals(variants(DatasetSource.serializer().descriptor), tags("DatasetSource", "type", self))
        assertEquals(variants(InferResponse.serializer().descriptor), tags("InferResponse", "op", self))
        assertEquals(variants(Event.serializer().descriptor), tags("Event", "type", self))
        assertEquals(variants(InferOp.serializer().descriptor), tags("InferRequest", "op", self))
        assertEquals(variants(Layer.serializer().descriptor), tags("ArchitectureSpec", "type") { allLayers(it) })
        assertEquals(variants(InputSpec.serializer().descriptor), tags("InputSpec", "type", self))
        assertEquals(variants(Schedule.serializer().descriptor), tags("Recipe", "kind") { listOf(it.jsonObject["schedule"]!!) })
        assertEquals(variants(CombineRule.serializer().descriptor), tags("Recipe", "kind") { listOf(it.jsonObject["aggregation"]!!.jsonObject["rule"]!!) })
        assertEquals(variants(ArchitectureRef.serializer().descriptor), tags("CreateRun", "type") { listOf(it.jsonObject["architecture"]!!) })
        assertEquals(variants(AgentCommand.serializer().descriptor), tags("HeartbeatResponse", "command") { (it.jsonObject["commands"] as JsonArray).toList() })
    }

    @Test
    fun fixturesCoverEveryEnumValue() {
        fun values(name: String, pick: (JsonObject) -> List<JsonElement>): Set<String> =
            (StudioJson.parseToJsonElement(fixture(name)) as JsonArray).flatMap { pick(it.jsonObject) }
                .filter { it !is JsonNull }.map { it.jsonPrimitive.content }.toSet()

        fun names(descriptor: SerialDescriptor) = descriptor.elementNames.toSet()
        assertEquals(names(NodeState.serializer().descriptor), values("NodeStates") { listOf(it["state"]!!) })
        assertEquals(names(RunState.serializer().descriptor), values("Run") { listOf(it["state"]!!) })
        assertEquals(names(MemberOutcome.serializer().descriptor), values("RoundRecord") { o -> (o["members"] as JsonArray).map { it.jsonObject["outcome"]!! } })
        assertEquals(names(Pending.serializer().descriptor), values("Run") { o -> (o["members"] as JsonArray).map { it.jsonObject["pending"]!! } })
        assertEquals(names(Task.serializer().descriptor), values("ArchitectureSpec") { listOf(it["task"]!!) })
        assertEquals(names(DatasetKind.serializer().descriptor), values("CreateDataset") { listOf(it["kind"]!!) })
        assertEquals(names(Balance.serializer().descriptor), values("Recipe") { listOf(it["balance"]!!) })
        assertEquals(names(AgentState.serializer().descriptor), values("Heartbeat") { listOf(it["state"]!!) })
        fun layerValues(key: String) = values("ArchitectureSpec") { o -> allLayers(o).mapNotNull { it.jsonObject[key] } }
        assertEquals(names(ActivationFunction.serializer().descriptor), layerValues("function"))
        val kinds = layerValues("kind")
        assertTrue(kinds.containsAll(names(NormKind.serializer().descriptor) + names(Norm2dKind.serializer().descriptor) + names(PoolKind.serializer().descriptor)), "$kinds")
        assertEquals(names(MlpActivation.serializer().descriptor), layerValues("activation"))
        assertEquals(names(RnnCell.serializer().descriptor), layerValues("cell"))
        assertEquals(names(TemplateFamily.serializer().descriptor), values("Template") { listOf(it["family"]!!) })
        assertEquals(names(EngineKind.serializer().descriptor), values("Template") { o -> (o["trainable_with"] as JsonArray).toList() })
        assertEquals(names(DeviceKind.serializer().descriptor), values("Node") { o -> (o["engines"] as JsonArray).flatMap { e -> (e.jsonObject["devices"] as JsonArray).map { it.jsonObject["kind"]!! } } })
        assertEquals(names(TokenizerKind.serializer().descriptor), values("Recipe") { listOf(it["tokenizer"]!!.jsonObject["kind"]!!) })
        assertEquals(names(EngineChoice.serializer().descriptor), values("Recipe") { listOf(it["engine"]!!) })
        assertEquals(names(Precision.serializer().descriptor), values("Recipe") { listOf(it["precision"]!!) })
        assertEquals(names(Weighting.serializer().descriptor), values("Recipe") { listOf(it["aggregation"]!!.jsonObject["weighting"]!!) })
        assertEquals(names(BestBy.serializer().descriptor), values("Recipe") { listOf(it["selection"]!!.jsonObject["best_by"]!!) })
        assertEquals(names(Rejection.serializer().descriptor), values("RoundRecord") { o -> (o["members"] as JsonArray).map { it.jsonObject["rejected"]!! } })
        assertEquals(names(TextSplit.serializer().descriptor), values("DatasetSource") { listOfNotNull(it["split"]) })
    }

    /** Every layer of a spec, groups' inner layers included. */
    private fun allLayers(spec: JsonElement): List<JsonElement> {
        fun walk(layers: JsonArray): List<JsonElement> = layers.flatMap { l -> listOf(l) + ((l.jsonObject["layers"] as? JsonArray)?.let(::walk) ?: emptyList()) }
        return walk(spec.jsonObject["layers"] as JsonArray)
    }

    @Test
    fun schemaOneSpecsStillDecode() {
        // what v1 wrote and users may have copied: no `input`, no `scale_by_sqrt_dim`
        val v1 = """{"schema":1,"name":"w","task":"embedding_sgns","layers":[{"type":"embedding","dim":32},{"type":"dropout","p":0.1}]}"""
        val spec = StudioJson.decodeFromString(ArchitectureSpec.serializer(), v1)
        assertEquals(listOf(Layer.Embedding(32), Layer.Dropout(0.1f)), spec.layers)
        assertEquals(null, spec.input)
    }

    @Test
    fun nestedGroupsRoundTrip() {
        val spec = StudioJson.decodeFromString(ListSerializer(ArchitectureSpec.serializer()), fixture("ArchitectureSpec")).first { it.name == "llama-tiny" }
        val repeat = spec.layers[1] as Layer.Repeat
        assertEquals(4, repeat.count)
        assertEquals(2, repeat.layers.size)
        assertTrue(repeat.layers.all { it is Layer.Residual })
        assertEquals(Layer.Norm(NormKind.Rms), repeat.layers[0].children[0])
    }

    @Test
    fun inferRequestIsFlat() {
        val json = StudioJson.encodeToString(InferRequest.serializer(), InferRequest(3, InferOp.Neighbors("cat", 5)))
        assertEquals("""{"round":3,"op":"neighbors","query":"cat","k":5}""", json)
        val back = StudioJson.decodeFromString(InferRequest.serializer(), """{"op":"similarity","a":"x","b":"y"}""")
        assertEquals(InferRequest(null, InferOp.Similarity("x", "y")), back)
    }

    /**
     * A run branched from the app starts from its parent's recipe: a custom aggregation must come
     * back from the app's JSON as it was sent, and a recipe without one (older controls) reads as
     * the default, the same as serde's.
     */
    @Test
    fun aggregationRoundTrips() {
        val custom = Recipes.default(Task.EmbeddingSgns).copy(
            aggregation = Aggregation(Weighting.Uniform, maxWeight = 0.4, rule = CombineRule.TrimmedMean(2), quorum = 5, maxDistanceRatio = 3.5),
        )
        val json = StudioJson.encodeToJsonElement(Recipe.serializer(), custom).jsonObject
        val agg = json["aggregation"]!!.jsonObject
        assertEquals(JsonPrimitive("uniform"), agg["weighting"])
        assertEquals(JsonPrimitive(0.4), agg["max_weight"])
        assertEquals(JsonObject(mapOf("kind" to JsonPrimitive("trimmed_mean"), "trim" to JsonPrimitive(2))), agg["rule"])
        assertEquals(JsonPrimitive(5), agg["quorum"])
        assertEquals(JsonPrimitive(3.5), agg["max_distance_ratio"])
        assertEquals(custom, StudioJson.decodeFromJsonElement(Recipe.serializer(), json))
        val median = custom.copy(aggregation = Aggregation(rule = CombineRule.Median))
        assertEquals(median, StudioJson.decodeFromString(Recipe.serializer(), StudioJson.encodeToString(Recipe.serializer(), median)))

        val older = JsonObject(json - "aggregation")
        assertEquals(Aggregation(), StudioJson.decodeFromJsonElement(Recipe.serializer(), older).aggregation)
        val partial = """{"rule":{"kind":"median"}}"""
        assertEquals(Aggregation(rule = CombineRule.Median), StudioJson.decodeFromString(Aggregation.serializer(), partial))
        assertTrue(Aggregation().isDefault)
        // the default the Rust crate writes
        val rust = StudioJson.decodeFromString(ListSerializer(Recipe.serializer()), fixture("Recipe"))
        assertEquals(Aggregation(), rust.first().aggregation)
        assertTrue(rust.any { it.aggregation.rule is CombineRule.TrimmedMean && it.aggregation.maxWeight != null })
    }

    @Test
    fun roundMembersCarryTheirWeightDriftAndRejection() {
        val round = StudioJson.decodeFromString(ListSerializer(RoundRecord.serializer()), fixture("RoundRecord")).first()
        val kept = round.members.first { it.nodeId == "n_7f3a" }
        assertEquals(0.75, kept.weight)
        assertEquals(0.0625, kept.drift)
        assertEquals(null, kept.rejected)
        assertEquals(Rejection.TooFar, round.members.first { it.nodeId == "n_5" }.rejected)
        // rounds recorded before the fields existed
        val old = """{"node_id":"n","outcome":"done","examples":1,"steps":1,"batch":1,"duration_ms":1,"upload_bytes":0,"examples_per_sec":1.0}"""
        val m = StudioJson.decodeFromString(RoundMember.serializer(), old)
        assertEquals(null, m.weight)
        assertEquals(null, m.rejected)
    }

    @Test
    fun unknownFieldsAreIgnored() {
        val text = """{"code":"x","message":"y","hint":"newer control"}"""
        assertEquals(ApiError("x", "y"), StudioJson.decodeFromString(ApiError.serializer(), text))
    }

    @Test
    fun unitVariantsCarryOnlyTheTag() {
        assertEquals("""{"op":"dedup"}""", StudioJson.encodeToString(DatasetOp.serializer(), DatasetOp.Dedup))
        assertEquals("""{"type":"mean_pool"}""", StudioJson.encodeToString(Layer.serializer(), Layer.MeanPool))
        assertEquals("""{"kind":"cosine"}""", StudioJson.encodeToString(Schedule.serializer(), Schedule.Cosine))
        assertEquals("""{"type":"global_pool"}""", StudioJson.encodeToString(Layer.serializer(), Layer.GlobalPool))
    }
}

/**
 * JSON equality where numbers compare by value (Rust writes `120.0`, Kotlin may write `120.0` or
 * `120`; f32 values compare at f32 precision) and a missing key equals `null` (serde may skip a
 * `None`; we always write it).
 */
fun assertJsonEquals(expected: JsonElement, actual: JsonElement, path: String) {
    when {
        expected is JsonObject && actual is JsonObject -> {
            for (key in expected.keys + actual.keys) {
                assertJsonEquals(expected[key] ?: JsonNull, actual[key] ?: JsonNull, "$path.$key")
            }
        }
        expected is JsonArray && actual is JsonArray -> {
            assertEquals(expected.size, actual.size, "$path: array size")
            expected.indices.forEach { assertJsonEquals(expected[it], actual[it], "$path[$it]") }
        }
        expected is JsonNull || actual is JsonNull -> assertEquals(expected, actual, path)
        expected is JsonPrimitive && actual is JsonPrimitive -> {
            if (expected.isString || actual.isString) {
                assertEquals(expected, actual, path)
            } else {
                val a = expected.content.toBigDecimalOrNull()
                val b = actual.content.toBigDecimalOrNull()
                if (a == null || b == null) {
                    assertEquals(expected.content, actual.content, path)
                } else if (a.compareTo(b) != 0) {
                    val tolerance = a.abs().max(BigDecimal.ONE).toDouble() * 1e-6
                    assertTrue(kotlin.math.abs(a.toDouble() - b.toDouble()) <= tolerance, "$path: $a != $b")
                }
            }
        }
        else -> fail("$path: $expected != $actual")
    }
}
