package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.EnrollCode
import com.bitlakelab.cavstudio.model.EnrollCodeCreated
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeId
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.UpdateNode
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/** The machines: nodes, their recent system samples, and the enrollment codes. */
class FleetRepository(private val api: StudioApi) {
    private val _nodes = MutableStateFlow<List<Node>>(emptyList())
    /** Every enrolled node, by name. */
    val nodes: StateFlow<List<Node>> = _nodes.asStateFlow()

    private val _system = MutableStateFlow<Map<NodeId, List<SystemSample>>>(emptyMap())
    /** The last [HISTORY_MS] of system samples per node, oldest first: the sparklines. */
    val system: StateFlow<Map<NodeId, List<SystemSample>>> = _system.asStateFlow()

    private val _codes = MutableStateFlow<List<EnrollCode>>(emptyList())
    val enrollCodes: StateFlow<List<EnrollCode>> = _codes.asStateFlow()

    suspend fun refresh() {
        val nodes = api.nodes()
        _nodes.value = nodes.sortedBy { it.name.lowercase() }
        val history = nodes.filter { it.state != NodeState.Revoked }.associate { node ->
            node.id to (runCatching { api.nodeSystem(node.id) }.getOrNull() ?: listOfNotNull(node.system))
        }
        _system.update { old -> history.mapValues { (id, samples) -> merge(old[id].orEmpty(), samples) } }
        refreshCodes()
    }

    suspend fun refreshCodes() {
        _codes.value = api.enrollCodes().sortedByDescending { it.createdAt }
    }

    fun node(id: NodeId): Node? = _nodes.value.firstOrNull { it.id == id }

    /** Applies an event; returns the node as it was before, for the activity feed. */
    fun apply(event: Event): Node? = when (event) {
        is Event.NodeUpdated -> {
            val before = node(event.node.id)
            upsert(event.node)
            before
        }
        is Event.NodeRemoved -> {
            val before = node(event.nodeId)
            _nodes.update { list -> list.filterNot { it.id == event.nodeId } }
            _system.update { it - event.nodeId }
            before
        }
        else -> null
    }

    private fun upsert(node: Node) {
        _nodes.update { list ->
            (list.filterNot { it.id == node.id } + node).sortedBy { it.name.lowercase() }
        }
        node.system?.let { sample -> _system.update { it + (node.id to merge(it[node.id].orEmpty(), listOf(sample))) } }
    }

    suspend fun createCode(request: CreateEnrollCode): EnrollCodeCreated {
        val created = api.createEnrollCode(request)
        _codes.update { list -> listOf(created.enroll) + list.filterNot { it.prefix == created.enroll.prefix } }
        return created
    }

    suspend fun deleteCode(prefix: String) {
        api.deleteEnrollCode(prefix)
        _codes.update { list -> list.filterNot { it.prefix == prefix } }
    }

    /** Counts a use of the code named by the event (it carries the masked code or the clear one). */
    fun codeUsed(code: String, nodeId: NodeId) {
        val prefix = code.take(4)
        _codes.update { list ->
            list.map { if (it.prefix == prefix && nodeId !in it.usedBy) it.copy(uses = it.uses + 1, usedBy = it.usedBy + nodeId) else it }
        }
    }

    suspend fun rename(id: NodeId, name: String) = upsert(api.updateNode(id, UpdateNode(name = name)))
    suspend fun setLabels(id: NodeId, labels: List<String>) = upsert(api.updateNode(id, UpdateNode(labels = labels)))
    suspend fun setDrain(id: NodeId, drain: Boolean) = upsert(api.updateNode(id, UpdateNode(drain = drain)))

    suspend fun revoke(id: NodeId) {
        api.revokeNode(id)
        // the control keeps a revoked node listed until it says otherwise; show it revoked now
        _nodes.update { list -> list.map { if (it.id == id) it.copy(state = NodeState.Revoked, work = null) else it } }
    }

    /** Removes a node that is already revoked from the list (the control answers with `node_removed`). */
    suspend fun forget(id: NodeId) {
        api.revokeNode(id)
        _nodes.update { list -> list.filterNot { it.id == id } }
    }

    companion object {
        const val HISTORY_MS = 10 * 60 * 1000L

        /** [old] and [new] samples by time, without duplicates, keeping the last [HISTORY_MS]. */
        fun merge(old: List<SystemSample>, new: List<SystemSample>): List<SystemSample> {
            val all = (old + new).distinctBy { it.t }.sortedBy { it.t }
            val last = all.lastOrNull()?.t ?: return all
            return all.filter { it.t >= last - HISTORY_MS }
        }
    }
}
