package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.CreateEnrollCode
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

/**
 * The machines. Lists of nodes and codes are paged by the screens; this keeps the nodes seen
 * lately by id ([known]), the recent system samples of the nodes on screen ([system]), and the
 * actions, whose results it publishes as events so every list on screen patches its row.
 */
class FleetRepository(private val api: StudioApi, private val publish: suspend (Event) -> Unit = {}) {
    val known = Directory<Node>(capacity = NODES_KEPT, key = { it.id }, fetch = { api.node(it) })

    private val _system = MutableStateFlow<Map<NodeId, List<SystemSample>>>(emptyMap())
    /** The last [HISTORY_MS] of system samples per node shown, oldest first: the sparklines. */
    val system: StateFlow<Map<NodeId, List<SystemSample>>> = _system.asStateFlow()

    fun node(id: NodeId): Node? = known[id]

    /** Remembers the nodes of a page a screen loaded. */
    fun seen(nodes: List<Node>) = known.putAll(nodes)

    /** Loads the system history of [ids] not loaded yet (the nodes a screen shows). */
    suspend fun loadSystem(ids: Collection<NodeId>) {
        for (id in ids.filter { it !in _system.value }.take(SYSTEM_KEPT)) {
            val samples = runCatching { api.nodeSystem(id) }.getOrNull() ?: listOfNotNull(known[id]?.system)
            _system.update { bounded(it + (id to merge(it[id].orEmpty(), samples))) }
        }
    }

    /** Applies an event; returns the node as it was before. */
    fun apply(event: Event): Node? = when (event) {
        is Event.NodeUpdated -> {
            val before = known[event.node.id]
            known.put(event.node)
            event.node.system?.let { sample ->
                if (event.node.id in _system.value) _system.update { it + (event.node.id to merge(it[event.node.id].orEmpty(), listOf(sample))) }
            }
            before
        }
        is Event.NodeRemoved -> {
            val before = known[event.nodeId]
            known.remove(event.nodeId)
            _system.update { it - event.nodeId }
            before
        }
        else -> null
    }

    suspend fun createCode(request: CreateEnrollCode): EnrollCodeCreated = api.createEnrollCode(request)

    suspend fun deleteCode(prefix: String) = api.deleteEnrollCode(prefix)

    suspend fun rename(id: NodeId, name: String) = changed(api.updateNode(id, UpdateNode(name = name)))
    suspend fun setLabels(id: NodeId, labels: List<String>) = changed(api.updateNode(id, UpdateNode(labels = labels)))
    suspend fun setDrain(id: NodeId, drain: Boolean) = changed(api.updateNode(id, UpdateNode(drain = drain)))

    suspend fun revoke(id: NodeId) {
        api.revokeNode(id)
        // the control keeps a revoked node listed until it says otherwise; show it revoked now
        val node = known[id] ?: runCatching { api.node(id) }.getOrNull()
        node?.let { changed(it.copy(state = NodeState.Revoked, work = null)) }
    }

    /** Removes a node that is already revoked (the control answers with `node_removed` too). */
    suspend fun forget(id: NodeId) {
        api.revokeNode(id)
        val event = Event.NodeRemoved(id)
        apply(event)
        publish(event)
    }

    private suspend fun changed(node: Node): Node {
        val event = Event.NodeUpdated(node)
        apply(event)
        publish(event)
        return node
    }

    private fun bounded(map: Map<NodeId, List<SystemSample>>): Map<NodeId, List<SystemSample>> =
        if (map.size <= SYSTEM_KEPT) map else map.entries.toList().takeLast(SYSTEM_KEPT).associate { it.key to it.value }

    companion object {
        const val HISTORY_MS = 10 * 60 * 1000L
        const val NODES_KEPT = 2_000
        const val SYSTEM_KEPT = 200

        /** [old] and [new] samples by time, without duplicates, keeping the last [HISTORY_MS]. */
        fun merge(old: List<SystemSample>, new: List<SystemSample>): List<SystemSample> {
            val all = (old + new).distinctBy { it.t }.sortedBy { it.t }
            val last = all.lastOrNull()?.t ?: return all
            return all.filter { it.t >= last - HISTORY_MS }
        }
    }
}
