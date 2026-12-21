package com.bitlakelab.cavstudio.api

import com.bitlakelab.cavstudio.model.Event
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

/** One dispatched server-sent event. */
data class SseMessage(val event: String?, val data: String, val id: String? = null)

/**
 * The line protocol of `text/event-stream` (WHATWG HTML §9.2): fields `event`, `data` (joined
 * with newlines), `id`; lines starting with `:` are comments (the control's keep-alives); a blank
 * line dispatches the message gathered so far.
 */
class SseParser {
    private var event: String? = null
    private var id: String? = null
    private val data = StringBuilder()
    private var hasData = false

    /** Feeds one line (without its line ending); returns a message when the line completes one. */
    fun feed(line: String): SseMessage? {
        if (line.isEmpty()) return dispatch()
        if (line.startsWith(":")) return null
        val colon = line.indexOf(':')
        val field = if (colon < 0) line else line.substring(0, colon)
        var value = if (colon < 0) "" else line.substring(colon + 1)
        if (value.startsWith(" ")) value = value.substring(1)
        when (field) {
            "event" -> event = value
            "data" -> {
                if (hasData) data.append('\n')
                data.append(value)
                hasData = true
            }
            "id" -> id = value
        }
        return null
    }

    private fun dispatch(): SseMessage? {
        val message = if (hasData) SseMessage(event, data.toString(), id) else null
        event = null
        data.clear()
        hasData = false
        return message
    }
}

/**
 * The [Event] a message carries: its data is the event's JSON, whose `type` is also the SSE
 * `event:`. A data object without `type` takes it from `event:`. Unknown types (a newer control)
 * and malformed data give null: they are skipped, not fatal.
 */
fun decodeEvent(json: Json, message: SseMessage): Event? = try {
    var obj = json.parseToJsonElement(message.data).jsonObject
    if ("type" !in obj && message.event != null) obj = JsonObject(obj + ("type" to JsonPrimitive(message.event)))
    json.decodeFromJsonElement(Event.serializer(), obj)
} catch (_: SerializationException) {
    null
} catch (_: IllegalArgumentException) {
    null
}
