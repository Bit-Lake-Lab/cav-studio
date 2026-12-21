package com.bitlakelab.cavstudio.model

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonNamingStrategy

/**
 * The JSON of the control's API: snake_case names, nulls written as `null` (as serde does),
 * defaults written, unknown fields ignored so a newer control with extra fields still talks to us.
 */
val StudioJson: Json = Json {
    namingStrategy = JsonNamingStrategy.SnakeCase
    encodeDefaults = true
    explicitNulls = true
    ignoreUnknownKeys = true
}

/** Indented JSON for what the user copies, pastes and shares (architectures, recipes). */
val PrettyJson: Json = Json(StudioJson) {
    prettyPrint = true
    prettyPrintIndent = "  "
}
